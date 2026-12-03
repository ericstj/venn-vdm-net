using System.Buffers.Binary;
using System.IO.Compression;
using System.Numerics;
using System.Text;

namespace VennNet;

/// <summary>Restricted reader and writer for the tensor-only PyTorch outcome-family format.</summary>
internal static class TorchArchive
{
    private const int MaxPickleBytes = 4 * 1024 * 1024;
    private const int MaxStorageElements = 16 * 1024 * 1024;
    private const int MaxOperations = 200_000;
    private static readonly UTF8Encoding Utf8 = new(false, true);

    internal sealed record Tensor(float[] Values, int[] Shape);
    private sealed record Storage(string Key, int Count);
    private enum Global { FloatStorage, RebuildTensor, RebuildTensorV2, OrderedDict }

    public static Dictionary<string, object?> Load(string path)
    {
        try
        {
            using ZipArchive archive = ZipFile.OpenRead(path);
            if (archive.Entries.Count > 1024) throw new InvalidDataException("Too many entries in the PyTorch archive.");
            var entries = new Dictionary<string, ZipArchiveEntry>(StringComparer.Ordinal);
            foreach (ZipArchiveEntry entry in archive.Entries)
                if (!entries.TryAdd(entry.FullName, entry)) throw new InvalidDataException("Duplicate PyTorch archive entry.");
            ZipArchiveEntry[] metadata = archive.Entries.Where(entry => entry.FullName.EndsWith("/data.pkl", StringComparison.Ordinal)).ToArray();
            if (metadata.Length != 1 || metadata[0].Length > MaxPickleBytes)
                throw new InvalidDataException("Invalid PyTorch archive metadata.");
            string prefix = metadata[0].FullName[..^"data.pkl".Length];
            bool littleEndian = true;
            if (entries.TryGetValue(prefix + "byteorder", out ZipArchiveEntry? byteOrder))
            {
                if (byteOrder.Length > 16) throw new InvalidDataException("Invalid PyTorch byte order.");
                using var reader = new StreamReader(byteOrder.Open(), Encoding.ASCII);
                littleEndian = reader.ReadToEnd() switch
                {
                    "little" => true,
                    "big" => false,
                    _ => throw new InvalidDataException("Invalid PyTorch byte order.")
                };
            }
            using Stream pickle = metadata[0].Open();
            return new PickleReader(pickle, entries, prefix, littleEndian).Read();
        }
        catch (Exception error) when (error is EndOfStreamException or OverflowException or DecoderFallbackException)
        {
            throw new InvalidDataException("Invalid PyTorch archive.", error);
        }
    }

    public static void Save(Stream stream, Dictionary<string, object?> payload)
    {
        using var pickle = new MemoryStream();
        var writer = new PickleWriter(pickle);
        writer.Write(payload);
        if (pickle.Length > MaxPickleBytes) throw new InvalidOperationException("PyTorch metadata is too large.");
        using var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true);
        using (Stream destination = archive.CreateEntry("archive/data.pkl", CompressionLevel.NoCompression).Open())
        {
            pickle.Position = 0;
            pickle.CopyTo(destination);
        }
        WriteTextEntry(archive, "archive/byteorder", "little");
        WriteTextEntry(archive, "archive/version", "3\n");
        byte[] buffer = new byte[8192];
        for (int index = 0; index < writer.Tensors.Count; index++)
        {
            using Stream destination = archive.CreateEntry($"archive/data/{index}", CompressionLevel.NoCompression).Open();
            float[] values = writer.Tensors[index].Values;
            for (int begin = 0; begin < values.Length; begin += buffer.Length / sizeof(float))
            {
                int count = Math.Min(buffer.Length / sizeof(float), values.Length - begin);
                for (int i = 0; i < count; i++)
                    BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(i * sizeof(float)), BitConverter.SingleToInt32Bits(values[begin + i]));
                destination.Write(buffer, 0, count * sizeof(float));
            }
        }
    }

    private static void WriteTextEntry(ZipArchive archive, string name, string value)
    {
        using Stream stream = archive.CreateEntry(name, CompressionLevel.NoCompression).Open();
        byte[] bytes = Encoding.ASCII.GetBytes(value);
        stream.Write(bytes);
    }

    private sealed class PickleReader(Stream stream, Dictionary<string, ZipArchiveEntry> entries, string prefix, bool littleEndian)
    {
        private readonly BinaryReader _reader = new(stream, Utf8, leaveOpen: true);
        private readonly List<object?> _stack = [];
        private readonly Dictionary<int, object?> _memo = [];
        private readonly Dictionary<string, byte[]> _storage = new(StringComparer.Ordinal);
        private readonly object _mark = new();
        private readonly HashSet<object> _orderedDictionaries = new(ReferenceEqualityComparer.Instance);
        private long _storageBytes, _tensorBytes;

        public Dictionary<string, object?> Read()
        {
            if (_reader.ReadByte() != 0x80 || _reader.ReadByte() != 2)
                throw new InvalidDataException("Only PyTorch protocol-2 archives are supported.");
            for (int operations = 0; operations < MaxOperations; operations++)
            {
                byte op = _reader.ReadByte();
                switch (op)
                {
                    case (byte)'(': _stack.Add(_mark); break;
                    case (byte)'}': _stack.Add(new Dictionary<string, object?>(StringComparer.Ordinal)); break;
                    case (byte)']': _stack.Add(new List<object?>()); break;
                    case (byte)')': _stack.Add(Array.Empty<object?>()); break;
                    case (byte)'N': _stack.Add(null); break;
                    case 0x88: _stack.Add(true); break;
                    case 0x89: _stack.Add(false); break;
                    case (byte)'K': _stack.Add((int)_reader.ReadByte()); break;
                    case (byte)'M': _stack.Add((int)_reader.ReadUInt16()); break;
                    case (byte)'J': _stack.Add(_reader.ReadInt32()); break;
                    case 0x8a: ReadLong(); break;
                    case (byte)'G': ReadFloat(); break;
                    case (byte)'X': ReadUnicode(); break;
                    case (byte)'q': MemoPut(_reader.ReadByte()); break;
                    case (byte)'r': MemoPut(_reader.ReadInt32()); break;
                    case (byte)'h': MemoGet(_reader.ReadByte()); break;
                    case (byte)'j': MemoGet(_reader.ReadInt32()); break;
                    case (byte)'t': _stack.Add(ItemsSinceMark()); break;
                    case 0x85: Tuple(1); break;
                    case 0x86: Tuple(2); break;
                    case 0x87: Tuple(3); break;
                    case (byte)'s': SetItem(); break;
                    case (byte)'u': SetItems(); break;
                    case (byte)'a': Append(); break;
                    case (byte)'e': AppendItems(); break;
                    case (byte)'c': ReadGlobal(); break;
                    case (byte)'Q': ReadStorage(); break;
                    case (byte)'R': Reduce(); break;
                    case (byte)'b': Build(); break;
                    case (byte)'.':
                        if (_stack.Count != 1 || _stack[0] is not Dictionary<string, object?> result || _reader.BaseStream.ReadByte() != -1)
                            throw new InvalidDataException("Invalid PyTorch pickle root.");
                        return result;
                    default: throw new InvalidDataException($"Unsupported PyTorch pickle opcode 0x{op:x2}.");
                }
                if (_stack.Count > MaxOperations) throw new InvalidDataException("PyTorch pickle stack is too large.");
            }
            throw new InvalidDataException("PyTorch pickle is too complex.");
        }

        private void ReadLong()
        {
            int length = _reader.ReadByte();
            if (length > sizeof(long)) throw new InvalidDataException("PyTorch integer is too large.");
            byte[] bytes = ReadBytes(length);
            var value = new BigInteger(bytes, isUnsigned: false, isBigEndian: false);
            if (value < long.MinValue || value > long.MaxValue) throw new InvalidDataException("PyTorch integer is too large.");
            _stack.Add((long)value);
        }

        private void ReadFloat()
        {
            double value = BitConverter.Int64BitsToDouble(BinaryPrimitives.ReadInt64BigEndian(ReadBytes(sizeof(double))));
            if (!double.IsFinite(value)) throw new InvalidDataException("PyTorch metadata must be finite.");
            _stack.Add(value);
        }

        private void ReadUnicode()
        {
            uint length = _reader.ReadUInt32();
            if (length > MaxPickleBytes) throw new InvalidDataException("PyTorch string is too large.");
            _stack.Add(Utf8.GetString(ReadBytes((int)length)));
        }

        private byte[] ReadBytes(int count)
        {
            byte[] bytes = _reader.ReadBytes(count);
            if (bytes.Length != count) throw new EndOfStreamException();
            return bytes;
        }

        private void MemoPut(int index)
        {
            if (index < 0 || _memo.Count >= MaxOperations || !_memo.TryAdd(index, Peek()))
                throw new InvalidDataException("Invalid PyTorch pickle memo.");
        }

        private void MemoGet(int index)
        {
            if (!_memo.TryGetValue(index, out object? value)) throw new InvalidDataException("Invalid PyTorch pickle memo reference.");
            _stack.Add(value);
        }

        private object? Peek() => _stack.Count > 0 && !ReferenceEquals(_stack[^1], _mark) ? _stack[^1] :
            throw new InvalidDataException("Invalid PyTorch pickle stack.");

        private object? Pop()
        {
            object? value = Peek();
            _stack.RemoveAt(_stack.Count - 1);
            return value;
        }

        private object?[] ItemsSinceMark()
        {
            int mark = _stack.FindLastIndex(item => ReferenceEquals(item, _mark));
            if (mark < 0) throw new InvalidDataException("Missing PyTorch pickle mark.");
            object?[] values = _stack.Skip(mark + 1).ToArray();
            _stack.RemoveRange(mark, _stack.Count - mark);
            return values;
        }

        private void Tuple(int count)
        {
            if (_stack.Count < count || _stack.Skip(_stack.Count - count).Any(item => ReferenceEquals(item, _mark)))
                throw new InvalidDataException("Invalid PyTorch pickle tuple.");
            object?[] values = _stack.GetRange(_stack.Count - count, count).ToArray();
            _stack.RemoveRange(_stack.Count - count, count);
            _stack.Add(values);
        }

        private void SetItem()
        {
            object? value = Pop();
            if (Pop() is not string key || Peek() is not Dictionary<string, object?> dictionary || !dictionary.TryAdd(key, value))
                throw new InvalidDataException("Invalid PyTorch pickle dictionary.");
        }

        private void SetItems()
        {
            object?[] values = ItemsSinceMark();
            if (values.Length % 2 != 0 || Peek() is not Dictionary<string, object?> dictionary)
                throw new InvalidDataException("Invalid PyTorch pickle dictionary.");
            for (int i = 0; i < values.Length; i += 2)
                if (values[i] is not string key || !dictionary.TryAdd(key, values[i + 1]))
                    throw new InvalidDataException("Invalid PyTorch pickle dictionary key.");
        }

        private void Append()
        {
            object? value = Pop();
            if (Peek() is not List<object?> list) throw new InvalidDataException("Invalid PyTorch pickle list.");
            list.Add(value);
        }

        private void AppendItems()
        {
            object?[] values = ItemsSinceMark();
            if (Peek() is not List<object?> list) throw new InvalidDataException("Invalid PyTorch pickle list.");
            list.AddRange(values);
        }

        private void ReadGlobal()
        {
            string module = ReadLine(), name = ReadLine();
            _stack.Add((module, name) switch
            {
                ("torch", "FloatStorage") => Global.FloatStorage,
                ("torch._utils", "_rebuild_tensor") => Global.RebuildTensor,
                ("torch._utils", "_rebuild_tensor_v2") => Global.RebuildTensorV2,
                ("collections", "OrderedDict") => Global.OrderedDict,
                _ => throw new InvalidDataException("Unsupported PyTorch pickle global.")
            });
        }

        private string ReadLine()
        {
            var bytes = new List<byte>();
            while (true)
            {
                byte value = _reader.ReadByte();
                if (value == '\n') return Encoding.ASCII.GetString(bytes.ToArray());
                if (value > 127 || bytes.Count >= 256) throw new InvalidDataException("Invalid PyTorch pickle global.");
                bytes.Add(value);
            }
        }

        private void ReadStorage()
        {
            if (Pop() is not object?[] id || id.Length != 5 || id[0] as string != "storage" ||
                id[1] is not Global.FloatStorage || id[2] is not string key || key.Length is < 1 or > 16 ||
                key.Any(character => character is < '0' or > '9') || id[3] as string != "cpu")
                throw new InvalidDataException("Unsupported PyTorch storage.");
            int count = Integer(id[4]);
            if (count < 0 || count > MaxStorageElements || !entries.TryGetValue(prefix + "data/" + key, out ZipArchiveEntry? entry) ||
                entry.Length != (long)count * sizeof(float))
                throw new InvalidDataException("Invalid PyTorch storage size.");
            _stack.Add(new Storage(key, count));
        }

        private void Reduce()
        {
            if (Pop() is not object?[] arguments || Pop() is not Global callable)
                throw new InvalidDataException("Invalid PyTorch pickle reduction.");
            if (callable == Global.OrderedDict && arguments.Length == 0)
            {
                var dictionary = new Dictionary<string, object?>(StringComparer.Ordinal);
                _orderedDictionaries.Add(dictionary);
                _stack.Add(dictionary);
                return;
            }
            if (callable is not (Global.RebuildTensor or Global.RebuildTensorV2) ||
                arguments.Length < 4 || arguments[0] is not Storage storage ||
                arguments[2] is not object?[] dimensions || arguments[3] is not object?[] strides || dimensions.Length != strides.Length ||
                dimensions.Length > 8)
                throw new InvalidDataException("Unsupported PyTorch tensor.");
            int offset = Integer(arguments[1]);
            int[] shape = dimensions.Select(Integer).ToArray(), step = strides.Select(Integer).ToArray();
            if (offset < 0 || shape.Any(value => value < 0) || step.Any(value => value < 0))
                throw new InvalidDataException("Invalid PyTorch tensor shape.");
            long count = 1, last = offset;
            for (int i = 0; i < shape.Length; i++)
            {
                count = checked(count * shape[i]);
                if (shape[i] > 0) last = checked(last + (long)(shape[i] - 1) * step[i]);
                if (count > MaxStorageElements) throw new InvalidDataException("PyTorch tensor is too large.");
            }
            if ((count > 0 && last >= storage.Count) || (count == 0 && offset > storage.Count))
                throw new InvalidDataException("PyTorch tensor exceeds its storage.");
            _tensorBytes += count * sizeof(float);
            if (_tensorBytes > 256L * 1024 * 1024) throw new InvalidDataException("PyTorch tensors are too large.");
            byte[] bytes = GetStorage(storage);
            var result = new float[(int)count];
            for (int i = 0; i < result.Length; i++)
            {
                int remainder = i;
                long position = offset;
                for (int dimension = shape.Length - 1; dimension >= 0; dimension--)
                {
                    position += (long)(remainder % shape[dimension]) * step[dimension];
                    remainder /= shape[dimension];
                }
                ReadOnlySpan<byte> raw = bytes.AsSpan(checked((int)position * sizeof(float)), sizeof(float));
                int bits = littleEndian ? BinaryPrimitives.ReadInt32LittleEndian(raw) : BinaryPrimitives.ReadInt32BigEndian(raw);
                result[i] = BitConverter.Int32BitsToSingle(bits);
                if (!float.IsFinite(result[i])) throw new InvalidDataException("PyTorch tensors must be finite.");
            }
            _stack.Add(new Tensor(result, shape));
        }

        /// <summary>
        /// Accept only the <c>_metadata</c> attribute PyTorch attaches to state-dict <c>OrderedDict</c>s;
        /// module versions do not affect tensor values, so the attribute is discarded.
        /// </summary>
        private void Build()
        {
            if (Pop() is not Dictionary<string, object?> state || Peek() is not Dictionary<string, object?> target ||
                !_orderedDictionaries.Contains(target) || state.Count != 1 ||
                !state.TryGetValue("_metadata", out object? metadata) || metadata is not Dictionary<string, object?> modules ||
                modules.Values.Any(value => value is not Dictionary<string, object?> module ||
                    module.Values.Any(item => item is not (int or long or bool or null))))
                throw new InvalidDataException("Unsupported PyTorch object state.");
        }

        private byte[] GetStorage(Storage storage)
        {
            if (_storage.TryGetValue(storage.Key, out byte[]? bytes)) return bytes;
            _storageBytes += (long)storage.Count * sizeof(float);
            if (_storageBytes > 256L * 1024 * 1024) throw new InvalidDataException("PyTorch storages are too large.");
            bytes = new byte[checked(storage.Count * sizeof(float))];
            using Stream source = entries[prefix + "data/" + storage.Key].Open();
            source.ReadExactly(bytes);
            _storage.Add(storage.Key, bytes);
            return bytes;
        }
    }

    private sealed class PickleWriter(Stream stream)
    {
        private readonly BinaryWriter _writer = new(stream, Utf8, leaveOpen: true);
        private int _values;
        private long _tensorBytes;
        public List<Tensor> Tensors { get; } = [];

        public void Write(Dictionary<string, object?> value)
        {
            _writer.Write((byte)0x80);
            _writer.Write((byte)2);
            Value(value, 0);
            _writer.Write((byte)'.');
        }

        private void Value(object? value, int depth)
        {
            if (depth > 64 || ++_values > MaxOperations || stream.Length > MaxPickleBytes)
                throw new InvalidOperationException("PyTorch metadata is too complex.");
            switch (value)
            {
                case null: _writer.Write((byte)'N'); break;
                case bool flag: _writer.Write(flag ? (byte)0x88 : (byte)0x89); break;
                case int number: Integer(number); break;
                case long number: Integer(number); break;
                case double number when double.IsFinite(number):
                    _writer.Write((byte)'G');
                    Span<byte> bytes = stackalloc byte[sizeof(double)];
                    BinaryPrimitives.WriteInt64BigEndian(bytes, BitConverter.DoubleToInt64Bits(number));
                    _writer.Write(bytes);
                    break;
                case string text: String(text); break;
                case Tensor tensor: WriteTensor(tensor); break;
                case IReadOnlyDictionary<string, object?> dictionary:
                    _writer.Write((byte)'}');
                    if (dictionary.Count > 0)
                    {
                        _writer.Write((byte)'(');
                        foreach ((string key, object? item) in dictionary) { String(key); Value(item, depth + 1); }
                        _writer.Write((byte)'u');
                    }
                    break;
                case IReadOnlyList<object?> list:
                    _writer.Write((byte)']');
                    if (list.Count > 0)
                    {
                        _writer.Write((byte)'(');
                        foreach (object? item in list) Value(item, depth + 1);
                        _writer.Write((byte)'e');
                    }
                    break;
                default: throw new InvalidOperationException("Unsupported PyTorch metadata value.");
            }
        }

        private void Integer(long value)
        {
            if (value is >= 0 and <= byte.MaxValue) { _writer.Write((byte)'K'); _writer.Write((byte)value); }
            else if (value is >= 0 and <= ushort.MaxValue) { _writer.Write((byte)'M'); _writer.Write((ushort)value); }
            else if (value is >= int.MinValue and <= int.MaxValue) { _writer.Write((byte)'J'); _writer.Write((int)value); }
            else
            {
                byte[] bytes = new BigInteger(value).ToByteArray();
                _writer.Write((byte)0x8a);
                _writer.Write((byte)bytes.Length);
                _writer.Write(bytes);
            }
        }

        private void String(string value)
        {
            byte[] bytes = Utf8.GetBytes(value);
            if (bytes.Length > MaxPickleBytes) throw new InvalidOperationException("PyTorch metadata string is too large.");
            _writer.Write((byte)'X');
            _writer.Write(bytes.Length);
            _writer.Write(bytes);
        }

        private void GlobalValue(string module, string name)
        {
            _writer.Write((byte)'c');
            _writer.Write(Encoding.ASCII.GetBytes(module + "\n" + name + "\n"));
        }

        private void WriteTensor(Tensor tensor)
        {
            long count = 1;
            foreach (int dimension in tensor.Shape)
            {
                if (dimension < 0) throw new InvalidOperationException("Invalid PyTorch tensor shape.");
                count = checked(count * dimension);
            }
            if (count != tensor.Values.Length || count > MaxStorageElements || tensor.Values.Any(value => !float.IsFinite(value)))
                throw new InvalidOperationException("Invalid PyTorch tensor values.");
            _tensorBytes += count * sizeof(float);
            if (_tensorBytes > 256L * 1024 * 1024 || Tensors.Count >= 1024)
                throw new InvalidOperationException("PyTorch tensors are too large.");
            int index = Tensors.Count;
            Tensors.Add(tensor);
            GlobalValue("torch._utils", "_rebuild_tensor_v2");
            _writer.Write((byte)'(');
            _writer.Write((byte)'(');
            String("storage");
            GlobalValue("torch", "FloatStorage");
            String(index.ToString(System.Globalization.CultureInfo.InvariantCulture));
            String("cpu");
            Integer(count);
            _writer.Write((byte)'t');
            _writer.Write((byte)'Q');
            Integer(0);
            WriteTuple(tensor.Shape);
            var strides = new int[tensor.Shape.Length];
            int stride = 1;
            for (int i = strides.Length - 1; i >= 0; i--)
            {
                strides[i] = stride;
                stride = checked(stride * tensor.Shape[i]);
            }
            WriteTuple(strides);
            _writer.Write((byte)0x89);
            GlobalValue("collections", "OrderedDict");
            _writer.Write((byte)')');
            _writer.Write((byte)'R');
            _writer.Write((byte)'t');
            _writer.Write((byte)'R');
        }

        private void WriteTuple(int[] values)
        {
            if (values.Length == 0) { _writer.Write((byte)')'); return; }
            _writer.Write((byte)'(');
            foreach (int value in values) Integer(value);
            _writer.Write((byte)'t');
        }
    }

    internal static int Integer(object? value) => value switch
    {
        int number => number,
        long number when number is >= int.MinValue and <= int.MaxValue => (int)number,
        _ => throw new InvalidDataException("Invalid PyTorch integer.")
    };
}
