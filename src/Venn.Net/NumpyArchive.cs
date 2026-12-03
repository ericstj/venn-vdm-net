using System.Buffers.Binary;
using System.Globalization;
using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;

namespace VennNet;

internal static class NumpyArchive
{
    private const int MaxHeaderLength = 65536;
    private static readonly byte[] Magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];

    public static void WriteLinear(Stream stream, ReadOnlySpan<double> weights, ReadOnlySpan<double> bias,
        int labels, int dimensions)
    {
        using var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true);
        WriteArray(archive, "W.npy", weights, [labels, dimensions]);
        WriteArray(archive, "b.npy", bias, [labels]);
    }

    public static (double[] Weights, double[] Bias) ReadLinear(string path, int labels, int dimensions)
    {
        using var archive = ZipFile.OpenRead(path);
        return (ReadArray(archive, "W.npy", [labels, dimensions]), ReadArray(archive, "b.npy", [labels]));
    }

    /// <summary>Write float64 arrays as <c>np.savez</c> does; an empty shape is a scalar.</summary>
    public static void Write(Stream stream, IEnumerable<(string Name, double[] Values, int[] Shape)> arrays)
    {
        using var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true);
        foreach ((string name, double[] values, int[] shape) in arrays) WriteArray(archive, name + ".npy", values, shape);
    }

    /// <summary>Read every array of an <c>.npz</c> archive as float64 with its shape (C order).</summary>
    public static Dictionary<string, (int[] Shape, double[] Values)> ReadAll(string path, long maxElements)
    {
        using var archive = ZipFile.OpenRead(path);
        var arrays = new Dictionary<string, (int[] Shape, double[] Values)>(StringComparer.Ordinal);
        long total = 0;
        foreach (ZipArchiveEntry entry in archive.Entries)
        {
            if (!entry.FullName.EndsWith(".npy", StringComparison.Ordinal) || entry.FullName.Contains('/'))
                throw new InvalidDataException("Unexpected entry in NumPy archive.");
            string name = entry.FullName[..^4];
            double[] values = ReadArray(archive, entry.FullName, null, maxElements - total, out int[] shape);
            total += values.Length;
            if (!arrays.TryAdd(name, (shape, values))) throw new InvalidDataException($"Duplicate NumPy array '{name}'.");
        }
        return arrays;
    }

    private static void WriteArray(ZipArchive archive, string name, ReadOnlySpan<double> values, int[] shape)
    {
        ZipArchiveEntry entry = archive.CreateEntry(name, CompressionLevel.NoCompression);
        using var stream = entry.Open();
        using var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: false);
        string dimensions = string.Join(", ", shape) + (shape.Length == 1 ? "," : "");
        string header = $"{{'descr': '<f8', 'fortran_order': False, 'shape': ({dimensions}), }}";
        int padding = (64 - (10 + header.Length + 1) % 64) % 64;
        byte[] headerBytes = Encoding.ASCII.GetBytes(header + new string(' ', padding) + "\n");
        writer.Write(Magic);
        writer.Write((byte)1);
        writer.Write((byte)0);
        writer.Write(checked((ushort)headerBytes.Length));
        writer.Write(headerBytes);
        foreach (double value in values) writer.Write(value);
    }

    private static double[] ReadArray(ZipArchive archive, string name, int[] expectedShape)
        => ReadArray(archive, name, expectedShape, long.MaxValue, out _);

    private static double[] ReadArray(ZipArchive archive, string name, int[]? expectedShape, long maxElements, out int[] actualShape)
    {
        ZipArchiveEntry[] entries = archive.Entries.Where(entry => entry.FullName == name).ToArray();
        if (entries.Length != 1) throw new InvalidDataException($"Expected one NumPy array '{name}'.");
        ZipArchiveEntry entry = entries[0];
        if (expectedShape is not null)
        {
            int expected = expectedShape.Aggregate(1, (a, b) => checked(a * b));
            if (entry.Length > (long)expected * 8 + MaxHeaderLength + 12)
                throw new InvalidDataException($"NumPy array '{name}' is too large.");
        }
        else if (entry.Length > Math.Min(maxElements, int.MaxValue / 8) * 8 + MaxHeaderLength + 12)
            throw new InvalidDataException($"NumPy array '{name}' is too large.");
        try
        {
            using Stream stream = entry.Open();
            Span<byte> prefix = stackalloc byte[8];
            stream.ReadExactly(prefix);
            if (!prefix[..6].SequenceEqual(Magic) || prefix[7] != 0 || prefix[6] is < 1 or > 3)
                throw new InvalidDataException($"Invalid NumPy array '{name}'.");
            Span<byte> lengthBytes = stackalloc byte[4];
            int lengthSize = prefix[6] == 1 ? 2 : 4;
            stream.ReadExactly(lengthBytes[..lengthSize]);
            uint headerLength = lengthSize == 2 ? BinaryPrimitives.ReadUInt16LittleEndian(lengthBytes) :
                BinaryPrimitives.ReadUInt32LittleEndian(lengthBytes);
            if (headerLength == 0 || headerLength > MaxHeaderLength)
                throw new InvalidDataException($"Invalid NumPy header in '{name}'.");
            byte[] headerBytes = new byte[headerLength];
            stream.ReadExactly(headerBytes);
            string header = Encoding.UTF8.GetString(headerBytes);
            Match dtype = Regex.Match(header, "['\"]descr['\"]\\s*:\\s*['\"](?<value>[<>=]f[48])['\"]", RegexOptions.CultureInvariant);
            Match order = Regex.Match(header, "['\"]fortran_order['\"]\\s*:\\s*(?<value>True|False)", RegexOptions.CultureInvariant);
            Match shape = Regex.Match(header, "['\"]shape['\"]\\s*:\\s*\\((?<value>[0-9,\\s]*)\\)", RegexOptions.CultureInvariant);
            if (!dtype.Success || !order.Success || !shape.Success)
                throw new InvalidDataException($"Unsupported NumPy header in '{name}'.");
            string[] dimensions = shape.Groups["value"].Value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            actualShape = new int[dimensions.Length];
            for (int i = 0; i < dimensions.Length; i++)
                if (!int.TryParse(dimensions[i], NumberStyles.None, CultureInfo.InvariantCulture, out actualShape[i]))
                    throw new InvalidDataException($"Invalid NumPy shape in '{name}'.");
            if (expectedShape is not null && !actualShape.AsSpan().SequenceEqual(expectedShape))
                throw new InvalidDataException($"Invalid NumPy shape in '{name}'.");
            long elements = 1;
            foreach (int size in actualShape) elements = checked(elements * size);
            if (elements > maxElements || elements > int.MaxValue / 8)
                throw new InvalidDataException($"NumPy array '{name}' is too large.");
            int count = (int)elements;
            int[] layout = actualShape;

            string format = dtype.Groups["value"].Value;
            int itemSize = format[2] - '0';
            bool littleEndian = format[0] == '<' || (format[0] == '=' && BitConverter.IsLittleEndian);
            byte[] bytes = new byte[checked(count * itemSize)];
            stream.ReadExactly(bytes);
            if (stream.ReadByte() != -1) throw new InvalidDataException($"Unexpected data in NumPy array '{name}'.");
            bool fortran = order.Groups["value"].Value == "True" && layout.Length == 2;
            var result = new double[count];
            for (int i = 0; i < count; i++)
            {
                ReadOnlySpan<byte> value = bytes.AsSpan(i * itemSize, itemSize);
                double number = itemSize == 8
                    ? BitConverter.Int64BitsToDouble(littleEndian ? BinaryPrimitives.ReadInt64LittleEndian(value) : BinaryPrimitives.ReadInt64BigEndian(value))
                    : BitConverter.Int32BitsToSingle(littleEndian ? BinaryPrimitives.ReadInt32LittleEndian(value) : BinaryPrimitives.ReadInt32BigEndian(value));
                if (!double.IsFinite(number)) throw new InvalidDataException($"NumPy array '{name}' contains a nonfinite value.");
                int target = fortran ? (i % layout[0]) * layout[1] + i / layout[0] : i;
                result[target] = number;
            }
            return result;
        }
        catch (EndOfStreamException error)
        {
            throw new InvalidDataException($"Truncated NumPy array '{name}'.", error);
        }
    }
}
