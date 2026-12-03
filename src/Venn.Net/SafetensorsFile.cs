using System.Buffers.Binary;
using System.Text.Json;

namespace VennNet;

internal sealed class SafetensorsFile
{
    private readonly byte[] _data;
    private readonly JsonDocument _header;
    private readonly int _dataOffset;

    private SafetensorsFile(byte[] data, JsonDocument header, int dataOffset)
    {
        _data = data;
        _header = header;
        _dataOffset = dataOffset;
    }

    public static SafetensorsFile Load(byte[] data)
    {
        if (data.Length < 8)
            throw new InvalidDataException("Invalid safetensors header.");
        ulong length = BinaryPrimitives.ReadUInt64LittleEndian(data);
        if (length > (ulong)(data.Length - 8))
            throw new InvalidDataException("Invalid safetensors header length.");
        int offset = checked(8 + (int)length);
        return new SafetensorsFile(data, JsonDocument.Parse(data.AsMemory(8, (int)length)), offset);
    }

    public float[] Read(string name, params int[] shape)
    {
        if (!_header.RootElement.TryGetProperty(name, out JsonElement tensor) ||
            tensor.GetProperty("dtype").GetString() != "F32")
            throw new InvalidDataException($"Missing or unsupported F32 tensor '{name}'.");
        int[] actualShape = tensor.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        if (!actualShape.SequenceEqual(shape))
            throw new InvalidDataException($"Invalid shape for tensor '{name}'.");
        long[] offsets = tensor.GetProperty("data_offsets").EnumerateArray().Select(e => e.GetInt64()).ToArray();
        int count = shape.Aggregate(1, (a, b) => checked(a * b));
        if (offsets.Length != 2 || offsets[0] < 0 || offsets[1] < offsets[0] ||
            offsets[1] > _data.Length - _dataOffset || offsets[1] - offsets[0] != (long)count * 4)
            throw new InvalidDataException($"Invalid offsets for tensor '{name}'.");
        var result = new float[count];
        var bytes = _data.AsSpan(checked(_dataOffset + (int)offsets[0]), checked(count * 4));
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(i * 4, 4)));
            if (!float.IsFinite(result[i]))
                throw new InvalidDataException($"Tensor '{name}' contains a nonfinite value.");
        }
        return result;
    }
}
