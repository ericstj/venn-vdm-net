using System.Security.Cryptography;
using System.Text.Json;

namespace VennNet;

/// <summary>A frozen Venn cosine-abstention head loaded from a published model bundle.</summary>
public sealed class VennModel
{
    private readonly float[] _questionWeight, _firstBias, _lastWeight;
    private readonly PackedMatrix _stateWeight;
    private readonly float _lastBias, _noneIntercept, _headTemperature;
    internal const int Hidden = 512;

    private VennModel(SafetensorsFile tensors, float temperature)
    {
        Temperature = temperature;
        float[] firstWeight = tensors.Read("none.0.weight", Hidden, 2 * Dimensions);
        _stateWeight = new PackedMatrix(firstWeight, Hidden, 2 * Dimensions, 0, Dimensions);
        _questionWeight = new float[Hidden * Dimensions];
        for (int row = 0; row < Hidden; row++)
            firstWeight.AsSpan(row * 2 * Dimensions + Dimensions, Dimensions).CopyTo(_questionWeight.AsSpan(row * Dimensions));
        _firstBias = tensors.Read("none.0.bias", Hidden);
        _lastWeight = tensors.Read("none.2.weight", 1, Hidden);
        _lastBias = tensors.Read("none.2.bias", 1)[0];
        _noneIntercept = tensors.Read("none_intercept")[0];
        _headTemperature = tensors.Read("temperature")[0];
        if (!float.IsFinite(temperature) || temperature <= 0 || _headTemperature <= 0)
            throw new InvalidDataException("Model temperatures must be positive and finite.");
        Universal = UniversalHead.Create("CosineAbstention", new Dictionary<string, object?>
        {
            ["temperature"] = new TorchArchive.Tensor([_headTemperature], []),
            ["none_intercept"] = new TorchArchive.Tensor([_noneIntercept], []),
            ["none.0.weight"] = new TorchArchive.Tensor(firstWeight, [Hidden, 2 * Dimensions]),
            ["none.0.bias"] = new TorchArchive.Tensor(_firstBias, [Hidden]),
            ["none.2.weight"] = new TorchArchive.Tensor(_lastWeight, [1, Hidden]),
            ["none.2.bias"] = new TorchArchive.Tensor([_lastBias], [1])
        });
    }

    /// <summary>The published universal head as a frozen family base.</summary>
    internal UniversalHead Universal { get; }

    /// <summary>The dimension of venn-1 text vectors.</summary>
    public const int Dimensions = 768;

    /// <summary>The default calibration temperature for generic questions.</summary>
    public float Temperature { get; }

    /// <summary>Load a model directory containing the upstream manifest, config and safetensors file.</summary>
    public static VennModel Load(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "manifest.json")));
        JsonElement hashes = manifest.RootElement.GetProperty("sha256");
        var artifacts = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (JsonProperty property in hashes.EnumerateObject())
        {
            string name = property.Name;
            if (name is "." or ".." || name.Contains('/') || name.Contains('\\') || Path.IsPathRooted(name))
                throw new InvalidDataException("Invalid model artifact name.");
            string? expected = property.Value.GetString();
            byte[] data = File.ReadAllBytes(Path.Combine(directory, name));
            string actual = Convert.ToHexString(SHA256.HashData(data));
            if (!string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Model artifact '{name}' does not match the manifest.");
            artifacts.Add(name, data);
        }
        if (!artifacts.TryGetValue("config.json", out byte[]? configData) ||
            !artifacts.TryGetValue("universal.safetensors", out byte[]? weights))
            throw new InvalidDataException("Model manifest must include the config and universal head.");
        using JsonDocument config = JsonDocument.Parse(configData);
        JsonElement reader = config.RootElement.GetProperty("reader");
        if (config.RootElement.GetProperty("default_head").GetString() != "CosineAbstention" ||
            reader.GetProperty("id").GetString() != "google/embeddinggemma-2" ||
            reader.GetProperty("revision").GetString() != VectorTag.Venn1Revision ||
            reader.GetProperty("dimensions").GetInt32() != Dimensions)
            throw new InvalidDataException("Unsupported Venn model configuration.");
        float temperature = config.RootElement.GetProperty("choice_temperature").GetSingle();
        return new VennModel(SafetensorsFile.Load(weights), temperature);
    }

    /// <summary>Prepare option vectors and instructions once for repeated decisions.</summary>
    public PreparedQuestion Prepare(ReadOnlySpan<float> instructions, IReadOnlyList<VennOption> options, double? temperature = null)
        => new(this, instructions, options, temperature ?? Temperature);

    internal float[] QuestionBias(float[] question)
    {
        var bias = new float[Hidden];
        for (int row = 0; row < Hidden; row++)
            bias[row] = _firstBias[row] + VectorMath.Dot(question, _questionWeight.AsSpan(row * Dimensions, Dimensions));
        return bias;
    }

    /// <summary>
    /// Write the abstention logit of each normalized state to <c>logits[row * stride]</c>, splitting the
    /// projection across threads by output panel when <paramref name="parallel"/> is set.
    /// </summary>
    internal unsafe void NoneLogits(ReadOnlySpan<float> states, int count, float[] questionBias, Span<float> hidden,
        Span<float> logits, int stride, bool parallel)
    {
        ProjectStates(states, count, hidden, parallel);
        NoneLogitsFromProjection(hidden, count, questionBias, logits, stride);
    }

    internal unsafe void ProjectStates(ReadOnlySpan<float> states, int count, Span<float> hidden, bool parallel)
    {
        if (count < 0 || (long)states.Length < (long)count * Dimensions ||
            (long)hidden.Length < (long)count * _stateWeight.Rows)
            throw new ArgumentException("Buffers are too small for the requested rows.");
        if (parallel)
        {
            const int PanelsPerTask = 4, RowsPerTask = 64;
            PackedMatrix weight = _stateWeight;
            int panels = weight.Panels, panelTasks = (panels + PanelsPerTask - 1) / PanelsPerTask;
            fixed (float* input = states)
            fixed (float* output = hidden)
            {
                nint source = (nint)input, destination = (nint)output;
                Parallel.For(0, (count + RowsPerTask - 1) / RowsPerTask * panelTasks, VectorMath.Parallelism, task =>
                {
                    int start = task / panelTasks * RowsPerTask, rows = Math.Min(RowsPerTask, count - start);
                    int firstPanel = task % panelTasks * PanelsPerTask;
                    weight.Multiply(new ReadOnlySpan<float>((float*)source + start * Dimensions, rows * Dimensions), rows,
                        new Span<float>((float*)destination + start * weight.Rows, rows * weight.Rows), firstPanel,
                        Math.Min(panels, firstPanel + PanelsPerTask));
                });
            }
        }
        else _stateWeight.Multiply(states, count, hidden);
    }

    internal void NoneLogitsFromProjection(ReadOnlySpan<float> hidden, int count, float[] questionBias,
        Span<float> logits, int stride)
    {
        if (count < 0 || stride <= 0 || (long)hidden.Length < (long)count * Hidden || questionBias.Length != Hidden ||
            (long)logits.Length < (count == 0 ? 0 : (long)(count - 1) * stride + 1))
            throw new ArgumentException("Buffers are too small for the requested rows.");
        float intercept = _lastBias + _noneIntercept;
        Span<float> values = stackalloc float[Hidden];
        for (int row = 0; row < count; row++)
        {
            System.Numerics.Tensors.TensorPrimitives.Add(hidden.Slice(row * Hidden, Hidden), questionBias, values);
            logits[row * stride] = intercept + VectorMath.GeluDot(values, _lastWeight);
        }
    }

    internal float HeadTemperature => _headTemperature;
}

/// <summary>An option label and its vector in the venn-1 embedding space.</summary>
public sealed record VennOption(string Label, float[] Vector);
