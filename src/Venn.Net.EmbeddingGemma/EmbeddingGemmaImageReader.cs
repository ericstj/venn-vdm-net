using Microsoft.ML.OnnxRuntime;

namespace VennNet;

/// <summary>Encodes RGB image batches with the pinned EmbeddingGemma 2 ONNX export.</summary>
public sealed class EmbeddingGemmaImageReader : IDisposable
{
    private static readonly string[] VisionInputs = ["pixel_values", "pixel_position_ids"];
    private static readonly string[] VisionOutputs = ["image_features"];
    private static readonly string[] TextInputs = ["input_ids", "attention_mask", "image_features", "video_features", "audio_features"];
    private static readonly string[] TextOutputs = ["sentence_embedding"];
    private readonly InferenceSession _vision;
    private readonly InferenceSession _text;
    private readonly RunOptions _runOptions = new();
    private readonly OrtValue _emptyFeatures = OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [0, 512]);
    private bool _disposed;

    private EmbeddingGemmaImageReader(InferenceSession vision, InferenceSession text)
    {
        _vision = vision;
        _text = text;
    }

    /// <summary>Load the full-precision vision and language ONNX models from a local model directory.</summary>
    public static EmbeddingGemmaImageReader Load(string directory, SessionOptions? sessionOptions = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        if (sessionOptions is null)
        {
            using SessionOptions defaults = EmbeddingGemmaReader.CreateSessionOptions();
            return Load(directory, defaults);
        }
        var vision = new InferenceSession(Path.Combine(directory, "onnx", "vision_encoder.onnx"), sessionOptions);
        try
        {
            var text = new InferenceSession(Path.Combine(directory, "onnx", "model.onnx"), sessionOptions);
            return new EmbeddingGemmaImageReader(vision, text);
        }
        catch
        {
            vision.Dispose();
            throw;
        }
    }

    /// <summary>Return the upstream vector tag for an image representation.</summary>
    public static VectorTag Tag(ImageRepresentation representation) => representation switch
    {
        ImageRepresentation.Image70 => new("venn-1", VectorTag.Venn1Revision, "image-70", 768, "image"),
        ImageRepresentation.Image280 => new("venn-1", VectorTag.Venn1Revision, "image-280", 768, "image"),
        ImageRepresentation.Thirds70 => new("venn-1", VectorTag.Venn1Revision, "image-thirds-70", 2304, "left", "center", "right"),
        _ => throw new ArgumentOutOfRangeException(nameof(representation)),
    };

    /// <summary>Encode a contiguous batch of uint8 RGB frames with shared height and width.</summary>
    /// <remarks>Each frame must contain at most four million pixels; the batch is limited to 128 frames and 64 million bytes.</remarks>
    public float[][] EncodeFrames(ReadOnlyMemory<byte> rgb, int count, int height, int width,
        ImageRepresentation representation = ImageRepresentation.Thirds70)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        VectorTag tag = Tag(representation);
        long pixels = (long)height * width;
        if (count is < 1 or > 128 || height < 3 || width < 3 || pixels > 4_000_000 ||
            pixels * count * 3 > 64_000_000 || rgb.Length != pixels * count * 3)
            throw new ArgumentException("Provide 1..128 RGB frames, at most 4M pixels per frame and 64MB per batch.", nameof(rgb));
        int frameBytes = checked((int)(pixels * 3));
        var results = new float[count][];
        for (int row = 0; row < count; row++)
        {
            ReadOnlySpan<byte> frame = rgb.Span.Slice(row * frameBytes, frameBytes);
            int parts = representation == ImageRepresentation.Thirds70 ? 3 : 1;
            var vector = new float[tag.Dimensions];
            for (int part = 0; part < parts; part++)
            {
                int left = parts == 1 ? 0 : part switch { 0 => 0, 1 => width / 3, _ => width == 320 ? 213 : 2 * width / 3 };
                int right = parts == 1 ? width : part switch { 0 => width / 3, 1 => width == 320 ? 213 : 2 * width / 3, _ => width };
                ImagePatches patches = ImagePreprocessor.Prepare(frame, height, width, left, right,
                    representation == ImageRepresentation.Image280 ? 280 : 70);
                float[] partVector = EncodePart(patches);
                partVector.CopyTo(vector, part * 768);
            }
            Normalize(vector);
            results[row] = vector;
        }
        return results;
    }

    private float[] EncodePart(ImagePatches patches)
    {
        using OrtValue pixels = OrtValue.CreateTensorValueFromMemory(patches.Pixels, [1, patches.MaxPatches, 768]);
        using OrtValue positions = OrtValue.CreateTensorValueFromMemory(patches.Positions, [1, patches.MaxPatches, 2]);
        using IDisposableReadOnlyCollection<OrtValue> visionOutput = _vision.Run(_runOptions, VisionInputs, [pixels, positions], VisionOutputs);
        int length = patches.SoftTokens + 4;
        var ids = new long[length];
        var mask = new long[length];
        ids[0] = 2;
        ids[1] = 255999;
        Array.Fill(ids, 258880, 2, patches.SoftTokens);
        ids[^2] = 258882;
        ids[^1] = 1;
        Array.Fill(mask, 1);
        using OrtValue inputIds = OrtValue.CreateTensorValueFromMemory(ids, [1, length]);
        using OrtValue attentionMask = OrtValue.CreateTensorValueFromMemory(mask, [1, length]);
        using IDisposableReadOnlyCollection<OrtValue> result = _text.Run(_runOptions, TextInputs,
            [inputIds, attentionMask, visionOutput[0], _emptyFeatures, _emptyFeatures], TextOutputs);
        float[] vector = result[0].GetTensorDataAsSpan<float>().ToArray();
        if (vector.Length != 768) throw new InvalidDataException("Invalid embedding output from the ONNX model.");
        Normalize(vector);
        return vector;
    }

    private static void Normalize(Span<float> vector)
    {
        double squared = 0;
        foreach (float value in vector)
        {
            if (!float.IsFinite(value)) throw new InvalidDataException("Invalid embedding output from the ONNX model.");
            squared += (double)value * value;
        }
        double norm = Math.Sqrt(squared);
        if (norm <= 1e-12) throw new InvalidDataException("The ONNX model returned a zero embedding.");
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _vision.Dispose();
        _text.Dispose();
        _runOptions.Dispose();
        _emptyFeatures.Dispose();
        _disposed = true;
    }
}

/// <summary>Image token budget and field layout.</summary>
public enum ImageRepresentation
{
    /// <summary>Embed the whole frame with a 70-soft-token budget.</summary>
    Image70,
    /// <summary>Embed the whole frame with a 280-soft-token budget.</summary>
    Image280,
    /// <summary>Embed the left, center and right fields with 70 soft tokens each.</summary>
    Thirds70,
}
