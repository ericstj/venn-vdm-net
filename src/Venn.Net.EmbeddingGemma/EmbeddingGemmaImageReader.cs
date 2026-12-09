using Microsoft.ML.OnnxRuntime;
using StbImageNext;

namespace VennNet;

/// <summary>Encodes RGB batches and image payloads with the pinned EmbeddingGemma 2 ONNX export.</summary>
public sealed class EmbeddingGemmaImageReader : IDisposable
{
    private static readonly string[] VisionInputs = ["pixel_values", "pixel_position_ids"];
    private static readonly string[] VisionOutputs = ["image_features"];
    private static readonly string[] TextInputs = ["input_ids", "attention_mask", "image_features", "video_features", "audio_features"];
    private static readonly string[] TextOutputs = ["sentence_embedding"];
    private readonly InferenceSession _vision;
    private readonly InferenceSession _text;
    private readonly bool _ownsText;
    private readonly RunOptions _runOptions = new();
    private readonly OrtValue _emptyFeatures = OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [0, 512]);
    private bool _disposed;

    private EmbeddingGemmaImageReader(InferenceSession vision, InferenceSession text, bool ownsText)
    {
        _vision = vision;
        _text = text;
        _ownsText = ownsText;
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
            return new EmbeddingGemmaImageReader(vision, text, ownsText: true);
        }
        catch
        {
            vision.Dispose();
            throw;
        }
    }

    internal static EmbeddingGemmaImageReader Load(string directory, InferenceSession sharedTextSession)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(sharedTextSession);
        using SessionOptions defaults = EmbeddingGemmaReader.CreateSessionOptions();
        var vision = new InferenceSession(Path.Combine(directory, "onnx", "vision_encoder.onnx"), defaults);
        return new EmbeddingGemmaImageReader(vision, sharedTextSession, ownsText: false);
    }

    /// <summary>Return the upstream vector tag for an image representation.</summary>
    public static VectorTag Tag(ImageRepresentation representation) => representation switch
    {
        ImageRepresentation.Image70 => new("venn-1", VectorTag.Venn1Revision, "image-70", 768, "image"),
        ImageRepresentation.Image280 => new("venn-1", VectorTag.Venn1Revision, "image-280", 768, "image"),
        ImageRepresentation.Thirds70 => new("venn-1", VectorTag.Venn1Revision, "image-thirds-70", 2304, "left", "center", "right"),
        _ => throw new ArgumentOutOfRangeException(nameof(representation)),
    };

    /// <summary>Return the upstream default image representation tag.</summary>
    public static VectorTag DefaultTag => new("venn-1", VectorTag.Venn1Revision, "image-default", 768, "image");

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

    /// <summary>Decode and embed base64-decoded image payloads using the selected image representation.</summary>
    /// <remarks>Accepts 1..512 images, at most 6 MB total encoded data, and 4 million pixels per image.</remarks>
    public float[][] EncodeImages(IReadOnlyList<ReadOnlyMemory<byte>> images,
        ImageRepresentation representation = ImageRepresentation.Thirds70, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(images);
        if (images.Count is < 1 or > 512 || images.Any(image => image.IsEmpty) ||
            images.Sum(image => (long)image.Length) > 6_000_000)
            throw new ArgumentException("Provide 1..512 nonempty images totaling at most 6 MB.", nameof(images));
        _ = Tag(representation);

        var vectors = new float[images.Count][];
        for (int i = 0; i < images.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            vectors[i] = EncodeImage(images[i].Span, representation);
        }
        return vectors;
    }

    private float[] EncodeImage(ReadOnlySpan<byte> encoded, ImageRepresentation representation)
    {
        (byte[] rgb, int height, int width) = DecodeRgbImage(encoded);
        return EncodeFrames(rgb, 1, height, width, representation)[0];
    }

    internal static (byte[] Rgb, int Height, int Width) DecodeRgbImage(ReadOnlySpan<byte> encoded)
    {
        if (encoded.IsEmpty || encoded.Length > 6_000_000)
            throw new InvalidDataException("Encoded image must contain 1..6 MB of data.");
        try
        {
            byte[] data = encoded.ToArray();
            using var stream = new MemoryStream(data, writable: false);
            ImageInfo? info = ImageInfo.FromStream(stream);
            if (info is null || info.Value.Width < 3 || info.Value.Height < 3 ||
                (long)info.Value.Width * info.Value.Height > 4_000_000)
                throw new InvalidDataException("Images must have at least 3x3 pixels and at most 4 million pixels.");
            ImageResult image = ImageResult.FromMemory(data, ColorComponents.RedGreenBlue);
            return (image.Data, image.Height, image.Width);
        }
        catch (InvalidDataException) { throw; }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            throw new InvalidDataException("The image payload is invalid or unsupported.", error);
        }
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
        if (_ownsText) _text.Dispose();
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
