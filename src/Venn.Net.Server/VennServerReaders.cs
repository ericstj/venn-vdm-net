namespace VennNet.Server;

internal sealed class VennServerReaders : IDisposable
{
    private readonly string _directory;
    private readonly object _gate = new();
    private readonly VennServingEmbeddingCache? _cache;
    private readonly Lazy<EmbeddingGemmaImageReader>? _image;
    private readonly Lazy<EmbeddingGemmaAudioReader>? _audio;
    private EmbeddingGemmaReader? _text;
    private volatile string _state = "idle";

    internal VennServerReaders(string directory, string? cachePath = null)
    {
        _directory = directory;
        if (!string.IsNullOrWhiteSpace(cachePath)) _cache = new VennServingEmbeddingCache(cachePath);
        if (File.Exists(Path.Combine(directory, "onnx", "vision_encoder.onnx")))
            _image = new(() => EmbeddingGemmaImageReader.Load(directory, GetText().Session));
        if (File.Exists(Path.Combine(directory, "onnx", "audio_encoder.onnx")))
            _audio = new(() => EmbeddingGemmaAudioReader.Load(directory, GetText().Session));
    }

    internal string State => _state;
    internal bool HasImage => _image is not null;
    internal bool HasAudio => _audio is not null;

    internal float[][] EncodeText(IReadOnlyList<string> texts, EmbeddingPrompt prompt, CancellationToken cancellationToken)
    {
        if (_cache is null) return GetText().EncodeBatch(texts, prompt, cancellationToken);
        string[] keys = texts.Select(text => VennServingEmbeddingCache.TextKey(text, prompt)).ToArray();
        return _cache.Encode(texts, keys, missing => GetText().EncodeBatch(missing, prompt, cancellationToken), cancellationToken);
    }

    internal float[][] EncodeImages(IReadOnlyList<ReadOnlyMemory<byte>> images, CancellationToken cancellationToken)
    {
        ValidateImages(images);
        if (_cache is null) return GetImageReader().EncodeImages(images, ImageRepresentation.Image280, cancellationToken);
        string[] keys = images.Select(image => VennServingEmbeddingCache.MediaKey("image", image.Span)).ToArray();
        return _cache.Encode(images, keys,
            missing => GetImageReader().EncodeImages(missing, ImageRepresentation.Image280, cancellationToken), cancellationToken);
    }

    internal float[][] EncodeFrames(ReadOnlyMemory<byte> rgb, int count, int height, int width, ImageRepresentation representation)
    {
        int frameBytes = ValidateFrames(rgb, count, height, width);
        if (_cache is null) return GetImageReader().EncodeFrames(rgb, count, height, width, representation);

        ReadOnlyMemory<byte>[] frames = Enumerable.Range(0, count)
            .Select(index => rgb.Slice(index * frameBytes, frameBytes)).ToArray();
        string representationTag = EmbeddingGemmaImageReader.Tag(representation).Representation;
        string[] keys = frames.Select(frame => VennServingEmbeddingCache.FrameKey(height, width, representationTag, frame.Span)).ToArray();
        return _cache.Encode(frames, keys, missing =>
        {
            var batch = new byte[checked(frameBytes * missing.Count)];
            for (int i = 0; i < missing.Count; i++) missing[i].Span.CopyTo(batch.AsSpan(i * frameBytes, frameBytes));
            return GetImageReader().EncodeFrames(batch, missing.Count, height, width, representation);
        }, CancellationToken.None);
    }

    internal float[][] EncodeAudio(IReadOnlyList<ReadOnlyMemory<byte>> audio, CancellationToken cancellationToken)
    {
        ValidateAudio(audio);
        if (_cache is null) return GetAudioReader().EncodeWavs(audio, cancellationToken);
        string[] keys = audio.Select(item => VennServingEmbeddingCache.MediaKey("audio", item.Span)).ToArray();
        return _cache.Encode(audio, keys, missing => GetAudioReader().EncodeWavs(missing, cancellationToken), cancellationToken);
    }

    internal void Preload(ILogger logger)
    {
        try { GetText(); }
        catch (VennDecisionApiException error) { logger.LogWarning("Text reader not preloaded: {Message}", error.Message); }
        catch (Exception error) { logger.LogError(error, "Text reader preload failed; requests will retry the load"); }
    }

    private EmbeddingGemmaReader GetText()
    {
        lock (_gate)
        {
            if (_text is not null) return _text;
            if (!File.Exists(Path.Combine(_directory, "tokenizer.model")) ||
                !File.Exists(Path.Combine(_directory, "onnx", "model.onnx")))
            {
                _state = "absent";
                throw new VennDecisionApiException("reader_missing",
                    "The EmbeddingGemma 2 ONNX reader is missing. Run download-embedder; vector states need no reader.", 503);
            }

            _state = "loading";
            try
            {
                _text = EmbeddingGemmaReader.Load(_directory);
                _state = "ready";
                return _text;
            }
            catch
            {
                _state = "error";
                throw;
            }
        }
    }

    private EmbeddingGemmaImageReader GetImageReader()
    {
        GetText();
        return _image?.Value ?? throw new VennDecisionApiException("reader_missing",
            "The EmbeddingGemma 2 vision reader is missing. Run download-embedder.", 503);
    }

    private EmbeddingGemmaAudioReader GetAudioReader()
    {
        GetText();
        return _audio?.Value ?? throw new VennDecisionApiException("reader_missing",
            "The EmbeddingGemma 2 audio reader is missing. Run download-embedder.", 503);
    }

    private static void ValidateImages(IReadOnlyList<ReadOnlyMemory<byte>> images)
    {
        ArgumentNullException.ThrowIfNull(images);
        if (images.Count is < 1 or > 512 || images.Any(image => image.IsEmpty) || images.Sum(image => (long)image.Length) > 6_000_000)
            throw new ArgumentException("Provide 1..512 nonempty images totaling at most 6 MB.", nameof(images));
    }

    private static void ValidateAudio(IReadOnlyList<ReadOnlyMemory<byte>> audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Count is < 1 or > 512 || audio.Any(item => item.IsEmpty) || audio.Sum(item => (long)item.Length) > 6_000_000)
            throw new ArgumentException("Provide 1..512 nonempty WAV payloads totaling at most 6 MB.", nameof(audio));
    }

    private static int ValidateFrames(ReadOnlyMemory<byte> rgb, int count, int height, int width)
    {
        long pixels = (long)height * width;
        if (count is < 1 or > 128 || height < 3 || width < 3 || pixels > 4_000_000 ||
            pixels * count * 3 > 64_000_000 || rgb.Length != pixels * count * 3)
            throw new ArgumentException("Provide 1..128 RGB frames, at most 4M pixels per frame and 64MB per batch.", nameof(rgb));
        return checked((int)(pixels * 3));
    }

    public void Dispose()
    {
        if (_audio is { IsValueCreated: true }) _audio.Value.Dispose();
        if (_image is { IsValueCreated: true }) _image.Value.Dispose();
        _text?.Dispose();
    }
}
