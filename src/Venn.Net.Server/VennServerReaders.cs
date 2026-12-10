namespace VennNet.Server;

internal sealed class VennServerReaders : IDisposable
{
    private readonly string _directory;
    private readonly object _gate = new();
    private readonly Lazy<EmbeddingGemmaImageReader>? _image;
    private readonly Lazy<EmbeddingGemmaAudioReader>? _audio;
    private EmbeddingGemmaReader? _text;
    private volatile string _state = "idle";

    internal VennServerReaders(string directory)
    {
        _directory = directory;
        if (File.Exists(Path.Combine(directory, "onnx", "vision_encoder.onnx")))
            _image = new(() => EmbeddingGemmaImageReader.Load(directory, GetText().Session));
        if (File.Exists(Path.Combine(directory, "onnx", "audio_encoder.onnx")))
            _audio = new(() => EmbeddingGemmaAudioReader.Load(directory, GetText().Session));
    }

    internal string State => _state;
    internal bool HasImage => _image is not null;
    internal bool HasAudio => _audio is not null;

    internal float[][] EncodeText(IReadOnlyList<string> texts, EmbeddingPrompt prompt, CancellationToken cancellationToken)
        => GetText().EncodeBatch(texts, prompt, cancellationToken);

    internal float[][] EncodeImages(IReadOnlyList<ReadOnlyMemory<byte>> images, CancellationToken cancellationToken)
    {
        GetText();
        return _image!.Value.EncodeImages(images, ImageRepresentation.Image280, cancellationToken);
    }

    internal float[][] EncodeFrames(ReadOnlyMemory<byte> rgb, int count, int height, int width, ImageRepresentation representation)
    {
        GetText();
        return _image!.Value.EncodeFrames(rgb, count, height, width, representation);
    }

    internal float[][] EncodeAudio(IReadOnlyList<ReadOnlyMemory<byte>> audio, CancellationToken cancellationToken)
    {
        GetText();
        return _audio!.Value.EncodeWavs(audio, cancellationToken);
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

    public void Dispose()
    {
        if (_audio is { IsValueCreated: true }) _audio.Value.Dispose();
        if (_image is { IsValueCreated: true }) _image.Value.Dispose();
        _text?.Dispose();
    }
}
