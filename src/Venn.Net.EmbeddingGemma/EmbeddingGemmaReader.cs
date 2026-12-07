using Microsoft.Extensions.AI;
using Microsoft.ML.OnnxRuntime;

namespace VennNet;

/// <summary>Text-only EmbeddingGemma 2 inference using the ONNX Community export.</summary>
public sealed class EmbeddingGemmaReader : IEmbeddingGenerator<string, Embedding<float>>
{
    private const int Dimensions = 768;
    private static readonly string[] InputNames = ["input_ids", "attention_mask", "image_features", "video_features", "audio_features"];
    private static readonly string[] OutputNames = ["sentence_embedding"];
    private readonly InferenceSession _session;
    private readonly GemmaTokenizer _tokenizer;
    private readonly string _prompt;
    private readonly RunOptions _runOptions = new();
    private readonly OrtValue _emptyFeatures = OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [0, 512]);
    private bool _disposed;

    internal InferenceSession Session => _session;

    private EmbeddingGemmaReader(InferenceSession session, GemmaTokenizer tokenizer, string prompt)
    {
        _session = session;
        _tokenizer = tokenizer;
        _prompt = prompt;
    }

    /// <summary>
    /// Create the session options used when <see cref="Load"/> is not given any: all graph optimizations,
    /// sequential execution and <paramref name="intraOpThreads"/> threads (null uses <see cref="DefaultIntraOpThreads"/>;
    /// 0 lets ONNX Runtime use one per physical core).
    /// </summary>
    /// <remarks>
    /// ONNX Runtime's one-per-physical-core default oversubscribes hybrid CPUs and can be several times slower
    /// under sustained load, so the default is capped.
    /// </remarks>
    public static SessionOptions CreateSessionOptions(int? intraOpThreads = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(intraOpThreads ?? 0, nameof(intraOpThreads));
        return new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            IntraOpNumThreads = intraOpThreads ?? DefaultIntraOpThreads
        };
    }

    /// <summary>Load tokenizer.model and onnx/model.onnx from a local model directory.</summary>
    public static EmbeddingGemmaReader Load(string directory, EmbeddingPrompt prompt = EmbeddingPrompt.Classification,
        SessionOptions? sessionOptions = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        string prefix = Prefix(prompt);
        var tokenizer = new GemmaTokenizer(Path.Combine(directory, "tokenizer.model"));
        string model = Path.Combine(directory, "onnx", "model.onnx");
        InferenceSession session;
        if (sessionOptions is null)
        {
            using SessionOptions defaults = CreateSessionOptions();
            session = new InferenceSession(model, defaults);
        }
        else session = new InferenceSession(model, sessionOptions);
        return new EmbeddingGemmaReader(session, tokenizer, prefix);
    }

    private static string Prefix(EmbeddingPrompt prompt)
        => prompt switch
        {
            EmbeddingPrompt.Classification => "task: classification | query: ",
            EmbeddingPrompt.SentenceSimilarity => "task: sentence similarity | query: ",
            EmbeddingPrompt.Clustering => "task: clustering | query: ",
            _ => throw new ArgumentOutOfRangeException(nameof(prompt))
        };

    /// <summary>The default maximum number of texts encoded per ONNX run.</summary>
    public const int DefaultBatchSize = 32;

    /// <summary>
    /// The default limit on padded tokens (rows times the longest row) per ONNX run. CPU inference gains little from
    /// batching and pays for every padding token, so only short texts are grouped.
    /// </summary>
    public const int DefaultMaxBatchTokens = 256;

    /// <summary>The intra-op thread count used by default: half the logical processors, between 1 and 8.</summary>
    public static int DefaultIntraOpThreads { get; } = Math.Clamp(Environment.ProcessorCount / 2, 1, 8);

    /// <summary>Encode and normalize one text in the pinned 768-dimensional representation.</summary>
    public float[] Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return EncodeBatch([text])[0];
    }

    /// <summary>
    /// Encode and normalize texts in right-padded batches, longest first, returning vectors in input order.
    /// Each run holds at most <paramref name="batchSize"/> texts and, unless it holds a single text,
    /// at most <paramref name="maxBatchTokens"/> padded tokens.
    /// </summary>
    public float[][] EncodeBatch(IReadOnlyList<string> texts, int batchSize = DefaultBatchSize, int maxBatchTokens = DefaultMaxBatchTokens)
        => EncodeBatch(texts, _prompt, batchSize, maxBatchTokens, CancellationToken.None);

    /// <summary>Encode texts with a specific task prompt using the same model session.</summary>
    public float[][] EncodeBatch(IReadOnlyList<string> texts, EmbeddingPrompt prompt,
        int batchSize = DefaultBatchSize, int maxBatchTokens = DefaultMaxBatchTokens)
        => EncodeBatch(texts, Prefix(prompt), batchSize, maxBatchTokens, CancellationToken.None);

    internal float[][] EncodeBatch(IReadOnlyList<string> texts, EmbeddingPrompt prompt, CancellationToken cancellationToken)
        => EncodeBatch(texts, Prefix(prompt), DefaultBatchSize, DefaultMaxBatchTokens, cancellationToken);

    private float[][] EncodeBatch(IReadOnlyList<string> texts, string prompt, int batchSize, int maxBatchTokens, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentOutOfRangeException.ThrowIfLessThan(batchSize, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxBatchTokens, 1);
        ObjectDisposedException.ThrowIf(_disposed, this);
        var tokens = new int[texts.Count][];
        for (int i = 0; i < tokens.Length; i++)
            tokens[i] = _tokenizer.Encode(texts[i] ?? throw new ArgumentException("Texts cannot be null.", nameof(texts)), prompt);
        int[] order = new int[tokens.Length];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) => tokens[b].Length != tokens[a].Length ? tokens[b].Length.CompareTo(tokens[a].Length) : a.CompareTo(b));
        var vectors = new float[tokens.Length][];
        for (int start = 0; start < order.Length;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Clamp(maxBatchTokens / tokens[order[start]].Length, 1, Math.Min(batchSize, order.Length - start));
            Run(tokens, order.AsSpan(start, count), vectors);
            start += count;
        }
        return vectors;
    }

    private void Run(int[][] tokens, ReadOnlySpan<int> rows, float[][] vectors)
    {
        int count = rows.Length, length = tokens[rows[0]].Length;
        var ids = new long[count * length];
        var mask = new long[count * length];
        for (int row = 0; row < count; row++)
        {
            int[] source = tokens[rows[row]];
            Span<long> destination = ids.AsSpan(row * length, source.Length);
            for (int i = 0; i < source.Length; i++) destination[i] = source[i];
            mask.AsSpan(row * length, source.Length).Fill(1);
        }
        long[] shape = [count, length];
        using OrtValue idsValue = OrtValue.CreateTensorValueFromMemory(ids, shape);
        using OrtValue maskValue = OrtValue.CreateTensorValueFromMemory(mask, shape);
        using IDisposableReadOnlyCollection<OrtValue> results = _session.Run(_runOptions, InputNames,
            [idsValue, maskValue, _emptyFeatures, _emptyFeatures, _emptyFeatures], OutputNames);
        ReadOnlySpan<float> output = results[0].GetTensorDataAsSpan<float>();
        if (output.Length != count * Dimensions)
            throw new InvalidDataException("Invalid embedding output from the ONNX model.");
        for (int row = 0; row < count; row++)
        {
            ReadOnlySpan<float> vector = output.Slice(row * Dimensions, Dimensions);
            double squared = 0;
            foreach (float value in vector)
            {
                if (!float.IsFinite(value)) throw new InvalidDataException("Invalid embedding output from the ONNX model.");
                squared += (double)value * value;
            }
            double norm = Math.Sqrt(squared);
            if (norm <= 1e-12) throw new InvalidDataException("The ONNX model returned a zero embedding.");
            var normalized = new float[Dimensions];
            for (int i = 0; i < normalized.Length; i++) normalized[i] = (float)(vector[i] / norm);
            vectors[rows[row]] = normalized;
        }
    }

    /// <inheritdoc />
    public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values,
        EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(values);
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        float[][] vectors = EncodeBatch(values as IReadOnlyList<string> ?? values.ToArray(), _prompt, DefaultBatchSize, DefaultMaxBatchTokens, cancellationToken);
        var output = new GeneratedEmbeddings<Embedding<float>>(vectors.Length);
        DateTimeOffset created = DateTimeOffset.UtcNow;
        foreach (float[] vector in vectors) output.Add(new Embedding<float>(vector) { CreatedAt = created });
        return Task.FromResult(output);
    }
    /// <inheritdoc />
    object? IEmbeddingGenerator.GetService(Type serviceType, object? serviceKey)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null :
            serviceType == typeof(EmbeddingGeneratorMetadata) ? new EmbeddingGeneratorMetadata("EmbeddingGemma2", defaultModelDimensions: 768) :
            serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _session.Dispose();
        _runOptions.Dispose();
        _emptyFeatures.Dispose();
        _disposed = true;
    }
}

/// <summary>Task prompt applied to the text before embedding.</summary>
public enum EmbeddingPrompt
{
    /// <summary>The Venn text classification prompt.</summary>
    Classification,
    /// <summary>The sentence similarity prompt.</summary>
    SentenceSimilarity,
    /// <summary>The clustering prompt.</summary>
    Clustering
}
