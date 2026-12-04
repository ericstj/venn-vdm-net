using Microsoft.Extensions.AI;

namespace VennNet;

/// <summary>Embeds text and applies the published Venn decision head.</summary>
public sealed class VennTextService
{
    private readonly VennModel _model;
    private readonly IEmbeddingGenerator<string, Embedding<float>> _embeddings;

    /// <summary>Create a text service over a universal Venn head and any compatible embedding generator.</summary>
    public VennTextService(VennModel model,
        IEmbeddingGenerator<string, Embedding<float>> embeddings)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _embeddings = embeddings ?? throw new ArgumentNullException(nameof(embeddings));
    }

    internal VennModel Model => _model;
    internal bool SupportsPromptEmbeddings => _embeddings is EmbeddingGemmaReader;

    internal Task<float[][]> EmbedBatchAsync(IReadOnlyList<string> texts, EmbeddingPrompt prompt, CancellationToken cancellationToken)
        => Task.FromResult(((EmbeddingGemmaReader)_embeddings).EncodeBatch(texts, prompt, cancellationToken));

    /// <summary>Embed a batch of texts with the classification reader used by this service.</summary>
    public Task<float[][]> EmbedBatchAsync(IReadOnlyList<string> texts, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        return EmbedAsync(texts.ToArray(), cancellationToken);
    }

    /// <summary>Embed instructions and option descriptions once, then return a reusable vector-native question.</summary>
    public async Task<PreparedQuestion> PrepareAsync(string instructions, IReadOnlyList<VennTextOption> options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(instructions);
        if (options.Count is < 1 or > 256 || options.Any(option => option is null ||
            string.IsNullOrEmpty(option.Label) || string.IsNullOrWhiteSpace(option.Description)) ||
            options.Select(option => option.Label).Distinct(StringComparer.Ordinal).Count() != options.Count ||
            options.Any(option => option.Label == "none"))
            throw new ArgumentException("Options need distinct nonempty labels (not 'none') and descriptions.", nameof(options));
        string[] texts = [instructions, .. options.Select(option => option.Description)];
        float[][] vectors = await EmbedAsync(texts, cancellationToken).ConfigureAwait(false);
        var labeledOptions = options.Select((option, i) => new VennOption(option.Label, vectors[i + 1])).ToArray();
        return _model.Prepare(vectors[0], labeledOptions);
    }

    /// <summary>Answer a text Choice question using the classification embedding prompt.</summary>
    public async Task<DecisionResult> ChoiceAsync(string state, string instructions,
        IReadOnlyList<VennTextOption> options, double? threshold = null, double? temperature = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(state);
        PreparedQuestion prepared = await PrepareAsync(instructions, options, cancellationToken).ConfigureAwait(false);
        float[] stateVector = (await EmbedAsync([state], cancellationToken).ConfigureAwait(false))[0];
        return prepared.Choice(stateVector, threshold, temperature);
    }

    /// <summary>Answer a text Score question using the classification embedding prompt.</summary>
    public async Task<ScoreResult> ScoreAsync(string state, string instructions,
        IReadOnlyList<VennTextOption> options, IReadOnlyList<double>? scores = null, double? threshold = null,
        double? temperature = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(state);
        PreparedQuestion prepared = await PrepareAsync(instructions, options, cancellationToken).ConfigureAwait(false);
        float[] stateVector = (await EmbedAsync([state], cancellationToken).ConfigureAwait(false))[0];
        return prepared.Score(stateVector, scores, threshold, temperature);
    }

    /// <summary>Answer a text Noul question using the classification embedding prompt.</summary>
    public async Task<DecisionResult> NoulAsync(string state, string instructions,
        IReadOnlyList<VennTextOption> options, double? threshold = null, double? temperature = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(state);
        PreparedQuestion prepared = await PrepareAsync(instructions, options, cancellationToken).ConfigureAwait(false);
        float[] stateVector = (await EmbedAsync([state], cancellationToken).ConfigureAwait(false))[0];
        return prepared.Noul(stateVector, threshold, temperature);
    }

    private async Task<float[][]> EmbedAsync(string[] texts, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        GeneratedEmbeddings<Embedding<float>> generated = await _embeddings
            .GenerateAsync(texts, cancellationToken: cancellationToken).ConfigureAwait(false);
        if (generated.Count != texts.Length)
            throw new InvalidDataException("The embedding generator returned an unexpected number of vectors.");
        var vectors = new float[texts.Length][];
        for (int i = 0; i < generated.Count; i++)
        {
            vectors[i] = generated[i].Vector.ToArray();
            if (vectors[i].Length != VennModel.Dimensions || vectors[i].Any(value => !float.IsFinite(value)))
                throw new InvalidDataException("The embedding generator returned an invalid venn-1 vector.");
        }
        return vectors;
    }
}

/// <summary>A decision option label and the text used to represent it in the embedding space.</summary>
public sealed record VennTextOption(string Label, string Description);
