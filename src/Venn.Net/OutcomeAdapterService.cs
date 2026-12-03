namespace VennNet;

/// <summary>Answers nearest-outcome questions using a caller-owned outcome adapter.</summary>
public sealed class OutcomeAdapterService
{
    private readonly IOutcomeAdapter _adapter;

    /// <summary>Create a service for the supplied adapter without taking ownership of it.</summary>
    public OutcomeAdapterService(IOutcomeAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (adapter.Tag is null || string.IsNullOrWhiteSpace(adapter.Distance) || string.IsNullOrWhiteSpace(adapter.ReadAfterWrite))
            throw new ArgumentException("An adapter must declare its tag, distance and read-after-write semantics.", nameof(adapter));
        _adapter = adapter;
    }

    /// <summary>The adapter's vector representation.</summary>
    public VectorTag Tag => _adapter.Tag;
    /// <summary>The adapter's distance metric.</summary>
    public string Distance => _adapter.Distance;
    /// <summary>The adapter's visibility guarantees.</summary>
    public string ReadAfterWrite => _adapter.ReadAfterWrite;

    /// <summary>Choose an option from the nearest cases for one state.</summary>
    public OutcomeResult Decide(ReadOnlySpan<float> state, VectorTag tag, IReadOnlyList<string> options,
        int k = 11, int minSupport = 1, bool minimize = false, IReadOnlyDictionary<string, object?>? filters = null,
        bool exactMatch = false, double? unsupportedValue = null, double epsilon = 0, Random? random = null)
        => DecideBatch([state.ToArray()], tag, options, k, minSupport, minimize, filters, exactMatch,
            unsupportedValue, [epsilon], random)[0];

    /// <summary>Choose an option for each state with one batched adapter search.</summary>
    public OutcomeResult[] DecideBatch(IReadOnlyList<float[]> states, VectorTag tag, IReadOnlyList<string> options,
        int k = 11, int minSupport = 1, bool minimize = false, IReadOnlyDictionary<string, object?>? filters = null,
        bool exactMatch = false, double? unsupportedValue = null, IReadOnlyList<double>? epsilon = null, Random? random = null)
    {
        ArgumentNullException.ThrowIfNull(states);
        ArgumentNullException.ThrowIfNull(tag);
        ArgumentNullException.ThrowIfNull(options);
        if (!_adapter.Tag.Matches(tag)) throw new ArgumentException("Vector representation does not match the store.", nameof(tag));
        if (states.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(states));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024 || minSupport < 1 || minSupport > k) throw new ArgumentOutOfRangeException(nameof(k));
        if (unsupportedValue is not null && !double.IsFinite(unsupportedValue.Value)) throw new ArgumentOutOfRangeException(nameof(unsupportedValue));
        if (epsilon is not null && (epsilon.Count != states.Count || epsilon.Any(value => !double.IsFinite(value) || value < 0 || value > 1)))
            throw new ArgumentException("Provide one exploration probability in [0,1] per state.", nameof(epsilon));
        if (filters is not null) OutcomeStore.ValidateFilters(filters);

        float[][] queries = states.Select(state => VectorMath.ValidateAndCopy(state, tag.Dimensions, nameof(states))).ToArray();
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> neighbors =
            _adapter.Search(queries, options, k, filters, exactMatch);
        if (neighbors is null) throw new InvalidDataException("Outcome adapter returned an invalid option map.");
        foreach (string option in options)
            if (!neighbors.TryGetValue(option, out IReadOnlyList<IReadOnlyList<OutcomeEvidence>>? rows) || rows is null || rows.Count != states.Count)
                throw new InvalidDataException("Outcome adapter returned incomplete rows.");

        var result = new OutcomeResult[states.Count];
        for (int row = 0; row < result.Length; row++)
        {
            var statistics = new Dictionary<string, OutcomeStatistics>(options.Count, StringComparer.Ordinal);
            foreach (string option in options)
            {
                IReadOnlyList<OutcomeEvidence>? cases = neighbors[option][row];
                if (cases is null || cases.Count > k || cases.Any(item => item is null || item.Id is null ||
                    !double.IsFinite(item.Outcome) || !double.IsFinite(item.Distance)))
                    throw new InvalidDataException("Outcome adapter returned invalid evidence cases.");
                double? mean = null, spread = null, meanDistance = null;
                if (cases.Count > 0)
                {
                    mean = cases.Average(item => item.Outcome);
                    meanDistance = cases.Average(item => item.Distance);
                    spread = Math.Sqrt(cases.Average(item => (item.Outcome - mean.Value) * (item.Outcome - mean.Value)));
                }
                statistics.Add(option, new OutcomeStatistics(mean, cases.Count, spread, meanDistance,
                    cases.Select(item => item.Id).ToArray(), cases.Count >= minSupport));
            }
            result[row] = OutcomeStore.MakeDecision(statistics, options, minimize, unsupportedValue, epsilon?[row] ?? 0, random);
        }
        return result;
    }
}
