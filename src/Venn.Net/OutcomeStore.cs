namespace VennNet;

/// <summary>An in-memory store of option outcomes searched by squared Euclidean distance.</summary>
public sealed class OutcomeStore : IOutcomeAdapter
{
    private const int ParallelRows = 8192;
    private readonly Dictionary<string, OptionCases> _cases = new(StringComparer.Ordinal);
    private readonly object _gate = new();

    /// <summary>Create an empty store for one vector representation.</summary>
    public OutcomeStore(VectorTag tag) => Tag = tag ?? throw new ArgumentNullException(nameof(tag));

    /// <summary>The representation of vectors in this store.</summary>
    public VectorTag Tag { get; }

    /// <summary>Writes are immediately visible; reads and writes are serialized in-process.</summary>
    public string ReadAfterWrite => "immediate in-process; reads and writes are serialized by the store";

    /// <summary>Distances are squared Euclidean distances.</summary>
    public string Distance => "squared_l2";

    /// <summary>Search stored cases, applying metadata filters before nearest-neighbor selection.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(options);
        if (queries.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(queries));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        if (filters is not null) ValidateFilters(filters);

        float[][] copiedQueries = queries.Select(query => VectorMath.ValidateAndCopy(query, Tag.Dimensions, nameof(queries))).ToArray();
        if (exactMatch)
            foreach (float[] query in copiedQueries) QuantizeExactQuery(query, nameof(queries));
        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(options.Count, StringComparer.Ordinal);
        lock (_gate)
        {
            foreach (string option in options)
            {
                var rowsForOption = new IReadOnlyList<OutcomeEvidence>[copiedQueries.Length];
                _cases.TryGetValue(option, out OptionCases? rows);
                int[]? eligible = null;
                if (rows is not null && filters is not null)
                {
                    var matches = new List<int>();
                    for (int row = 0; row < rows.Count; row++)
                        if (Matches(rows.Metadata[row], filters)) matches.Add(row);
                    eligible = matches.ToArray();
                }
                for (int queryIndex = 0; queryIndex < copiedQueries.Length; queryIndex++)
                {
                    float[] query = copiedQueries[queryIndex];
                    if (rows is null)
                    {
                        rowsForOption[queryIndex] = Array.Empty<OutcomeEvidence>();
                        continue;
                    }
                    int exact = exactMatch ? LastHalfKeyMatch(rows, eligible, query) : -1;
                    Neighbor[] neighbors = exact >= 0 ? [new Neighbor(0, exact)] : Nearest(rows, eligible, query, k, parallel: false);
                    rowsForOption[queryIndex] = neighbors.Select(neighbor =>
                        new OutcomeEvidence(rows.Ids[neighbor.Row], rows.Outcomes[neighbor.Row], neighbor.Distance)).ToArray();
                }
                result.Add(option, rowsForOption);
            }
        }
        return result;
    }

    /// <summary>Add a case. Input vectors and metadata are copied.</summary>
    public void Add(string option, string id, ReadOnlySpan<float> vector, double outcome,
        IReadOnlyDictionary<string, object?>? metadata = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(option);
        ArgumentException.ThrowIfNullOrEmpty(id);
        if (!double.IsFinite(outcome)) throw new ArgumentOutOfRangeException(nameof(outcome));
        float[] copy = VectorMath.ValidateAndCopy(vector, Tag.Dimensions, nameof(vector));
        var attributes = metadata is null ? new Dictionary<string, object?>(StringComparer.Ordinal) :
            new Dictionary<string, object?>(metadata, StringComparer.Ordinal);
        ValidateFilters(attributes);
        lock (_gate)
        {
            if (!_cases.TryGetValue(option, out OptionCases? rows)) _cases.Add(option, rows = new OptionCases(Tag.Dimensions));
            rows.Add(id, copy, outcome, attributes);
        }
    }

    /// <summary>Choose the option whose nearest cases have the best mean outcome.</summary>
    public OutcomeResult Decide(ReadOnlySpan<float> state, VectorTag tag, IReadOnlyList<string> options,
        int k = 11, int minSupport = 1, bool minimize = false, IReadOnlyDictionary<string, object?>? filters = null,
        bool exactMatch = false, double? unsupportedValue = null, double epsilon = 0, Random? random = null)
    {
        ArgumentNullException.ThrowIfNull(tag);
        ArgumentNullException.ThrowIfNull(options);
        if (!Tag.Matches(tag)) throw new ArgumentException("Vector representation does not match the store.", nameof(tag));
        float[] query = VectorMath.ValidateAndCopy(state, Tag.Dimensions, nameof(state));
        if (options.Count is < 1 or > 256 || options.Any(s => string.IsNullOrEmpty(s) || s == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024 || minSupport < 1 || minSupport > k) throw new ArgumentOutOfRangeException(nameof(k));
        if (!double.IsFinite(epsilon) || epsilon < 0 || epsilon > 1) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (unsupportedValue is not null && !double.IsFinite(unsupportedValue.Value)) throw new ArgumentOutOfRangeException(nameof(unsupportedValue));
        if (filters is not null) ValidateFilters(filters);
        if (exactMatch) QuantizeExactQuery(query, nameof(state));

        Dictionary<string, OutcomeStatistics> statistics;
        lock (_gate) statistics = Statistics(query, options, k, minSupport, filters, exactMatch, parallel: true);
        return MakeDecision(statistics, options, minimize, unsupportedValue, epsilon, random);
    }

    internal static OutcomeResult MakeDecision(Dictionary<string, OutcomeStatistics> statistics, IReadOnlyList<string> options,
        bool minimize, double? unsupportedValue, double epsilon, Random? random)
    {
        string? answer = BestAnswer(statistics, options, minimize);
        double sign = minimize ? -1 : 1;
        double[] utilities = options.Select(o => statistics[o].Supported ? statistics[o].Mean!.Value * sign :
            unsupportedValue is null ? double.NegativeInfinity : unsupportedValue.Value * sign).ToArray();
        double max = utilities.Max();
        int[] greedy = double.IsNegativeInfinity(max) ? Enumerable.Range(0, options.Count).ToArray() :
            Enumerable.Range(0, options.Count).Where(i => utilities[i] == max).ToArray();
        random ??= Random.Shared;
        bool explore = random.NextDouble() < epsilon;
        int action = explore ? random.Next(options.Count) : greedy[random.Next(greedy.Length)];
        double propensity = epsilon / options.Count + (greedy.Contains(action) ? (1 - epsilon) / greedy.Length : 0);
        return new OutcomeResult(answer ?? "none", options[action], statistics, propensity,
            explore || !statistics[options[action]].Supported, minimize);
    }

    /// <summary>Train a bilinear head to imitate this store's greedy outcome decisions.</summary>
    public BilinearOutcomeHead FitBehaviorCloningHead(IReadOnlyList<string> options, bool minimize = false,
        int k = 11, int rank = 16, int epochs = 20, double learningRate = 0.01, int seed = 0)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Count is < 2 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        float[][] examples;
        int[] targets;
        lock (_gate)
        {
            examples = options.Where(_cases.ContainsKey).SelectMany(option =>
                Enumerable.Range(0, _cases[option].Count).Select(row => _cases[option].Vector(row).ToArray())).ToArray();
            if (examples.Length < 10)
                throw new InvalidOperationException("At least 10 stored cases are required to fit a behavior-cloning head.");
            var labelIndices = options.Select((label, index) => (label, index))
                .ToDictionary(item => item.label, item => item.index, StringComparer.Ordinal);
            targets = new int[examples.Length];
            Parallel.For(0, examples.Length, i =>
            {
                string? answer = BestAnswer(Statistics(examples[i], options, k, 1, null, false, parallel: false), options, minimize);
                targets[i] = answer is null ? 0 : labelIndices[answer];
            });
        }

        return BilinearOutcomeHead.Fit(examples, targets, options, rank: rank, epochs: epochs, learningRate: learningRate, seed: seed);
    }

    /// <summary>Compile selected stored outcomes into a validated behavior-cloning or advantage-weighted head.</summary>
    /// <remarks>Insertion-order chunks stay together in the train, early-stop and report slices.</remarks>
    public OutcomeHeadTrainingResult FitHead(IReadOnlyList<string> options,
        OutcomeTrainingObjective objective = OutcomeTrainingObjective.AdvantageWeightedRegression,
        IReadOnlyList<float[]>? optionVectors = null, bool minimize = false, int k = 11,
        bool exactMatch = false, double? unsupportedValue = null, int rank = 16, int maxEpochs = 20,
        int patience = 3, int batchSize = 4096, double learningRate = 0.001, double weightDecay = 0.01, int seed = 0)
        => FitHead(options, OutcomeTrainingOptimizer.AdamW, null, objective, optionVectors, minimize, k, exactMatch,
            unsupportedValue, rank, maxEpochs, patience, batchSize, learningRate, weightDecay, seed);

    /// <summary>Compile stored outcomes using the selected optimizer for the bilinear head.</summary>
    public OutcomeHeadTrainingResult FitHead(IReadOnlyList<string> options,
        OutcomeTrainingOptimizer optimizer, double? muonLearningRate = null,
        OutcomeTrainingObjective objective = OutcomeTrainingObjective.AdvantageWeightedRegression,
        IReadOnlyList<float[]>? optionVectors = null, bool minimize = false, int k = 11,
        bool exactMatch = false, double? unsupportedValue = null, int rank = 16, int maxEpochs = 20,
        int patience = 3, int batchSize = 4096, double learningRate = 0.001, double weightDecay = 0.01, int seed = 0)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (!Enum.IsDefined(objective)) throw new ArgumentOutOfRangeException(nameof(objective));
        if (k is < 1 or > 1024 || rank is < 1 or > 256 || maxEpochs is < 1 or > 100 || patience < 1 || batchSize < 1 || seed < 0)
            throw new ArgumentOutOfRangeException(nameof(k), "Invalid fitting settings.");
        if (!double.IsFinite(learningRate) || learningRate <= 0 || !double.IsFinite(weightDecay) || weightDecay < 0 ||
            (unsupportedValue is not null && !double.IsFinite(unsupportedValue.Value)))
            throw new ArgumentOutOfRangeException(nameof(learningRate), "Fitting settings and utility priors must be finite.");
        double? matrixRate = MuonMatrix.Validate(optimizer, learningRate, muonLearningRate);
        if (optionVectors is not null && (optionVectors.Count != options.Count || optionVectors.Count == 0 ||
            optionVectors[0] is null || optionVectors[0].Length == 0 || optionVectors.Any(vector =>
                vector is null || vector.Length != optionVectors[0].Length || vector.Any(value => !float.IsFinite(value)))))
            throw new ArgumentException("Provide one finite vector of the same size per option.", nameof(optionVectors));

        string[] labels = options.ToArray();
        float[][] states;
        int[] actions, split, greedy;
        double[] outcomes, baseline;
        lock (_gate)
        {
            var stateList = new List<float[]>();
            var actionList = new List<int>();
            var outcomeList = new List<double>();
            var partitions = new List<(int Start, int Count, int Option)>();
            for (int option = 0; option < labels.Length; option++)
            {
                int start = stateList.Count;
                if (_cases.TryGetValue(labels[option], out OptionCases? rows))
                {
                    for (int row = 0; row < rows.Count; row++)
                    {
                        float[] vector = rows.Vector(row).ToArray();
                        for (int j = 0; j < vector.Length; j++) vector[j] = (float)(Half)vector[j];
                        if (vector.Any(value => !float.IsFinite(value)))
                            throw new InvalidOperationException("Stored keys must remain finite as float16 values.");
                        float outcome = (float)rows.Outcomes[row];
                        if (!float.IsFinite(outcome)) throw new InvalidOperationException("Stored outcomes must fit in float32.");
                        stateList.Add(vector);
                        actionList.Add(option);
                        outcomeList.Add(outcome);
                    }
                }
                partitions.Add((start, stateList.Count - start, option));
            }
            if (stateList.Count < 320) throw new InvalidOperationException("At least 320 selected stored cases are required to fit a head.");
            states = stateList.ToArray();
            actions = actionList.ToArray();
            outcomes = outcomeList.ToArray();
            split = OutcomeSplits(partitions, states.Length, seed);
            greedy = new int[states.Length];
            baseline = new double[states.Length];
            Parallel.For(0, states.Length, row =>
            {
                (greedy[row], baseline[row]) = MemoryPolicy(states[row], labels, k, minimize, exactMatch, unsupportedValue);
            });
        }

        double? tau = null;
        double[]? weights = null;
        int[] targets = greedy;
        if (objective == OutcomeTrainingObjective.AdvantageWeightedRegression)
        {
            targets = actions;
            double[] trainingOutcomes = outcomes.Where((_, row) => split[row] == 0).ToArray();
            double mean = trainingOutcomes.Average();
            double spread = Math.Sqrt(trainingOutcomes.Average(value => (value - mean) * (value - mean)));
            tau = spread > 0 ? spread : 1;
            double sign = minimize ? -1 : 1;
            weights = outcomes.Select((value, row) => Math.Exp(Math.Min(Math.Log(20), sign * (value - baseline[row]) / tau.Value))).ToArray();
        }
        BilinearOutcomeHead.TrainingFit fit = BilinearOutcomeHead.FitWithValidation(states, targets, labels, optionVectors,
            weights, rank, maxEpochs, batchSize, learningRate, weightDecay, seed, split, patience, optimizer, matrixRate);
        int[] reportRows = Enumerable.Range(0, states.Length).Where(row => split[row] == 2).ToArray();
        int labelMatches = 0, actionMatches = 0;
        foreach (int row in reportRows)
        {
            string answer = fit.Head.Decide(states[row]);
            if (answer == labels[targets[row]]) labelMatches++;
            if (answer == labels[actions[row]]) actionMatches++;
        }
        var report = new OutcomeHeadTrainingReport(objective, minimize, states.Length, split.Count(value => value == 0),
            split.Count(value => value == 1), reportRows.Length, fit.Epochs, fit.BestEpoch, fit.ValidationLosses,
            fit.TrainLoss, fit.ValidationLoss!.Value, fit.ReportLoss!.Value,
            (double)labelMatches / reportRows.Length, (double)actionMatches / reportRows.Length,
            (double)greedy.Where((value, row) => value == actions[row]).Count() / states.Length, tau)
        { MuonLearningRate = matrixRate };
        return new OutcomeHeadTrainingResult(fit.Head, report);
    }

    private (int Greedy, double Baseline) MemoryPolicy(float[] query, string[] options, int k,
        bool minimize, bool exactMatch, double? unsupportedValue)
    {
        double sign = minimize ? -1 : 1;
        double best = double.NegativeInfinity;
        int greedy = 0;
        var pool = new List<(double Distance, double Outcome)>();
        for (int option = 0; option < options.Length; option++)
        {
            double? mean = unsupportedValue;
            if (_cases.TryGetValue(options[option], out OptionCases? rows))
            {
                int exact = exactMatch ? LastHalfKeyMatch(rows, null, query) : -1;
                Neighbor[] neighbors = exact >= 0 ? [new Neighbor(0, exact)] : Nearest(rows, null, query, k, parallel: false);
                if (neighbors.Length > 0)
                {
                    double sum = 0;
                    foreach (Neighbor neighbor in neighbors)
                    {
                        double outcome = rows.Outcomes[neighbor.Row];
                        sum += outcome;
                        pool.Add((neighbor.Distance, outcome));
                    }
                    mean = sum / neighbors.Length;
                }
            }
            if (mean is not null && sign * mean.Value > best)
            {
                best = sign * mean.Value;
                greedy = option;
            }
        }
        double baseline = pool.Count == 0 ? 0 : pool.OrderBy(item => item.Distance).Take(k).Average(item => item.Outcome);
        return (greedy, baseline);
    }

    private static int[] OutcomeSplits(List<(int Start, int Count, int Option)> partitions, int count, int seed)
    {
        const int chunkSize = 64;
        var split = new int[count];
        var chunks = new List<(int Start, int Length)>();
        foreach ((int start, int length, int option) in partitions)
        {
            int chunkCount = (length + chunkSize - 1) / chunkSize;
            int[] assignment = ChunkAssignments(chunkCount, unchecked(seed * 7 + option));
            for (int chunk = 0; chunk < chunkCount; chunk++)
            {
                int chunkStart = start + chunk * chunkSize;
                int chunkLength = Math.Min(chunkSize, start + length - chunkStart);
                chunks.Add((chunkStart, chunkLength));
                Array.Fill(split, assignment[chunk], chunkStart, chunkLength);
            }
        }
        if (!Enumerable.Range(0, 3).All(value => split.Contains(value)))
        {
            int[] assignment = ChunkAssignments(chunks.Count, seed);
            for (int i = 0; i < chunks.Count; i++) Array.Fill(split, assignment[i], chunks[i].Start, chunks[i].Length);
        }
        return split;
    }

    private static int[] ChunkAssignments(int count, int seed)
    {
        int[] order = Enumerable.Range(0, count).ToArray();
        var random = new Random(seed);
        for (int i = order.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }
        int train = (int)Math.Round(count * 0.6), validation = (int)Math.Round(count * 0.2);
        var assignments = new int[count];
        for (int i = 0; i < count; i++) assignments[order[i]] = i < train ? 0 : i < train + validation ? 1 : 2;
        return assignments;
    }

    private Dictionary<string, OutcomeStatistics> Statistics(float[] query, IReadOnlyList<string> options, int k,
        int minSupport, IReadOnlyDictionary<string, object?>? filters, bool exactMatch, bool parallel)
    {
        var statistics = new Dictionary<string, OutcomeStatistics>(options.Count, StringComparer.Ordinal);
        foreach (string option in options)
        {
            Neighbor[] neighbors = [];
            if (_cases.TryGetValue(option, out OptionCases? rows))
            {
                int[]? eligible = null;
                if (filters is not null)
                {
                    var matches = new List<int>();
                    for (int row = 0; row < rows.Count; row++)
                        if (Matches(rows.Metadata[row], filters)) matches.Add(row);
                    eligible = matches.ToArray();
                }
                int exact = exactMatch ? LastHalfKeyMatch(rows, eligible, query) : -1;
                neighbors = exact >= 0 ? [new Neighbor(0, exact)] : Nearest(rows, eligible, query, k, parallel);
            }
            double? mean = null, spread = null, meanDistance = null;
            if (neighbors.Length > 0)
            {
                double sum = 0, distance = 0;
                foreach (Neighbor neighbor in neighbors)
                {
                    sum += rows!.Outcomes[neighbor.Row];
                    distance += neighbor.Distance;
                }
                mean = sum / neighbors.Length;
                double squared = 0;
                foreach (Neighbor neighbor in neighbors)
                {
                    double delta = rows!.Outcomes[neighbor.Row] - mean.Value;
                    squared += delta * delta;
                }
                spread = Math.Sqrt(squared / neighbors.Length);
                meanDistance = distance / neighbors.Length;
            }
            var ids = new string[neighbors.Length];
            for (int i = 0; i < ids.Length; i++) ids[i] = rows!.Ids[neighbors[i].Row];
            statistics.Add(option, new OutcomeStatistics(mean, neighbors.Length, spread, meanDistance, ids, neighbors.Length >= minSupport));
        }
        return statistics;
    }

    private static string? BestAnswer(Dictionary<string, OutcomeStatistics> statistics, IReadOnlyList<string> options, bool minimize)
    {
        double sign = minimize ? -1 : 1;
        string? answer = null;
        double best = double.NegativeInfinity;
        foreach (string option in options)
        {
            OutcomeStatistics stats = statistics[option];
            if (stats.Supported && (answer is null || sign * stats.Mean!.Value > best))
            {
                answer = option;
                best = sign * stats.Mean!.Value;
            }
        }
        return answer;
    }

    internal static bool Matches(IReadOnlyDictionary<string, object?> metadata, IReadOnlyDictionary<string, object?> filters)
    {
        foreach (KeyValuePair<string, object?> pair in filters)
            if (!ScalarEquals(metadata.GetValueOrDefault(pair.Key), pair.Value)) return false;
        return true;
    }

    private static bool ScalarEquals(object? left, object? right)
    {
        bool leftInteger = TryInteger(left, out System.Numerics.BigInteger a);
        bool rightInteger = TryInteger(right, out System.Numerics.BigInteger b);
        if (leftInteger && rightInteger) return a == b;
        if (leftInteger && TryFloating(right, out double y)) return Math.Truncate(y) == y && a == new System.Numerics.BigInteger(y);
        if (rightInteger && TryFloating(left, out double x)) return Math.Truncate(x) == x && b == new System.Numerics.BigInteger(x);
        if (TryFloating(left, out x) && TryFloating(right, out y)) return x == y;
        return Equals(left, right);
    }

    private static bool TryInteger(object? value, out System.Numerics.BigInteger result)
    {
        switch (value)
        {
            case byte n: result = n; return true;
            case sbyte n: result = n; return true;
            case short n: result = n; return true;
            case ushort n: result = n; return true;
            case int n: result = n; return true;
            case uint n: result = n; return true;
            case long n: result = n; return true;
            case ulong n: result = n; return true;
            default: result = default; return false;
        }
    }

    private static bool TryFloating(object? value, out double result)
    {
        switch (value)
        {
            case float n: result = n; return true;
            case double n: result = n; return true;
            default: result = default; return false;
        }
    }

    private static int LastHalfKeyMatch(OptionCases rows, int[]? eligible, float[] query)
    {
        int count = eligible?.Length ?? rows.Count;
        for (int i = count - 1; i >= 0; i--)
        {
            int row = eligible?[i] ?? i;
            if (SameHalfKey(rows.Vector(row), query)) return row;
        }
        return -1;
    }

    /// <summary>Return the <paramref name="k"/> nearest rows ordered by distance, then insertion order.</summary>
    private static Neighbor[] Nearest(OptionCases rows, int[]? eligible, float[] query, int k, bool parallel)
    {
        int count = eligible?.Length ?? rows.Count;
        if (count == 0) return [];
        int chunks = parallel && count >= 2 * ParallelRows ? Math.Min(Environment.ProcessorCount, count / ParallelRows) : 1;
        var heaps = new TopK[chunks];
        int size = (count + chunks - 1) / chunks;
        void Search(int chunk)
        {
            var heap = new TopK(k);
            int end = Math.Min(count, (chunk + 1) * size);
            for (int i = chunk * size; i < end; i++)
            {
                int row = eligible?[i] ?? i;
                heap.Offer(new Neighbor(VectorMath.SquaredDistance(rows.Vector(row), query), row));
            }
            heaps[chunk] = heap;
        }
        if (chunks == 1) Search(0);
        else Parallel.For(0, chunks, Search);
        var merged = new TopK(k);
        foreach (TopK heap in heaps) heap.MergeInto(merged);
        return merged.ToSortedArray();
    }

    private static bool SameHalfKey(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        for (int i = 0; i < left.Length; i++)
            if (BitConverter.HalfToUInt16Bits((Half)left[i]) != BitConverter.HalfToUInt16Bits((Half)right[i])) return false;
        return true;
    }

    private static void QuantizeExactQuery(Span<float> query, string parameterName)
    {
        for (int i = 0; i < query.Length; i++)
        {
            query[i] = (float)(Half)query[i];
            if (!float.IsFinite(query[i]))
                throw new ArgumentException("Exact-match queries must be representable as float16.", parameterName);
        }
    }

    internal static void ValidateFilters(IReadOnlyDictionary<string, object?> values)
    {
        if (values.Count > 32 || values.Any(pair => string.IsNullOrEmpty(pair.Key) || !IsScalar(pair.Value)))
            throw new ArgumentException("Metadata and filters must contain at most 32 finite scalar values.");
    }

    private static bool IsScalar(object? value) => value switch
    {
        null or string or bool or byte or sbyte or short or ushort or int or uint or long or ulong => true,
        float x => float.IsFinite(x),
        double x => double.IsFinite(x),
        _ => false
    };

    private readonly record struct Neighbor(double Distance, int Row) : IComparable<Neighbor>
    {
        public int CompareTo(Neighbor other)
        {
            int order = Distance.CompareTo(other.Distance);
            return order != 0 ? order : Row.CompareTo(other.Row);
        }
    }

    /// <summary>A bounded max-heap keeping the smallest neighbors.</summary>
    private sealed class TopK(int capacity)
    {
        private readonly Neighbor[] _items = new Neighbor[capacity];
        private int _count;

        public void Offer(Neighbor item)
        {
            if (_count < _items.Length)
            {
                int index = _count++;
                while (index > 0)
                {
                    int parent = (index - 1) / 2;
                    if (_items[parent].CompareTo(item) >= 0) break;
                    _items[index] = _items[parent];
                    index = parent;
                }
                _items[index] = item;
                return;
            }
            if (item.CompareTo(_items[0]) >= 0) return;
            int position = 0;
            while (true)
            {
                int child = 2 * position + 1;
                if (child >= _count) break;
                if (child + 1 < _count && _items[child + 1].CompareTo(_items[child]) > 0) child++;
                if (_items[child].CompareTo(item) <= 0) break;
                _items[position] = _items[child];
                position = child;
            }
            _items[position] = item;
        }

        public void MergeInto(TopK target)
        {
            for (int i = 0; i < _count; i++) target.Offer(_items[i]);
        }

        public Neighbor[] ToSortedArray()
        {
            Neighbor[] result = _items.AsSpan(0, _count).ToArray();
            Array.Sort(result);
            return result;
        }
    }

    /// <summary>Contiguous row-major storage for one option's cases.</summary>
    private sealed class OptionCases(int dimensions)
    {
        private float[] _vectors = new float[16 * dimensions];

        public int Count { get; private set; }
        public List<string> Ids { get; } = [];
        public List<double> Outcomes { get; } = [];
        public List<Dictionary<string, object?>> Metadata { get; } = [];

        public ReadOnlySpan<float> Vector(int row) => _vectors.AsSpan(row * dimensions, dimensions);

        public void Add(string id, float[] vector, double outcome, Dictionary<string, object?> metadata)
        {
            if ((Count + 1) * dimensions > _vectors.Length) Array.Resize(ref _vectors, checked(_vectors.Length * 2));
            vector.CopyTo(_vectors, Count * dimensions);
            Ids.Add(id);
            Outcomes.Add(outcome);
            Metadata.Add(metadata);
            Count++;
        }
    }
}

/// <summary>Outcome evidence for an option.</summary>
public sealed record OutcomeStatistics(double? Mean, int Count, double? Spread, double? MeanDistance,
    IReadOnlyList<string> EvidenceIds, bool Supported);

/// <summary>A nearest-outcome decision and epsilon-greedy action.</summary>
public sealed record OutcomeResult(string Answer, string Action, IReadOnlyDictionary<string, OutcomeStatistics> Options,
    double ActionProbability, bool Exploratory, bool Minimize);

/// <summary>The objective used to compile a head from stored outcomes.</summary>
public enum OutcomeTrainingObjective
{
    /// <summary>Imitate the store's greedy nearest-outcome policy.</summary>
    BehaviorCloning,
    /// <summary>Imitate stored actions weighted by their advantage over nearby outcomes.</summary>
    AdvantageWeightedRegression
}

/// <summary>A compiled outcome head and its held-out training report.</summary>
public sealed record OutcomeHeadTrainingResult(BilinearOutcomeHead Head, OutcomeHeadTrainingReport Report);

/// <summary>Training, early-stop and held-out measurements for a compiled outcome head.</summary>
public sealed record OutcomeHeadTrainingReport(OutcomeTrainingObjective Objective, bool Minimize, int TotalRecords,
    int TrainRecords, int ValidationRecords, int ReportRecords, int Epochs, int BestEpoch,
    IReadOnlyList<double> ValidationLosses, double TrainLoss, double ValidationLoss, double ReportLoss,
    double ReportAgreementWithLabels, double ReportAgreementWithStoredOption, double StoreGreedyAgreementWithStoredOption,
    double? Tau)
{
    /// <summary>The experimental Muon matrix learning rate, or null for AdamW.</summary>
    public double? MuonLearningRate { get; init; }
}
