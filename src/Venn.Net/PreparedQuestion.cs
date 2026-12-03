using System.Buffers;

namespace VennNet;

/// <summary>A reusable, precomputed question over the universal Venn head.</summary>
public sealed class PreparedQuestion
{
    private readonly VennModel _model;
    private readonly string[] _labels;
    private readonly float[][] _options;
    private readonly float[] _questionBias;
    private readonly double _calibrationTemperature;

    internal PreparedQuestion(VennModel model, ReadOnlySpan<float> instructions, IReadOnlyList<VennOption> options, double calibrationTemperature)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!double.IsFinite(calibrationTemperature) || calibrationTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(calibrationTemperature));
        if (options.Count is < 1 or > 256)
            throw new ArgumentException("Provide 1 to 256 options.", nameof(options));
        float[] question = VectorMath.ValidateAndCopy(instructions, VennModel.Dimensions, nameof(instructions));
        _model = model;
        _calibrationTemperature = calibrationTemperature;
        _labels = new string[options.Count];
        _options = new float[options.Count][];
        var centroid = new double[VennModel.Dimensions];
        var labels = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < options.Count; i++)
        {
            VennOption option = options[i] ?? throw new ArgumentException("Options cannot be null.", nameof(options));
            if (string.IsNullOrEmpty(option.Label) || option.Label == "none" || !labels.Add(option.Label))
                throw new ArgumentException("Labels must be distinct, nonempty, and cannot be 'none'.", nameof(options));
            _labels[i] = option.Label;
            _options[i] = VectorMath.ValidateAndCopy(option.Vector, VennModel.Dimensions, nameof(options));
            for (int j = 0; j < centroid.Length; j++) centroid[j] += _options[i][j];
        }
        for (int j = 0; j < centroid.Length; j++) centroid[j] /= options.Count;
        for (int j = 0; j < centroid.Length; j++) question[j] = (float)(question[j] - centroid[j]);
        VectorMath.Normalize(question);
        foreach (float[] option in _options)
        {
            for (int j = 0; j < option.Length; j++) option[j] = (float)(option[j] - centroid[j]);
            VectorMath.Normalize(option);
        }
        _questionBias = model.QuestionBias(question);
    }

    /// <summary>The option labels in logit order. The abstention logit follows them.</summary>
    public IReadOnlyList<string> Labels => _labels;

    /// <summary>The default softmax temperature used by answers and batch streaming.</summary>
    public double CalibrationTemperature => _calibrationTemperature;

    internal VennModel Model => _model;

    private int Width => _labels.Length + 1;

    /// <summary>Compute option logits followed by the abstention logit for one state.</summary>
    public float[] Logits(ReadOnlySpan<float> state)
    {
        var result = new float[Width];
        Span<float> normalized = stackalloc float[VennModel.Dimensions];
        VectorMath.ValidateAndNormalize(state, normalized, VennModel.Dimensions, nameof(state));
        Span<float> hidden = stackalloc float[VennModel.Hidden];
        Project(normalized, 1, hidden, result, parallel: false);
        return result;
    }

    /// <summary>
    /// Compute logits for row-major states (<c>[count x 768]</c>) into <paramref name="logits"/>
    /// (<c>[count x (options + 1)]</c>), each row laid out as <see cref="Logits(ReadOnlySpan{float})"/>.
    /// </summary>
    public unsafe void Logits(ReadOnlySpan<float> states, Span<float> logits)
    {
        if (states.Length % VennModel.Dimensions != 0)
            throw new ArgumentException($"States must be whole rows of {VennModel.Dimensions} values.", nameof(states));
        int count = states.Length / VennModel.Dimensions;
        if (logits.Length != count * Width)
            throw new ArgumentException("Logits must hold one row of options plus abstention per state.", nameof(logits));
        fixed (float* source = states)
        fixed (float* destination = logits)
            Run(new FlatStates(source), count, destination);
    }

    /// <summary>Compute option logits followed by the abstention logit for each state.</summary>
    public float[][] Logits(IReadOnlyList<float[]> states)
    {
        float[] flat = BatchLogits(states);
        var result = new float[states.Count][];
        for (int i = 0; i < result.Length; i++) result[i] = flat.AsSpan(i * Width, Width).ToArray();
        return result;
    }

    /// <summary>Answer a Choice question. A threshold can force abstention.</summary>
    public DecisionResult Choice(ReadOnlySpan<float> state, double? threshold = null, double? temperature = null)
        => Answer(Logits(state), threshold, temperature ?? _calibrationTemperature, false);

    /// <summary>Answer a Choice question for each state. A threshold can force abstention.</summary>
    public DecisionResult[] Choice(IReadOnlyList<float[]> states, double? threshold = null, double? temperature = null)
        => Answer(states, threshold, temperature ?? _calibrationTemperature, false);

    /// <summary>Answer a Noul question, deciding whether the state is in scope.</summary>
    public DecisionResult Noul(ReadOnlySpan<float> state, double? threshold = null, double? temperature = null)
        => Answer(Logits(state), threshold, temperature ?? _calibrationTemperature, true);

    /// <summary>Answer a Noul question for each state, deciding whether it is in scope.</summary>
    public DecisionResult[] Noul(IReadOnlyList<float[]> states, double? threshold = null, double? temperature = null)
        => Answer(states, threshold, temperature ?? _calibrationTemperature, true);

    /// <summary>Answer a Score question with an expected score conditional on not abstaining.</summary>
    public ScoreResult Score(ReadOnlySpan<float> state, IReadOnlyList<double>? scores = null, double? threshold = null, double? temperature = null)
    {
        ValidateScores(scores);
        return ToScore(Choice(state, threshold, temperature), scores);
    }

    /// <summary>Answer a Score question for each state with an expected score conditional on not abstaining.</summary>
    public ScoreResult[] Score(IReadOnlyList<float[]> states, IReadOnlyList<double>? scores = null, double? threshold = null, double? temperature = null)
    {
        ValidateScores(scores);
        DecisionResult[] decisions = Choice(states, threshold, temperature);
        var results = new ScoreResult[decisions.Length];
        for (int i = 0; i < results.Length; i++) results[i] = ToScore(decisions[i], scores);
        return results;
    }

    private void ValidateScores(IReadOnlyList<double>? scores)
    {
        if (scores is null) return;
        bool valid = scores.Count == _labels.Length;
        for (int i = 0; valid && i < scores.Count; i++) valid = double.IsFinite(scores[i]);
        if (!valid) throw new ArgumentException("Scores must be finite and match the options.", nameof(scores));
    }

    private ScoreResult ToScore(DecisionResult decision, IReadOnlyList<double>? scores)
    {
        double sum = 0, mass = 0;
        for (int i = 0; i < _labels.Length; i++)
        {
            double probability = decision.Probabilities[_labels[i]];
            sum += probability * (scores is null ? i : scores[i]);
            mass += probability;
        }
        return new ScoreResult(decision, mass == 0 ? null : sum / mass);
    }

    private DecisionResult[] Answer(IReadOnlyList<float[]> states, double? threshold, double temperature, bool noul)
    {
        Validate(threshold, temperature);
        float[] logits = BatchLogits(states);
        var results = new DecisionResult[states.Count];
        if (results.Length < 2 * BlockRows)
        {
            for (int i = 0; i < results.Length; i++)
                results[i] = Answer(logits.AsSpan(i * Width, Width), threshold, temperature, noul);
        }
        else
        {
            Parallel.For(0, (results.Length + BlockRows - 1) / BlockRows, block =>
            {
                int end = Math.Min(results.Length, (block + 1) * BlockRows);
                for (int i = block * BlockRows; i < end; i++)
                    results[i] = Answer(logits.AsSpan(i * Width, Width), threshold, temperature, noul);
            });
        }
        return results;
    }

    private static void Validate(double? threshold, double temperature)
    {
        if (!double.IsFinite(temperature) || temperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(temperature));
        if (threshold is not null && (!double.IsFinite(threshold.Value) || threshold < 0 || threshold > 1))
            throw new ArgumentOutOfRangeException(nameof(threshold));
    }

    private DecisionResult Answer(ReadOnlySpan<float> logits, double? threshold, double temperature, bool noul)
    {
        Validate(threshold, temperature);
        Span<double> p = stackalloc double[logits.Length];
        Softmax(logits, temperature, p);
        if (noul)
        {
            double max = double.NegativeInfinity;
            for (int i = 0; i < _labels.Length; i++) max = Math.Max(max, logits[i]);
            double sum = 0;
            for (int i = 0; i < _labels.Length; i++) sum += Math.Exp(logits[i] - max);
            double margin = (logits[^1] - (max + Math.Log(sum))) / temperature;
            double none = margin >= 0 ? 1 / (1 + Math.Exp(-margin)) : Math.Exp(margin) / (1 + Math.Exp(margin));
            Softmax(logits[.._labels.Length], _model.Temperature, p[.._labels.Length]);
            for (int i = 0; i < _labels.Length; i++) p[i] *= 1 - none;
            p[^1] = none;
        }
        int best = 0;
        for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
        var probabilities = new Dictionary<string, double>(_labels.Length + 1, StringComparer.Ordinal);
        for (int i = 0; i < _labels.Length; i++) probabilities.Add(_labels[i], p[i]);
        probabilities.Add("none", p[^1]);
        string answer = noul ? (p[^1] >= (threshold ?? 0.5) ? "none" : "in_scope") :
            (threshold is not null && p[best] < threshold ? "none" : best == _labels.Length ? "none" : _labels[best]);
        return new DecisionResult(answer, probabilities, p[best], false);
    }

    private static void Softmax(ReadOnlySpan<float> logits, double temperature, Span<double> values)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++) max = Math.Max(max, logits[i]);
        double sum = 0;
        for (int i = 0; i < logits.Length; i++) sum += values[i] = Math.Exp((logits[i] - max) / temperature);
        for (int i = 0; i < logits.Length; i++) values[i] /= sum;
    }

    private unsafe float[] BatchLogits(IReadOnlyList<float[]> states)
    {
        ArgumentNullException.ThrowIfNull(states);
        var logits = new float[states.Count * Width];
        fixed (float* destination = logits)
            Run(new ListStates(states), states.Count, destination);
        return logits;
    }

    private const int BlockRows = 64;

    private const int MinBlockRows = 16;

    private unsafe void Run<TStates>(TStates states, int count, float* logits) where TStates : struct, IStateRows
    {
        if (count <= BlockRows)
        {
            if (count > 0) RunBlock(states, 0, count, logits, parallel: count > 1);
            return;
        }
        int blockRows = Math.Clamp((count + 4 * Environment.ProcessorCount - 1) / (4 * Environment.ProcessorCount) * 4, MinBlockRows, BlockRows);
        int blocks = (count + blockRows - 1) / blockRows;
        nint address = (nint)logits;
        try
        {
            Parallel.For(0, blocks, VectorMath.Parallelism, block =>
            {
                int start = block * blockRows;
                RunBlock(states, start, Math.Min(blockRows, count - start), (float*)address, parallel: false);
            });
        }
        catch (AggregateException error) when (error.InnerExceptions.Count > 0)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error.InnerExceptions[0]);
        }
    }

    private unsafe void RunBlock<TStates>(TStates states, int start, int rows, float* logits, bool parallel) where TStates : struct, IStateRows
    {
        const int D = VennModel.Dimensions;
        float[] normalized = ArrayPool<float>.Shared.Rent(rows * D);
        float[] hidden = ArrayPool<float>.Shared.Rent(rows * VennModel.Hidden);
        try
        {
            for (int row = 0; row < rows; row++)
                VectorMath.ValidateAndNormalize(states.Row(start + row), normalized.AsSpan(row * D, D), D, "states");
            Project(normalized.AsSpan(0, rows * D), rows, hidden, new Span<float>(logits + start * Width, rows * Width), parallel);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(normalized);
            ArrayPool<float>.Shared.Return(hidden);
        }
    }

    private void Project(ReadOnlySpan<float> normalized, int rows, Span<float> hidden, Span<float> logits, bool parallel)
    {
        const int D = VennModel.Dimensions;
        int width = Width;
        _model.NoneLogits(normalized, rows, _questionBias, hidden, logits[_labels.Length..], width, parallel);
        float temperature = _model.HeadTemperature;
        for (int row = 0; row < rows; row++)
        {
            ReadOnlySpan<float> state = normalized.Slice(row * D, D);
            for (int i = 0; i < _options.Length; i++)
                logits[row * width + i] = VectorMath.Dot(state, _options[i]) / temperature;
        }
    }

    internal void LogitsFromProjection(ReadOnlySpan<float> normalizedStates, ReadOnlySpan<float> stateProjection,
        int rows, Span<float> logits)
    {
        int dimensions = VennModel.Dimensions;
        if (rows < 0 || (long)normalizedStates.Length < (long)rows * dimensions ||
            (long)stateProjection.Length < (long)rows * VennModel.Hidden || (long)logits.Length < (long)rows * Width)
            throw new ArgumentException("Buffers are too small for the requested rows.");
        _model.NoneLogitsFromProjection(stateProjection, rows, _questionBias, logits[_labels.Length..], Width);
        float temperature = _model.HeadTemperature;
        for (int row = 0; row < rows; row++)
        {
            ReadOnlySpan<float> state = normalizedStates.Slice(row * dimensions, dimensions);
            for (int i = 0; i < _options.Length; i++)
                logits[row * Width + i] = VectorMath.Dot(state, _options[i]) / temperature;
        }
    }

    private interface IStateRows
    {
        ReadOnlySpan<float> Row(int index);
    }

    private readonly unsafe struct FlatStates(float* states) : IStateRows
    {
        public ReadOnlySpan<float> Row(int index) => new(states + (nint)index * VennModel.Dimensions, VennModel.Dimensions);
    }

    private readonly struct ListStates(IReadOnlyList<float[]> states) : IStateRows
    {
        public ReadOnlySpan<float> Row(int index)
            => states[index] ?? throw new ArgumentException("States cannot be null.", nameof(states));
    }
}
/// <summary>An uncalibrated decision and its option probabilities.</summary>
public sealed record DecisionResult(string Answer, IReadOnlyDictionary<string, double> Probabilities, double Confidence, bool Calibrated);

/// <summary>A decision with the expected score conditional on not abstaining.</summary>
public sealed record ScoreResult(DecisionResult Decision, double? ExpectedScore);
