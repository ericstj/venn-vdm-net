namespace VennNet;

/// <summary>Scores several prepared questions over shared state rows, preserving ragged option sets and question order.</summary>
/// <remarks>
/// This API tiles input rows to bound temporary allocations. Returned logits and probabilities are caller-owned output
/// and are not included in the workspace target. The questions and their model must remain unchanged during a call.
/// </remarks>
public sealed class PreparedQuestionBatch
{
    private readonly PreparedQuestion[] _questions;
    private readonly int[] _lengths;
    private readonly int _rowCapacity;

    /// <summary>Create a batch over one or more questions prepared from the same model.</summary>
    public PreparedQuestionBatch(IReadOnlyList<PreparedQuestion> questions, int maxWorkspaceBytes = 8 * 1024 * 1024)
    {
        ArgumentNullException.ThrowIfNull(questions);
        if (questions.Count == 0) throw new ArgumentException("Provide one or more prepared questions.", nameof(questions));
        if (maxWorkspaceBytes <= 0) throw new ArgumentOutOfRangeException(nameof(maxWorkspaceBytes));
        _questions = new PreparedQuestion[questions.Count];
        for (int i = 0; i < _questions.Length; i++)
            _questions[i] = questions[i] ?? throw new ArgumentException("Questions cannot be null.", nameof(questions));
        VennModel model = _questions[0].Model;
        if (_questions.Any(question => !ReferenceEquals(question.Model, model)))
            throw new ArgumentException("Questions must share the same model instance.", nameof(questions));
        _lengths = _questions.Select(question => question.Labels.Count).ToArray();
        int largest = _lengths.Max();
        long bytesPerRow = sizeof(float) * (VennModel.Dimensions + VennModel.Hidden + 2L * (largest + 1));
        _rowCapacity = (int)Math.Max(1, Math.Min(int.MaxValue, maxWorkspaceBytes / bytesPerRow));
        MaxWorkspaceBytes = maxWorkspaceBytes;
    }

    /// <summary>Option counts in the original question order.</summary>
    public IReadOnlyList<int> Lengths => _lengths;

    /// <summary>The target workspace bound used to choose the input row tile size.</summary>
    public int MaxWorkspaceBytes { get; }

    /// <summary>Compute one row-major logit matrix per question; each row ends with its abstention logit.</summary>
    public float[][][] Logits(IReadOnlyList<float[]> states)
    {
        ArgumentNullException.ThrowIfNull(states);
        var result = _questions.Select(_ => new float[states.Count][]).ToArray();
        VennModel model = _questions[0].Model;
        for (int offset = 0; offset < states.Count; offset += _rowCapacity)
        {
            int rows = Math.Min(_rowCapacity, states.Count - offset);
            var normalized = new float[checked(rows * VennModel.Dimensions)];
            for (int row = 0; row < rows; row++)
                VectorMath.ValidateAndNormalize(states[offset + row] ?? throw new ArgumentException("States cannot be null.", nameof(states)),
                    normalized.AsSpan(row * VennModel.Dimensions, VennModel.Dimensions), VennModel.Dimensions, nameof(states));
            var hidden = new float[checked(rows * VennModel.Hidden)];
            model.ProjectStates(normalized, rows, hidden, parallel: rows > 1);
            for (int question = 0; question < _questions.Length; question++)
            {
                int width = _lengths[question] + 1;
                var flat = new float[checked(rows * width)];
                _questions[question].LogitsFromProjection(normalized, hidden, rows, flat);
                for (int row = 0; row < rows; row++)
                    result[question][offset + row] = flat.AsSpan(row * width, width).ToArray();
            }
        }
        return result;
    }

    /// <summary>Stream bounded chunks of per-question probabilities in the original question order.</summary>
    /// <param name="states">States to score; each question normalizes them as its regular scorer does.</param>
    /// <param name="batchSize">Maximum rows per chunk, additionally limited by the workspace target.</param>
    /// <param name="temperature">Optional positive temperature applied to every question; otherwise each question's calibration is used.</param>
    public IEnumerable<PreparedQuestionBatchChunk> Stream(IReadOnlyList<float[]> states, int batchSize = 65_536,
        double? temperature = null)
    {
        ArgumentNullException.ThrowIfNull(states);
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        if (temperature is not null && (!double.IsFinite(temperature.Value) || temperature <= 0))
            throw new ArgumentOutOfRangeException(nameof(temperature));
        return Enumerate();

        IEnumerable<PreparedQuestionBatchChunk> Enumerate()
        {
            int capacity = Math.Min(batchSize, _rowCapacity);
            for (int offset = 0; offset < states.Count; offset += capacity)
            {
                int rows = Math.Min(capacity, states.Count - offset);
                var input = new float[rows][];
                for (int row = 0; row < rows; row++) input[row] = states[offset + row];
                float[][][] logits = Logits(input);
                var probabilities = new double[_questions.Length][][];
                for (int question = 0; question < _questions.Length; question++)
                {
                    double temp = temperature ?? _questions[question].CalibrationTemperature;
                    probabilities[question] = new double[rows][];
                    for (int row = 0; row < rows; row++) probabilities[question][row] = Softmax(logits[question][row], temp);
                }
                yield return new PreparedQuestionBatchChunk(offset, probabilities);
            }
        }
    }

    private static double[] Softmax(float[] logits, double temperature)
    {
        double maximum = double.NegativeInfinity;
        foreach (float logit in logits) maximum = Math.Max(maximum, logit / temperature);
        var result = new double[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++) sum += result[i] = Math.Exp(logits[i] / temperature - maximum);
        for (int i = 0; i < result.Length; i++) result[i] /= sum;
        return result;
    }
}

/// <summary>A streamed chunk of per-question probability matrices, indexed by question then row then option.</summary>
public sealed record PreparedQuestionBatchChunk(int Offset, IReadOnlyList<double[][]> Probabilities);
