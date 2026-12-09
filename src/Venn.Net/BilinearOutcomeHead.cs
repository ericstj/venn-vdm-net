using System.Numerics.Tensors;

namespace VennNet;

/// <summary>Trainable rank-k bilinear scorer over states and option representations.</summary>
public sealed class BilinearOutcomeHead
{
    private const int ChunkRows = 256;
    private readonly string[] _labels;
    private readonly Model _model;
    private readonly double[] _parameters;
    private readonly double[] _optionProjections;

    private BilinearOutcomeHead(string[] labels, Model model, double[] parameters, double[] losses)
    {
        _labels = labels;
        _model = model;
        _parameters = parameters;
        _optionProjections = new double[model.Options * model.Rank];
        model.Project(parameters, _optionProjections);
        TrainingLosses = Array.AsReadOnly(losses);
    }

    /// <summary>Registered options in score order.</summary>
    public IReadOnlyList<string> Labels => Array.AsReadOnly((string[])_labels.Clone());

    internal int StateDimensions => _model.StateDimensions;
    internal int OptionDimensions => _model.OptionDimensions;
    internal int Rank => _model.Rank;
    internal int ParameterCount => _model.Count;

    /// <summary>Mean training cross-entropy, including the initial untrained model.</summary>
    public IReadOnlyList<double> TrainingLosses { get; }

    /// <summary>Fit a low-rank bilinear choice head by weighted multiclass cross-entropy.</summary>
    /// <param name="states">Finite state vectors.</param>
    /// <param name="actions">Registered option index for each state.</param>
    /// <param name="labels">Distinct option names in action-index order.</param>
    /// <param name="optionVectors">One finite representation per option; defaults to one-hot vectors.</param>
    /// <param name="weights">Optional positive per-example loss weights.</param>
    /// <param name="rank">Bilinear rank.</param>
    /// <param name="epochs">Full training passes.</param>
    /// <param name="batchSize">Examples per optimizer update.</param>
    /// <param name="learningRate">AdamW learning rate.</param>
    /// <param name="weightDecay">AdamW decoupled weight decay.</param>
    /// <param name="seed">Initialization and shuffle seed.</param>
    public static BilinearOutcomeHead Fit(IReadOnlyList<float[]> states, IReadOnlyList<int> actions,
        IReadOnlyList<string> labels, IReadOnlyList<float[]>? optionVectors = null,
        IReadOnlyList<double>? weights = null, int rank = 16, int epochs = 20, int batchSize = 4096,
        double learningRate = 0.001, double weightDecay = 0.01, int seed = 0)
        => FitCore(states, actions, labels, optionVectors, weights, rank, epochs, batchSize,
            learningRate, weightDecay, seed, split: null, patience: 0, OutcomeTrainingOptimizer.AdamW, null).Head;

    /// <summary>Fit a bilinear head with an explicit choice of optimizer.</summary>
    public static BilinearOutcomeHead Fit(IReadOnlyList<float[]> states, IReadOnlyList<int> actions,
        IReadOnlyList<string> labels, OutcomeTrainingOptimizer optimizer, double? muonLearningRate = null,
        IReadOnlyList<float[]>? optionVectors = null, IReadOnlyList<double>? weights = null, int rank = 16,
        int epochs = 20, int batchSize = 4096, double learningRate = 0.001, double weightDecay = 0.01, int seed = 0)
        => FitCore(states, actions, labels, optionVectors, weights, rank, epochs, batchSize, learningRate,
            weightDecay, seed, split: null, patience: 0, optimizer, muonLearningRate).Head;

    internal static TrainingFit FitWithValidation(IReadOnlyList<float[]> states, IReadOnlyList<int> actions,
        IReadOnlyList<string> labels, IReadOnlyList<float[]>? optionVectors, IReadOnlyList<double>? weights,
        int rank, int epochs, int batchSize, double learningRate, double weightDecay, int seed, int[] split, int patience,
        OutcomeTrainingOptimizer optimizer, double? muonLearningRate)
        => FitCore(states, actions, labels, optionVectors, weights, rank, epochs, batchSize,
            learningRate, weightDecay, seed, split, patience, optimizer, muonLearningRate);

    private static TrainingFit FitCore(IReadOnlyList<float[]> states, IReadOnlyList<int> actions,
        IReadOnlyList<string> labels, IReadOnlyList<float[]>? optionVectors, IReadOnlyList<double>? weights,
        int rank, int epochs, int batchSize, double learningRate, double weightDecay, int seed, int[]? split, int patience,
        OutcomeTrainingOptimizer optimizer, double? muonLearningRate)
    {
        ArgumentNullException.ThrowIfNull(states);
        ArgumentNullException.ThrowIfNull(actions);
        ArgumentNullException.ThrowIfNull(labels);
        if (states.Count < 10 || states.Count != actions.Count)
            throw new ArgumentException("Provide at least 10 matching state/action examples.");
        if (labels.Count is < 1 or > 256 || labels.Any(string.IsNullOrEmpty) ||
            labels.Distinct(StringComparer.Ordinal).Count() != labels.Count)
            throw new ArgumentException("Provide 1..256 distinct nonempty option labels.", nameof(labels));
        if (rank is < 1 or > 256 || epochs is < 1 or > 100 || batchSize < 1)
            throw new ArgumentOutOfRangeException(nameof(rank));
        if (!double.IsFinite(learningRate) || learningRate <= 0 || !double.IsFinite(weightDecay) || weightDecay < 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        double? matrixRate = MuonMatrix.Validate(optimizer, learningRate, muonLearningRate);
        if (weights is not null && (weights.Count != states.Count ||
            weights.Any(w => !double.IsFinite(w) || (split is null ? w <= 0 : w < 0))))
            throw new ArgumentException("Provide one valid finite weight per example.", nameof(weights));
        if (split is not null && (split.Length != states.Count || split.Any(value => value is < 0 or > 2) ||
            !Enumerable.Range(0, 3).All(value => split.Contains(value)) || patience < 1))
            throw new ArgumentException("Provide nonempty train, validation and report splits and positive patience.", nameof(split));
        int stateDimensions = states[0]?.Length ?? 0;
        if (stateDimensions == 0) throw new ArgumentException("State vectors cannot be empty.", nameof(states));
        if (optionVectors is not null && optionVectors.Count != labels.Count)
            throw new ArgumentException("Provide one vector per option.", nameof(optionVectors));
        int optionDimensions = optionVectors is null ? labels.Count : optionVectors[0]?.Length ?? 0;
        if (optionDimensions == 0) throw new ArgumentException("Option vectors cannot be empty.", nameof(optionVectors));
        float[][] stateData = states.Select(state => ValidateState(state, stateDimensions, nameof(states))).ToArray();
        float[][] optionData = optionVectors is null
            ? Enumerable.Range(0, labels.Count).Select(index => OneHot(index, labels.Count)).ToArray()
            : optionVectors.Select(vector =>
            {
                if (vector is null || vector.Length != optionDimensions || vector.Any(value => !float.IsFinite(value)))
                    throw new ArgumentException("Option vectors must be finite and have equal dimensions.", nameof(optionVectors));
                return (float[])vector.Clone();
            }).ToArray();
        int[] targetData = actions.ToArray();
        for (int i = 0; i < targetData.Length; i++)
        {
            if ((uint)targetData[i] >= (uint)labels.Count) throw new ArgumentOutOfRangeException(nameof(actions));
        }
        double[] lossWeights = weights?.ToArray() ?? Enumerable.Repeat(1.0, states.Count).ToArray();
        int[] trainRows = Enumerable.Range(0, states.Count).Where(row => split is null || split[row] == 0).ToArray();
        int[]? validationRows = split is null ? null : Enumerable.Range(0, states.Count).Where(row => split[row] == 1).ToArray();
        int[]? reportRows = split is null ? null : Enumerable.Range(0, states.Count).Where(row => split[row] == 2).ToArray();

        var model = new Model(stateDimensions, ToDoubles(optionData, optionDimensions), labels.Count, optionDimensions, rank);
        double[] stateValues = ToDoubles(stateData, stateDimensions);
        var parameters = new double[model.Count];
        var random = new Random(seed);
        Initialize(parameters.AsSpan(0, model.Right), 1 / Math.Sqrt(stateDimensions), random);
        Initialize(parameters.AsSpan(model.Right, model.Bias - model.Right), 1 / Math.Sqrt(optionDimensions), random);

        var optionProjections = new double[labels.Count * rank];
        var losses = new double[epochs + 1];
        losses[0] = model.Loss(parameters, stateValues, targetData, lossWeights, optionProjections, trainRows);
        var gradient = new double[parameters.Length];
        int adamStart = matrixRate is null ? 0 : model.Bias;
        var firstMoment = new double[parameters.Length - adamStart];
        var secondMoment = new double[firstMoment.Length];
        var leftMuon = matrixRate is null ? null : new MuonMatrix(rank, stateDimensions);
        var rightMuon = matrixRate is null ? null : new MuonMatrix(rank, optionDimensions);
        int chunks = (Math.Min(batchSize, trainRows.Length) + ChunkRows - 1) / ChunkRows;
        double[][] partials = Enumerable.Range(0, chunks).Select(_ => new double[model.PartialLength]).ToArray();
        int[] order = (int[])trainRows.Clone();
        int step = 0, epochCount = 0, bestEpoch = 0, stale = 0;
        double bestLoss = double.PositiveInfinity;
        double[]? bestParameters = null;
        var validationLosses = new List<double>();
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            Shuffle(order, random);
            for (int offset = 0; offset < order.Length; offset += batchSize)
            {
                int count = Math.Min(batchSize, order.Length - offset);
                double weightTotal = 0;
                for (int j = offset; j < offset + count; j++) weightTotal += lossWeights[order[j]];
                model.Project(parameters, optionProjections);
                int used = (count + ChunkRows - 1) / ChunkRows;
                Parallel.For(0, used, chunk =>
                {
                    int start = offset + chunk * ChunkRows;
                    model.Accumulate(parameters, optionProjections, stateValues, targetData, lossWeights,
                        order.AsSpan(start, Math.Min(ChunkRows, offset + count - start)), partials[chunk]);
                });
                model.Combine(partials.AsSpan(0, used), gradient);
                double gradientScale = 1 / Math.Max(weightTotal, 1e-9);
                if (matrixRate is double rate)
                {
                    leftMuon!.Step(parameters.AsSpan(0, model.Right), gradient.AsSpan(0, model.Right), gradientScale, rate, weightDecay);
                    rightMuon!.Step(parameters.AsSpan(model.Right, model.Bias - model.Right),
                        gradient.AsSpan(model.Right, model.Bias - model.Right), gradientScale, rate, weightDecay);
                }
                VectorMath.AdamW(parameters.AsSpan(adamStart), gradient.AsSpan(adamStart), gradientScale, firstMoment,
                    secondMoment, ++step, learningRate, weightDecay);
            }
            epochCount = epoch + 1;
            losses[epochCount] = model.Loss(parameters, stateValues, targetData, lossWeights, optionProjections, trainRows);
            if (validationRows is null) continue;
            double validation = model.Loss(parameters, stateValues, targetData, lossWeights, optionProjections, validationRows);
            validationLosses.Add(validation);
            if (validation < bestLoss - 1e-6)
            {
                bestLoss = validation;
                bestParameters = (double[])parameters.Clone();
                bestEpoch = epochCount;
                stale = 0;
            }
            else if (++stale >= patience) break;
        }
        Array.Resize(ref losses, epochCount + 1);
        if (bestParameters is not null) parameters = bestParameters;
        var head = new BilinearOutcomeHead(labels.ToArray(), model, parameters, losses);
        double trainLoss = model.Loss(parameters, stateValues, targetData, lossWeights, optionProjections, trainRows);
        double? validationLoss = validationRows is null ? null : model.Loss(parameters, stateValues, targetData, lossWeights, optionProjections, validationRows);
        double? reportLoss = reportRows is null ? null : model.Loss(parameters, stateValues, targetData, lossWeights, optionProjections, reportRows);
        return new TrainingFit(head, validationLosses.AsReadOnly(), epochCount, bestEpoch, trainLoss, validationLoss, reportLoss);
    }

    /// <summary>Return one utility score per registered option, in label order.</summary>
    public double[] Scores(ReadOnlySpan<float> state)
    {
        float[] vector = ValidateState(state, _model.StateDimensions, nameof(state));
        double[] values = ToDoubles([vector], vector.Length);
        var scores = new double[_labels.Length];
        _model.Score(_parameters, _optionProjections, values, new double[_model.Rank], scores);
        return scores;
    }

    /// <summary>Select the option with the highest learned utility score.</summary>
    public string Decide(ReadOnlySpan<float> state)
    {
        double[] scores = Scores(state);
        int best = 0;
        for (int i = 1; i < scores.Length; i++) if (scores[i] > scores[best]) best = i;
        return _labels[best];
    }

    private static double[] ToDoubles(float[][] rows, int dimensions)
    {
        var result = new double[rows.Length * dimensions];
        for (int row = 0; row < rows.Length; row++)
            for (int i = 0; i < dimensions; i++) result[row * dimensions + i] = rows[row][i];
        return result;
    }

    private static float[] ValidateState(ReadOnlySpan<float> state, int dimensions, string name)
    {
        if (state.Length != dimensions) throw new ArgumentException($"Expected {dimensions} dimensions.", name);
        foreach (float value in state)
            if (!float.IsFinite(value)) throw new ArgumentException("Vectors must be finite.", name);
        return state.ToArray();
    }

    internal Artifact ExportArtifact()
    {
        static float[] ToFloats(ReadOnlySpan<double> values)
        {
            var result = new float[values.Length];
            for (int i = 0; i < values.Length; i++)
            {
                result[i] = (float)values[i];
                if (!float.IsFinite(result[i])) throw new InvalidOperationException("Head values must fit in float32.");
            }
            return result;
        }
        return new Artifact((string[])_labels.Clone(), _model.StateDimensions, _model.OptionDimensions, _model.Rank,
            ToFloats(_model.OptionValues), ToFloats(_parameters.AsSpan(0, _model.Right)),
            ToFloats(_parameters.AsSpan(_model.Right, _model.Bias - _model.Right)), ToFloats(_parameters.AsSpan(_model.Bias, 1))[0]);
    }

    internal static BilinearOutcomeHead ImportArtifact(Artifact artifact)
    {
        int optionCount = artifact.Labels.Length;
        if (optionCount is < 1 or > 256 || artifact.Labels.Any(label => string.IsNullOrEmpty(label) || label == "none") ||
            artifact.Labels.Distinct(StringComparer.Ordinal).Count() != optionCount ||
            artifact.StateDimensions is < 1 or > 16384 || artifact.OptionDimensions is < 1 or > 65536 || artifact.Rank is < 1 or > 256 ||
            artifact.Options.Length != (long)optionCount * artifact.OptionDimensions ||
            artifact.Left.Length != (long)artifact.Rank * artifact.StateDimensions ||
            artifact.Right.Length != (long)artifact.Rank * artifact.OptionDimensions ||
            artifact.Options.Any(value => !float.IsFinite(value)) || artifact.Left.Any(value => !float.IsFinite(value)) ||
            artifact.Right.Any(value => !float.IsFinite(value)) || !float.IsFinite(artifact.Bias))
            throw new InvalidDataException("Invalid bilinear outcome head.");
        var model = new Model(artifact.StateDimensions, artifact.Options.Select(value => (double)value).ToArray(),
            optionCount, artifact.OptionDimensions, artifact.Rank);
        var parameters = new double[model.Count];
        for (int i = 0; i < artifact.Left.Length; i++) parameters[i] = artifact.Left[i];
        for (int i = 0; i < artifact.Right.Length; i++) parameters[model.Right + i] = artifact.Right[i];
        parameters[model.Bias] = artifact.Bias;
        return new BilinearOutcomeHead((string[])artifact.Labels.Clone(), model, parameters, []);
    }

    internal sealed record Artifact(string[] Labels, int StateDimensions, int OptionDimensions, int Rank,
        float[] Options, float[] Left, float[] Right, float Bias);

    /// <summary>
    /// Parameter layout <c>[left: rank x state | right: rank x option | bias]</c> and its minibatch math.
    /// A gradient partial holds the left gradient, then per-option error-weighted left projections, then the bias.
    /// </summary>
    private sealed class Model(int stateDimensions, double[] options, int optionCount, int optionDimensions, int rank)
    {
        public int StateDimensions => stateDimensions;
        public int Options => optionCount;
        public int OptionDimensions => optionDimensions;
        public ReadOnlySpan<double> OptionValues => options;
        public int Rank => rank;
        public int Right => rank * stateDimensions;
        public int Bias => Right + rank * optionDimensions;
        public int Count => Bias + 1;
        public int PartialLength => Right + optionCount * rank + 1;

        public void Project(double[] p, Span<double> optionProjections)
        {
            for (int option = 0; option < optionCount; option++)
            {
                ReadOnlySpan<double> vector = options.AsSpan(option * optionDimensions, optionDimensions);
                for (int component = 0; component < rank; component++)
                    optionProjections[option * rank + component] =
                        TensorPrimitives.Dot(p.AsSpan(Right + component * optionDimensions, optionDimensions), vector);
            }
        }

        public void Score(double[] p, ReadOnlySpan<double> optionProjections, ReadOnlySpan<double> state,
            Span<double> left, Span<double> scores)
        {
            for (int component = 0; component < rank; component++)
                left[component] = TensorPrimitives.Dot(p.AsSpan(component * stateDimensions, stateDimensions), state);
            for (int option = 0; option < optionCount; option++)
                scores[option] = p[Bias] + TensorPrimitives.Dot(left, optionProjections.Slice(option * rank, rank));
        }

        public void Accumulate(double[] p, double[] optionProjections, double[] states, int[] targets,
            double[] weights, ReadOnlySpan<int> rows, double[] partial)
        {
            Array.Clear(partial);
            Span<double> left = stackalloc double[rank];
            Span<double> errors = optionCount <= 256 ? stackalloc double[optionCount] : new double[optionCount];
            Span<double> projected = partial.AsSpan(Right, optionCount * rank);
            foreach (int row in rows)
            {
                ReadOnlySpan<double> state = states.AsSpan(row * stateDimensions, stateDimensions);
                Score(p, optionProjections, state, left, errors);
                double maximum = TensorPrimitives.Max(errors);
                double sum = 0;
                for (int option = 0; option < optionCount; option++) sum += errors[option] = Math.Exp(errors[option] - maximum);
                for (int option = 0; option < optionCount; option++)
                {
                    double error = weights[row] * (errors[option] / sum - (option == targets[row] ? 1 : 0));
                    errors[option] = error;
                    partial[^1] += error;
                    Span<double> target = projected.Slice(option * rank, rank);
                    TensorPrimitives.MultiplyAdd(left, error, target, target);
                }
                for (int component = 0; component < rank; component++)
                {
                    double coefficient = 0;
                    for (int option = 0; option < optionCount; option++)
                        coefficient += errors[option] * optionProjections[option * rank + component];
                    Span<double> target = partial.AsSpan(component * stateDimensions, stateDimensions);
                    TensorPrimitives.MultiplyAdd(state, coefficient, target, target);
                }
            }
        }

        public void Combine(ReadOnlySpan<double[]> partials, double[] gradient)
        {
            Array.Clear(gradient);
            foreach (double[] partial in partials)
            {
                TensorPrimitives.Add(gradient.AsSpan(0, Right), partial.AsSpan(0, Right), gradient.AsSpan(0, Right));
                for (int option = 0; option < optionCount; option++)
                {
                    ReadOnlySpan<double> vector = options.AsSpan(option * optionDimensions, optionDimensions);
                    for (int component = 0; component < rank; component++)
                    {
                        Span<double> target = gradient.AsSpan(Right + component * optionDimensions, optionDimensions);
                        TensorPrimitives.MultiplyAdd(vector, partial[Right + option * rank + component], target, target);
                    }
                }
                gradient[Bias] += partial[^1];
            }
        }

        public double Loss(double[] p, double[] states, int[] targets, double[] weights, double[] optionProjections, int[] rows)
        {
            Project(p, optionProjections);
            var losses = new double[rows.Length];
            Parallel.For(0, (rows.Length + ChunkRows - 1) / ChunkRows, chunk =>
            {
                Span<double> left = stackalloc double[rank];
                Span<double> scores = optionCount <= 256 ? stackalloc double[optionCount] : new double[optionCount];
                int end = Math.Min(rows.Length, (chunk + 1) * ChunkRows);
                for (int i = chunk * ChunkRows; i < end; i++)
                {
                    int row = rows[i];
                    Score(p, optionProjections, states.AsSpan(row * stateDimensions, stateDimensions), left, scores);
                    double maximum = TensorPrimitives.Max(scores);
                    double sum = 0;
                    foreach (double score in scores) sum += Math.Exp(score - maximum);
                    losses[i] = weights[row] * (maximum + Math.Log(sum) - scores[targets[row]]);
                }
            });
            double total = 0, weightTotal = 0;
            for (int i = 0; i < rows.Length; i++)
            {
                total += losses[i];
                weightTotal += weights[rows[i]];
            }
            return total / Math.Max(weightTotal, 1e-9);
        }
    }
    private static float[] OneHot(int index, int dimensions)
    {
        var vector = new float[dimensions];
        vector[index] = 1;
        return vector;
    }

    private static void Initialize(Span<double> values, double bound, Random random)
    {
        for (int i = 0; i < values.Length; i++) values[i] = (2 * random.NextDouble() - 1) * bound;
    }

    private static void Shuffle(int[] values, Random random)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    internal sealed record TrainingFit(BilinearOutcomeHead Head, IReadOnlyList<double> ValidationLosses,
        int Epochs, int BestEpoch, double TrainLoss, double? ValidationLoss, double? ReportLoss);
}
