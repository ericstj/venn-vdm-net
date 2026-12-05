using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace VennNet;

/// <summary>Multinomial logistic-regression head trained on labeled embedding vectors.</summary>
public sealed class LinearChoiceHead
{
    private static readonly double[] CandidateCs = [0.01, 0.1, 1, 10, 100];
    private readonly double[,] _weights;
    private readonly double[] _bias;
    private readonly Dictionary<string, int> _labelIndices;
    private readonly VennOption[] _options;

    internal LinearChoiceHead(double[,] weights, double[] bias, IReadOnlyList<VennOption> options,
        double c = 0, int iterations = 0)
    {
        _weights = weights;
        _bias = bias;
        _options = options.Select(o => new VennOption(o.Label, (float[])o.Vector.Clone())).ToArray();
        _labelIndices = options.Select((option, index) => (option.Label, index))
            .ToDictionary(pair => pair.Label, pair => pair.index, StringComparer.Ordinal);
        C = c;
        Iterations = iterations;
    }

    internal int Dimensions => _weights.GetLength(1);
    internal ReadOnlySpan<double> Weights => MemoryMarshal.CreateReadOnlySpan(ref _weights[0, 0], _weights.Length);
    internal ReadOnlySpan<double> Bias => _bias;

    /// <summary>The registered option labels in training order.</summary>
    public IReadOnlyList<VennOption> Options => Array.AsReadOnly(_options.Select(o => new VennOption(o.Label, (float[])o.Vector.Clone())).ToArray());

    /// <summary>Fit with the multinomial cross-entropy objective and L2-regularized weights.</summary>
    /// <param name="vectors">One finite feature vector per training example.</param>
    /// <param name="targets">The zero-based option index for each example.</param>
    /// <param name="options">Distinct labeled option vectors; vector rows identify labels at inference.</param>
    /// <param name="c">Inverse regularization strength used by the upstream objective.</param>
    /// <param name="sampleWeights">Optional positive per-example loss weights.</param>
    public static LinearChoiceHead Fit(IReadOnlyList<float[]> vectors, IReadOnlyList<int> targets,
        IReadOnlyList<VennOption> options, double c = 1, IReadOnlyList<double>? sampleWeights = null)
        => FitCore(vectors, targets, options, c, sampleWeights, requireAllClasses: true);

    internal static LinearChoiceHead FitCore(IReadOnlyList<float[]> vectors, IReadOnlyList<int> targets,
        IReadOnlyList<VennOption> options, double c, IReadOnlyList<double>? sampleWeights, bool requireAllClasses)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        ArgumentNullException.ThrowIfNull(targets);
        ArgumentNullException.ThrowIfNull(options);
        if (vectors.Count < 2 || vectors.Count != targets.Count)
            throw new ArgumentException("Provide matching vectors and targets for at least two examples.");
        if (options.Count is < 2 or > 256 || options.Any(option => option is null ||
            string.IsNullOrEmpty(option.Label) || option.Label == "none") ||
            options.Select(option => option.Label).Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must have distinct nonempty labels and cannot include 'none'.", nameof(options));
        if (!double.IsFinite(c) || c <= 0) throw new ArgumentOutOfRangeException(nameof(c));
        int dimensions = vectors[0]?.Length ?? 0;
        if (dimensions == 0) throw new ArgumentException("Training vectors cannot be empty.", nameof(vectors));
        foreach (VennOption option in options)
        {
            if (option.Vector is null || option.Vector.Length != dimensions)
                throw new ArgumentException("Each option vector must match the training-vector dimension.", nameof(options));
            VectorMath.ValidateAndCopy(option.Vector, dimensions, nameof(options));
        }

        if (sampleWeights is not null && sampleWeights.Count != vectors.Count)
            throw new ArgumentException("Provide one sample weight per training vector.", nameof(sampleWeights));

        var x = new double[checked(vectors.Count * dimensions)];
        var y = new int[vectors.Count];
        var weights = new double[vectors.Count];
        var classCounts = new int[options.Count];
        for (int i = 0; i < vectors.Count; i++)
        {
            float[] vector = vectors[i] ?? throw new ArgumentException("Training vectors cannot be null.", nameof(vectors));
            if (vector.Length != dimensions) throw new ArgumentException("Training vectors must have equal dimensions.", nameof(vectors));
            Span<double> row = x.AsSpan(i * dimensions, dimensions);
            double normSquared = 0;
            for (int j = 0; j < dimensions; j++)
            {
                float value = vector[j];
                if (!float.IsFinite(value)) throw new ArgumentException("Training vectors must be finite.", nameof(vectors));
                row[j] = value;
                normSquared += (double)value * value;
            }

            if (normSquared <= 1e-24) throw new ArgumentException("Training vectors must be nonzero.", nameof(vectors));
            TensorPrimitives.Multiply(row, 1 / Math.Sqrt(normSquared), row);
            if ((uint)targets[i] >= (uint)options.Count) throw new ArgumentOutOfRangeException(nameof(targets));
            y[i] = targets[i];
            classCounts[y[i]]++;
            double weight = sampleWeights is null ? 1 : sampleWeights[i];
            if (!double.IsFinite(weight) || weight <= 0) throw new ArgumentOutOfRangeException(nameof(sampleWeights));
            weights[i] = weight;
        }
        if (requireAllClasses && classCounts.Any(count => count == 0)) throw new ArgumentException("Every option needs at least one training example.", nameof(targets));

        (double[] parameters, int iterations) = Minimize(new Problem(x, y, weights, options.Count, dimensions, c));
        var fittedWeights = new double[options.Count, dimensions];
        var bias = new double[options.Count];
        for (int label = 0; label < options.Count; label++)
        {
            for (int feature = 0; feature < dimensions; feature++)
                fittedWeights[label, feature] = parameters[label * dimensions + feature];
            bias[label] = parameters[options.Count * dimensions + label];
        }
        return new LinearChoiceHead(fittedWeights, bias, options)
        {
            Iterations = iterations,
            C = c
        };
    }

    /// <summary>Choose C by stratified cross-validation and calibrate on out-of-fold logits.</summary>
    public static LinearChoiceTrainingResult FitCrossValidated(IReadOnlyList<float[]> vectors,
        IReadOnlyList<int> targets, IReadOnlyList<VennOption> options, int folds = 5, int seed = 0,
        IReadOnlyList<double>? sampleWeights = null)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        ArgumentNullException.ThrowIfNull(targets);
        ArgumentNullException.ThrowIfNull(options);
        if (vectors.Count != targets.Count || targets.Count < 4)
            throw new ArgumentException("Provide matching vectors and targets for at least four examples.");
        if (folds is < 2 or > 20) throw new ArgumentOutOfRangeException(nameof(folds));
        if (targets.Any(target => target < 0 || target >= options.Count))
            throw new ArgumentOutOfRangeException(nameof(targets));
        int[] counts = Enumerable.Range(0, options.Count).Select(label => targets.Count(target => target == label)).ToArray();
        int k = Math.Min(folds, counts.Min());
        if (k < 2 || counts.Any(count => count < 2))
            throw new ArgumentException("Each label needs at least two training examples for cross-validation.", nameof(targets));
        if (sampleWeights is not null && (sampleWeights.Count != vectors.Count ||
            sampleWeights.Any(weight => !double.IsFinite(weight) || weight <= 0)))
            throw new ArgumentException("Provide one positive finite weight per example.", nameof(sampleWeights));

        var foldByRow = new int[targets.Count];
        var random = new Random(seed);
        for (int label = 0; label < options.Count; label++)
        {
            int[] rows = Enumerable.Range(0, targets.Count).Where(row => targets[row] == label).ToArray();
            for (int i = rows.Length - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (rows[i], rows[j]) = (rows[j], rows[i]);
            }
            for (int i = 0; i < rows.Length; i++) foldByRow[rows[i]] = i % k;
        }

        double[] lossByC = new double[CandidateCs.Length];
        var oofByC = new double[CandidateCs.Length][][];
        for (int candidate = 0; candidate < CandidateCs.Length; candidate++) oofByC[candidate] = new double[targets.Count][];
        Parallel.For(0, CandidateCs.Length * k, job =>
        {
            int candidate = job / k, fold = job % k;
            int[] trainRows = Enumerable.Range(0, targets.Count).Where(row => foldByRow[row] != fold).ToArray();
            LinearChoiceHead head = Fit(trainRows.Select(row => vectors[row]).ToArray(),
                trainRows.Select(row => targets[row]).ToArray(), options, CandidateCs[candidate],
                sampleWeights is null ? null : trainRows.Select(row => sampleWeights[row]).ToArray());
            for (int row = 0; row < targets.Count; row++)
                if (foldByRow[row] == fold) oofByC[candidate][row] = head.Logits(vectors[row]);
        });
        for (int candidate = 0; candidate < CandidateCs.Length; candidate++)
        {
            double[][] oof = oofByC[candidate];
            double weightedLoss = 0, totalWeight = 0;
            for (int row = 0; row < targets.Count; row++)
            {
                double weight = sampleWeights?[row] ?? 1;
                weightedLoss += weight * CrossEntropy(oof[row], targets[row]);
                totalWeight += weight;
            }
            lossByC[candidate] = weightedLoss / totalWeight;
        }

        int best = 0;
        for (int i = 1; i < CandidateCs.Length; i++)
            if (lossByC[i] < lossByC[best]) best = i;
        LinearChoiceHead final = Fit(vectors, targets, options, CandidateCs[best], sampleWeights);
        double temperature = FitTemperature(oofByC[best], targets, sampleWeights);
        var lossMap = CandidateCs.Select((c, i) => (Key: c, Value: lossByC[i]))
            .ToDictionary(item => item.Key, item => item.Value);
        return new LinearChoiceTrainingResult(final, CandidateCs[best], temperature, lossMap, k, seed);
    }

    /// <summary>Number of L-BFGS iterations used during fitting.</summary>
    public int Iterations { get; private init; }

    /// <summary>The fitted regularization parameter, or zero when it was not recorded in an imported family.</summary>
    public double C { get; private init; }

    /// <summary>Return one raw logit per registered option.</summary>
    public double[] Logits(ReadOnlySpan<float> state) => LogitsCore(state, normalize: true);

    internal double[] RawLogits(ReadOnlySpan<float> state) => LogitsCore(state, normalize: false);

    private double[] LogitsCore(ReadOnlySpan<float> state, bool normalize)
    {
        int dimensions = _weights.GetLength(1);
        if (state.Length != dimensions) throw new ArgumentException($"Expected {dimensions} dimensions.", nameof(state));
        double normSquared = 0;
        foreach (float value in state)
        {
            if (!float.IsFinite(value)) throw new ArgumentException("State must be finite.", nameof(state));
            normSquared += (double)value * value;
        }
        if (normSquared <= 1e-24) throw new ArgumentException("State must be nonzero.", nameof(state));
        double inverseNorm = normalize ? 1 / Math.Sqrt(normSquared) : 1;
        Span<double> normalized = dimensions <= 1024 ? stackalloc double[dimensions] : new double[dimensions];
        for (int j = 0; j < dimensions; j++) normalized[j] = state[j] * inverseNorm;
        ReadOnlySpan<double> weights = MemoryMarshal.CreateReadOnlySpan(ref _weights[0, 0], _weights.Length);
        var logits = new double[_weights.GetLength(0)];
        for (int label = 0; label < logits.Length; label++)
            logits[label] = _bias[label] + TensorPrimitives.Dot(weights.Slice(label * dimensions, dimensions), normalized);
        return logits;
    }

    /// <summary>Answer using a subset of registered labels and their matching option vectors.</summary>
    public DecisionResult Decide(ReadOnlySpan<float> state, IReadOnlyList<string> labels,
        double temperature = 1, double? threshold = null)
        => DecideCore(state, labels, temperature, threshold, normalize: true);

    internal DecisionResult DecideRaw(ReadOnlySpan<float> state, IReadOnlyList<string> labels,
        double temperature, double? threshold)
        => DecideCore(state, labels, temperature, threshold, normalize: false);

    private DecisionResult DecideCore(ReadOnlySpan<float> state, IReadOnlyList<string> labels,
        double temperature, double? threshold, bool normalize)
    {
        ArgumentNullException.ThrowIfNull(labels);
        if (labels.Count is < 1 or > 256 || labels.Any(label => !_labelIndices.ContainsKey(label)) ||
            labels.Distinct(StringComparer.Ordinal).Count() != labels.Count)
            throw new ArgumentException("Requested labels must be distinct registered options.", nameof(labels));
        if (!double.IsFinite(temperature) || temperature <= 0) throw new ArgumentOutOfRangeException(nameof(temperature));
        if (threshold is not null && (!double.IsFinite(threshold.Value) || threshold < 0 || threshold > 1))
            throw new ArgumentOutOfRangeException(nameof(threshold));
        double[] allLogits = LogitsCore(state, normalize);
        var probabilities = new double[labels.Count];
        double maximum = labels.Max(label => allLogits[_labelIndices[label]]) / temperature;
        double sum = 0;
        for (int i = 0; i < labels.Count; i++)
            sum += probabilities[i] = Math.Exp(allLogits[_labelIndices[labels[i]]] / temperature - maximum);
        for (int i = 0; i < probabilities.Length; i++) probabilities[i] /= sum;
        int best = 0;
        for (int i = 1; i < probabilities.Length; i++) if (probabilities[i] > probabilities[best]) best = i;
        var distribution = new Dictionary<string, double>(StringComparer.Ordinal);
        for (int i = 0; i < labels.Count; i++) distribution.Add(labels[i], probabilities[i]);
        distribution.Add("none", 0);
        string answer = threshold is not null && probabilities[best] < threshold ? "none" : labels[best];
        return new DecisionResult(answer, distribution, probabilities[best], false);
    }

    /// <summary>L-BFGS with a strong-Wolfe line search and the termination rules of <c>torch.optim.LBFGS</c>.</summary>
    private static (double[] Parameters, int Iterations) Minimize(Problem problem)
    {
        const int maxIterations = 500, maxEvaluations = maxIterations * 5 / 4, historySize = 20;
        const double toleranceGradient = 1e-9, toleranceChange = 1e-12;
        int length = problem.Length;
        var point = new double[length];
        var (value, gradient) = problem.Evaluate(point);
        int evaluations = 1;
        if (Math.Abs(TensorPrimitives.MaxMagnitude(gradient)) <= toleranceGradient) return (point, 0);
        var sHistory = new List<double[]>(historySize);
        var yHistory = new List<double[]>(historySize);
        var rhoHistory = new List<double>(historySize);
        double[] direction = new double[length], previousGradient = new double[length];
        double step = 0, scale = 1;
        int iteration = 0;
        while (iteration < maxIterations)
        {
            iteration++;
            if (iteration == 1) TensorPrimitives.Negate(gradient, direction);
            else
            {
                var y = new double[length];
                var s = new double[length];
                TensorPrimitives.Subtract(gradient, previousGradient, y);
                TensorPrimitives.Multiply(direction, step, s);
                double ys = Dot(y, s);
                if (ys > 1e-10)
                {
                    if (sHistory.Count == historySize)
                    {
                        sHistory.RemoveAt(0);
                        yHistory.RemoveAt(0);
                        rhoHistory.RemoveAt(0);
                    }
                    sHistory.Add(s);
                    yHistory.Add(y);
                    rhoHistory.Add(1 / ys);
                    scale = ys / Dot(y, y);
                }
                direction = TwoLoop(gradient, sHistory, yHistory, rhoHistory, scale);
            }
            gradient.CopyTo(previousGradient, 0);
            double previousValue = value;
            step = iteration == 1 ? Math.Min(1, 1 / TensorPrimitives.SumOfMagnitudes(gradient)) : 1;
            double slope = Dot(gradient, direction);
            if (slope > -toleranceChange) break;
            (value, gradient, step, int used) = StrongWolfe(problem, point, step, direction, value, gradient, slope,
                maxEvaluations - evaluations);
            TensorPrimitives.MultiplyAdd(direction, step, point, point);
            evaluations += used;
            if (iteration == maxIterations || evaluations >= maxEvaluations ||
                Math.Abs(TensorPrimitives.MaxMagnitude(gradient)) <= toleranceGradient ||
                Math.Abs(TensorPrimitives.MaxMagnitude(direction)) * Math.Abs(step) <= toleranceChange ||
                Math.Abs(value - previousValue) < toleranceChange)
                break;
        }
        return (point, iteration);
    }

    private static (double Value, double[] Gradient, double Step, int Evaluations) StrongWolfe(Problem problem,
        double[] point, double step, double[] direction, double value, double[] gradient, double slope, int maxSearches)
    {
        const double c1 = 1e-4, c2 = 0.9, toleranceChange = 1e-9;
        double directionNorm = Math.Abs(TensorPrimitives.MaxMagnitude(direction));
        var trial = new double[point.Length];
        (double, double[]) Evaluate(double t)
        {
            TensorPrimitives.MultiplyAdd(direction, t, point, trial);
            return problem.Evaluate(trial);
        }

        var (newValue, newGradient) = Evaluate(step);
        int evaluations = 1;
        double newSlope = Dot(newGradient, direction);
        double previousStep = 0, previousValue = value, previousSlope = slope;
        double[] previousGradient = gradient;
        Span<double> bracket = stackalloc double[2], bracketValue = stackalloc double[2], bracketSlope = stackalloc double[2];
        var bracketGradient = new double[2][];
        bool done = false, single = false;
        int searches = 0;
        while (searches < maxSearches)
        {
            bool exceeded = newValue > value + c1 * step * slope || (searches > 1 && newValue >= previousValue);
            if (!exceeded && Math.Abs(newSlope) <= -c2 * slope)
            {
                bracket[0] = step; bracketValue[0] = newValue; bracketGradient[0] = newGradient;
                done = single = true;
                break;
            }
            if (exceeded || newSlope >= 0)
            {
                bracket[0] = previousStep; bracket[1] = step;
                bracketValue[0] = previousValue; bracketValue[1] = newValue;
                bracketGradient[0] = previousGradient; bracketGradient[1] = newGradient;
                bracketSlope[0] = previousSlope; bracketSlope[1] = newSlope;
                break;
            }
            double next = CubicInterpolate(previousStep, previousValue, previousSlope, step, newValue, newSlope,
                step + 0.01 * (step - previousStep), step * 10);
            previousStep = step;
            previousValue = newValue;
            previousGradient = newGradient;
            previousSlope = newSlope;
            step = next;
            (newValue, newGradient) = Evaluate(step);
            evaluations++;
            newSlope = Dot(newGradient, direction);
            searches++;
        }
        if (searches == maxSearches)
        {
            bracket[0] = 0; bracket[1] = step;
            bracketValue[0] = value; bracketValue[1] = newValue;
            bracketGradient[0] = gradient; bracketGradient[1] = newGradient;
            single = false;
        }

        bool insufficientProgress = false;
        int low = single || bracketValue[0] <= bracketValue[1] ? 0 : 1, high = 1 - low;
        while (!done && searches < maxSearches)
        {
            if (Math.Abs(bracket[1] - bracket[0]) * directionNorm < toleranceChange) break;
            double t = CubicInterpolate(bracket[0], bracketValue[0], bracketSlope[0], bracket[1], bracketValue[1], bracketSlope[1],
                Math.Min(bracket[0], bracket[1]), Math.Max(bracket[0], bracket[1]));
            double upper = Math.Max(bracket[0], bracket[1]), lower = Math.Min(bracket[0], bracket[1]);
            double eps = 0.1 * (upper - lower);
            if (Math.Min(upper - t, t - lower) < eps)
            {
                if (insufficientProgress || t >= upper || t <= lower)
                {
                    t = Math.Abs(t - upper) < Math.Abs(t - lower) ? upper - eps : lower + eps;
                    insufficientProgress = false;
                }
                else insufficientProgress = true;
            }
            else insufficientProgress = false;

            (newValue, newGradient) = Evaluate(t);
            evaluations++;
            newSlope = Dot(newGradient, direction);
            searches++;
            if (newValue > value + c1 * t * slope || newValue >= bracketValue[low])
            {
                bracket[high] = t; bracketValue[high] = newValue; bracketGradient[high] = newGradient; bracketSlope[high] = newSlope;
                (low, high) = bracketValue[0] <= bracketValue[1] ? (0, 1) : (1, 0);
            }
            else
            {
                if (Math.Abs(newSlope) <= -c2 * slope) done = true;
                else if (newSlope * (bracket[high] - bracket[low]) >= 0)
                {
                    bracket[high] = bracket[low]; bracketValue[high] = bracketValue[low];
                    bracketGradient[high] = bracketGradient[low]; bracketSlope[high] = bracketSlope[low];
                }
                bracket[low] = t; bracketValue[low] = newValue; bracketGradient[low] = newGradient; bracketSlope[low] = newSlope;
            }
        }
        return (bracketValue[low], bracketGradient[low], bracket[low], evaluations);
    }

    private static double CubicInterpolate(double x1, double f1, double g1, double x2, double f2, double g2,
        double lowerBound, double upperBound)
    {
        double d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2);
        double squared = d1 * d1 - g1 * g2;
        if (squared < 0) return (lowerBound + upperBound) / 2;
        double d2 = Math.Sqrt(squared);
        double minimum = x1 <= x2
            ? x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
            : x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2));
        return Math.Min(Math.Max(minimum, lowerBound), upperBound);
    }
    private sealed class Problem(double[] x, int[] y, double[] weights, int classes, int dimensions, double c)
    {
        private const int ChunkRows = 256;
        private readonly int _chunks = (y.Length + ChunkRows - 1) / ChunkRows;
        private double[][]? _partials;

        public int Length => classes * dimensions + classes;

        public (double Value, double[] Gradient) Evaluate(double[] parameters)
        {
            int weightCount = classes * dimensions;
            var gradient = new double[parameters.Length];
            parameters.AsSpan(0, weightCount).CopyTo(gradient);
            double objective = 0.5 * TensorPrimitives.SumOfSquares(parameters.AsSpan(0, weightCount));
            if (_chunks == 1) return (objective + Accumulate(parameters, 0, y.Length, gradient), gradient);
            double[][] partials = _partials ??= Enumerable.Range(0, _chunks).Select(_ => new double[Length + 1]).ToArray();
            Parallel.For(0, _chunks, chunk =>
            {
                double[] partial = partials[chunk];
                Array.Clear(partial);
                int start = chunk * ChunkRows;
                partial[^1] = Accumulate(parameters, start, Math.Min(y.Length, start + ChunkRows), partial);
            });
            foreach (double[] partial in partials)
            {
                TensorPrimitives.Add(gradient, partial.AsSpan(0, gradient.Length), gradient);
                objective += partial[^1];
            }
            return (objective, gradient);
        }

        private double Accumulate(double[] parameters, int start, int end, Span<double> gradient)
        {
            int weightCount = classes * dimensions;
            Span<double> logits = stackalloc double[classes];
            double objective = 0;
            for (int row = start; row < end; row++)
            {
                ReadOnlySpan<double> features = x.AsSpan(row * dimensions, dimensions);
                for (int label = 0; label < classes; label++)
                    logits[label] = parameters[weightCount + label] + TensorPrimitives.Dot(parameters.AsSpan(label * dimensions, dimensions), features);
                double logNormalizer = LogSumExp(logits);
                double scale = c * weights[row];
                objective += scale * (logNormalizer - logits[y[row]]);
                for (int label = 0; label < classes; label++)
                {
                    double error = scale * (Math.Exp(logits[label] - logNormalizer) - (label == y[row] ? 1 : 0));
                    Span<double> target = gradient.Slice(label * dimensions, dimensions);
                    TensorPrimitives.MultiplyAdd(features, error, target, target);
                    gradient[weightCount + label] += error;
                }
            }
            return objective;
        }

        private static double LogSumExp(ReadOnlySpan<double> values)
        {
            double max = double.NegativeInfinity;
            foreach (double value in values) max = Math.Max(max, value);
            double sum = 0;
            foreach (double value in values) sum += Math.Exp(value - max);
            return max + Math.Log(sum);
        }
    }
    private static double FitTemperature(double[][] logits, IReadOnlyList<int> targets,
        IReadOnlyList<double>? sampleWeights)
    {
        double left = -5, right = 5;
        const double ratio = 0.6180339887498949;
        double x1 = right - ratio * (right - left), x2 = left + ratio * (right - left);
        double f1 = TemperatureLoss(logits, targets, sampleWeights, Math.Exp(x1));
        double f2 = TemperatureLoss(logits, targets, sampleWeights, Math.Exp(x2));
        for (int iteration = 0; iteration < 100; iteration++)
        {
            if (f1 <= f2)
            {
                right = x2;
                x2 = x1;
                f2 = f1;
                x1 = right - ratio * (right - left);
                f1 = TemperatureLoss(logits, targets, sampleWeights, Math.Exp(x1));
            }
            else
            {
                left = x1;
                x1 = x2;
                f1 = f2;
                x2 = left + ratio * (right - left);
                f2 = TemperatureLoss(logits, targets, sampleWeights, Math.Exp(x2));
            }
        }
        return Math.Exp((left + right) / 2);
    }

    private static double TemperatureLoss(double[][] logits, IReadOnlyList<int> targets,
        IReadOnlyList<double>? sampleWeights, double temperature)
    {
        double weightedLoss = 0, totalWeight = 0;
        for (int row = 0; row < targets.Count; row++)
        {
            double weight = sampleWeights?[row] ?? 1;
            weightedLoss += weight * CrossEntropy(logits[row], targets[row], temperature);
            totalWeight += weight;
        }
        return weightedLoss / totalWeight;
    }

    private static double CrossEntropy(double[] logits, int target, double temperature = 1)
    {
        double maximum = logits.Max() / temperature;
        double sum = 0;
        foreach (double logit in logits) sum += Math.Exp(logit / temperature - maximum);
        return maximum + Math.Log(sum) - logits[target] / temperature;
    }

    private static double[] TwoLoop(double[] gradient, List<double[]> sHistory, List<double[]> yHistory,
        List<double> rhoHistory, double scale)
    {
        var result = (double[])gradient.Clone();
        var alpha = new double[sHistory.Count];
        for (int i = sHistory.Count - 1; i >= 0; i--)
        {
            alpha[i] = rhoHistory[i] * Dot(sHistory[i], result);
            AddScaled(result, yHistory[i], -alpha[i]);
        }
        TensorPrimitives.Multiply(result, scale, result);
        for (int i = 0; i < sHistory.Count; i++)
        {
            double beta = rhoHistory[i] * Dot(yHistory[i], result);
            AddScaled(result, sHistory[i], alpha[i] - beta);
        }
        for (int i = 0; i < result.Length; i++) result[i] = -result[i];
        return result;
    }

    private static void AddScaled(double[] target, double[] values, double scale)
        => TensorPrimitives.MultiplyAdd(values, scale, target, target);

    private static double Dot(double[] left, double[] right) => TensorPrimitives.Dot(left, right);
}

/// <summary>Cross-validated linear head and its chosen hyperparameters.</summary>
public sealed record LinearChoiceTrainingResult(LinearChoiceHead Head, double C, double Temperature,
    IReadOnlyDictionary<double, double> CrossValidationLossByC, int Folds, int Seed);
