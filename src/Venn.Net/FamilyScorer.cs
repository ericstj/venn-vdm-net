using System.Numerics.Tensors;

namespace VennNet;

/// <summary>
/// Upstream <c>FamilyScorer</c>: option residuals (rank-16 bilinear below 1000 examples, otherwise a hidden-64 MLP over
/// pairwise features) plus a learned abstention correction, optionally attention-pooling multi-field states.
/// </summary>
/// <remarks>Parameters live in one flat array in the upstream state-dictionary order.</remarks>
internal sealed class FamilyScorer
{
    public const int D = VennModel.Dimensions, Rank = 16, Hidden = 64;
    private const int NoneInputs = 2 * D + 2, MlpInputs = 4 * D;

    public FamilyScorer(int examples, bool fields)
    {
        LowRank = examples < 1000;
        Fields = fields;
        int offset = 0;
        if (LowRank)
        {
            Left = offset; offset += Rank * D;
            Right = offset; offset += Rank * D;
        }
        else
        {
            MlpWeight = offset; offset += Hidden * MlpInputs;
            MlpBias = offset; offset += Hidden;
            MlpOutput = offset; offset += Hidden;
            MlpOutputBias = offset; offset += 1;
        }
        NoneWeight = offset; offset += Hidden * NoneInputs;
        NoneBias = offset; offset += Hidden;
        NoneOutput = offset; offset += Hidden;
        NoneOutputBias = offset; offset += 1;
        if (fields) { Query = offset; offset += D * D; }
        Count = offset;
        Parameters = new double[Count];
    }

    public bool LowRank { get; }
    public bool Fields { get; }
    public int Count { get; }
    public double[] Parameters { get; }
    public string ScorerName => LowRank ? "rank16_bilinear" : "residual_mlp_hidden64";
    private int Left { get; }
    private int Right { get; }
    private int MlpWeight { get; }
    private int MlpBias { get; }
    private int MlpOutput { get; }
    private int MlpOutputBias { get; }
    private int NoneWeight { get; }
    private int NoneBias { get; }
    private int NoneOutput { get; }
    private int NoneOutputBias { get; }
    private int Query { get; }

    /// <summary>Apply PyTorch's default <c>Linear</c> initialization and upstream's zeroed output layers.</summary>
    public void Initialize(Random random)
    {
        double[] p = Parameters;
        Array.Clear(p);
        if (LowRank) Uniform(p.AsSpan(Left, Rank * D), D, random);
        else
        {
            Uniform(p.AsSpan(MlpWeight, Hidden * MlpInputs), MlpInputs, random);
            Uniform(p.AsSpan(MlpBias, Hidden), MlpInputs, random);
        }
        Uniform(p.AsSpan(NoneWeight, Hidden * NoneInputs), NoneInputs, random);
        Uniform(p.AsSpan(NoneBias, Hidden), NoneInputs, random);
    }

    private static void Uniform(Span<double> values, int fanIn, Random random)
    {
        double bound = 1 / Math.Sqrt(fanIn);
        for (int i = 0; i < values.Length; i++) values[i] = (2 * random.NextDouble() - 1) * bound;
    }

    private IEnumerable<(string Name, int Offset, int[] Shape)> Layout()
    {
        if (LowRank)
        {
            yield return ("left.weight", Left, [Rank, D]);
            yield return ("right.weight", Right, [Rank, D]);
        }
        else
        {
            yield return ("scorer.0.weight", MlpWeight, [Hidden, MlpInputs]);
            yield return ("scorer.0.bias", MlpBias, [Hidden]);
            yield return ("scorer.2.weight", MlpOutput, [1, Hidden]);
            yield return ("scorer.2.bias", MlpOutputBias, [1]);
        }
        yield return ("none.0.weight", NoneWeight, [Hidden, NoneInputs]);
        yield return ("none.0.bias", NoneBias, [Hidden]);
        yield return ("none.2.weight", NoneOutput, [1, Hidden]);
        yield return ("none.2.bias", NoneOutputBias, [1]);
        if (Fields) yield return ("query.weight", Query, [D, D]);
    }

    /// <summary>Return the upstream state dictionary as float32 tensors.</summary>
    public Dictionary<string, object?> StateDictionary()
    {
        var result = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach ((string name, int offset, int[] shape) in Layout())
        {
            int length = shape.Aggregate(1, (a, b) => a * b);
            var values = new float[length];
            for (int i = 0; i < length; i++) values[i] = (float)Parameters[offset + i];
            result.Add(name, new TorchArchive.Tensor(values, shape));
        }
        return result;
    }

    /// <summary>Load an upstream state dictionary, requiring exactly this architecture's tensors.</summary>
    public void Load(Dictionary<string, object?> tensors)
    {
        var layout = Layout().ToArray();
        if (tensors.Count != layout.Length) throw new InvalidDataException("The family scorer does not match its metadata.");
        foreach ((string name, int offset, int[] shape) in layout)
        {
            if (!tensors.TryGetValue(name, out object? value) || value is not TorchArchive.Tensor tensor || !tensor.Shape.SequenceEqual(shape))
                throw new InvalidDataException($"The family scorer tensor '{name}' does not match its metadata.");
            for (int i = 0; i < tensor.Values.Length; i++) Parameters[offset + i] = tensor.Values[i];
        }
    }

    /// <summary>Compute the parameter-dependent terms shared by every state in a batch.</summary>
    public void Prepare(FamilyData data, Constants constants)
    {
        double[] p = Parameters;
        double[] q = data.Question;
        int classes = data.Classes;
        for (int unit = 0; unit < Hidden; unit++)
            constants.NoneQuestion[unit] = p[NoneBias + unit] + TensorPrimitives.Dot(p.AsSpan(NoneWeight + unit * NoneInputs + D, D), q);
        if (LowRank)
        {
            for (int c = 0; c < classes; c++)
                for (int r = 0; r < Rank; r++)
                    constants.RightOptions[c * Rank + r] = TensorPrimitives.Dot(p.AsSpan(Right + r * D, D), data.Option(c));
        }
        else
        {
            Span<double> product = stackalloc double[D];
            for (int c = 0; c < classes; c++)
            {
                TensorPrimitives.Multiply(data.Option(c), q, product);
                for (int unit = 0; unit < Hidden; unit++)
                    constants.MlpOptions[c * Hidden + unit] = p[MlpBias + unit] +
                        TensorPrimitives.Dot(p.AsSpan(MlpWeight + unit * MlpInputs + 3 * D, D), product);
            }
        }
        if (Fields)
            for (int i = 0; i < D; i++) constants.Query[i] = TensorPrimitives.Dot(p.AsSpan(Query + i * D, D), q);
    }

    /// <summary>
    /// Score <paramref name="options"/> for one row, writing <c>options + 1</c> logits to <c>work.Logits</c> and
    /// returning the cross-entropy at <paramref name="target"/> (or 0 when it is negative). When
    /// <paramref name="gradient"/> is supplied, accumulates <paramref name="weight"/> times the loss gradient.
    /// </summary>
    public double Evaluate(FamilyData data, Constants constants, int row, ReadOnlySpan<int> options, int target,
        double weight, Gradient? gradient, Work work, bool baseline = false)
    {
        double[] p = Parameters;
        int k = options.Length;
        UniversalHead universal = data.Universal;
        int uh = universal.Hidden;
        Span<double> s = work.State;
        Span<double> hidden = work.UniversalHidden.AsSpan(0, uh);
        Span<double> dots = work.Dots.AsSpan(0, k);
        Pool(data, constants, row, options, work, baseline);
        universal.Prepare(data.Basis, options, work.Subset);
        Span<double> logits = work.Logits.AsSpan(0, k + 1);
        universal.Forward(work.Subset, hidden, dots, logits, work.UniversalActivations);
        if (baseline) return target < 0 ? 0 : LogSumExp(logits) - logits[target];

        double maximum = double.NegativeInfinity;
        int best = 0;
        for (int j = 0; j < k; j++) if (dots[j] > maximum) { maximum = dots[j]; best = j; }
        if (LowRank)
        {
            for (int r = 0; r < Rank; r++) work.LeftState[r] = TensorPrimitives.Dot(p.AsSpan(Left + r * D, D), s);
            for (int j = 0; j < k; j++)
                logits[j] += TensorPrimitives.Dot(work.LeftState, constants.RightOptions.AsSpan(options[j] * Rank, Rank));
        }
        else
        {
            Span<double> stateQuestion = work.StateQuestion;
            TensorPrimitives.Multiply(s, data.Question, stateQuestion);
            for (int unit = 0; unit < Hidden; unit++)
                work.MlpShared[unit] = TensorPrimitives.Dot(p.AsSpan(MlpWeight + unit * MlpInputs + 2 * D, D), stateQuestion);
            for (int j = 0; j < k; j++)
            {
                ReadOnlySpan<double> option = data.Option(options[j]);
                Span<double> product = work.Product.AsSpan(j * D, D), distance = work.Distance.AsSpan(j * D, D);
                TensorPrimitives.Multiply(s, option, product);
                TensorPrimitives.Subtract(s, option, distance);
                TensorPrimitives.Abs(distance, distance);
                double residual = p[MlpOutputBias];
                for (int unit = 0; unit < Hidden; unit++)
                {
                    int offset = MlpWeight + unit * MlpInputs;
                    double value = TensorPrimitives.Dot(p.AsSpan(offset, D), product) + TensorPrimitives.Dot(p.AsSpan(offset + D, D), distance)
                        + work.MlpShared[unit] + constants.MlpOptions[options[j] * Hidden + unit];
                    work.MlpActivations[j * Hidden + unit] = value;
                    residual += p[MlpOutput + unit] * VectorMath.Gelu(value);
                }
                logits[j] += residual;
            }
        }
        double logCount = Math.Log(k), none = p[NoneOutputBias];
        for (int unit = 0; unit < Hidden; unit++)
        {
            int offset = NoneWeight + unit * NoneInputs;
            double value = TensorPrimitives.Dot(p.AsSpan(offset, D), s) + p[offset + 2 * D] * maximum
                + p[offset + 2 * D + 1] * logCount + constants.NoneQuestion[unit];
            work.NoneActivations[unit] = value;
            none += p[NoneOutput + unit] * VectorMath.Gelu(value);
        }
        logits[k] += none;
        if (target < 0) return 0;
        double loss = LogSumExp(logits) - logits[target];
        if (gradient is null) return loss;

        Span<double> delta = work.Delta.AsSpan(0, k + 1);
        double max = TensorPrimitives.Max(logits), sum = 0;
        for (int j = 0; j <= k; j++) sum += delta[j] = Math.Exp(logits[j] - max);
        for (int j = 0; j <= k; j++) delta[j] = delta[j] / sum * weight;
        delta[target] -= weight;
        double[] g = gradient.Values;
        Span<double> stateGradient = work.StateGradient;
        bool fields = Fields;
        if (fields) stateGradient.Clear();
        Span<double> dotGradient = work.DotGradient.AsSpan(0, k);
        dotGradient.Clear();

        if (LowRank)
        {
            Span<double> leftGradient = work.LeftGradient;
            leftGradient.Clear();
            for (int j = 0; j < k; j++)
            {
                ReadOnlySpan<double> right = constants.RightOptions.AsSpan(options[j] * Rank, Rank);
                TensorPrimitives.MultiplyAdd(right, delta[j], leftGradient, leftGradient);
                Span<double> classGradient = gradient.RightOptions.AsSpan(options[j] * Rank, Rank);
                TensorPrimitives.MultiplyAdd(work.LeftState, delta[j], classGradient, classGradient);
            }
            for (int r = 0; r < Rank; r++)
            {
                Span<double> leftRow = g.AsSpan(Left + r * D, D);
                TensorPrimitives.MultiplyAdd(s, leftGradient[r], leftRow, leftRow);
                if (fields) TensorPrimitives.MultiplyAdd(p.AsSpan(Left + r * D, D), leftGradient[r], stateGradient, stateGradient);
            }
        }
        else
        {
            Span<double> shared = work.MlpSharedGradient;
            shared.Clear();
            for (int j = 0; j < k; j++)
            {
                if (delta[j] == 0) continue;
                ReadOnlySpan<double> product = work.Product.AsSpan(j * D, D), distance = work.Distance.AsSpan(j * D, D);
                Span<double> classGradient = gradient.MlpOptions.AsSpan(options[j] * Hidden, Hidden);
                g[MlpOutputBias] += delta[j];
                for (int unit = 0; unit < Hidden; unit++)
                {
                    double value = work.MlpActivations[j * Hidden + unit];
                    g[MlpOutput + unit] += delta[j] * VectorMath.Gelu(value);
                    double unitDelta = delta[j] * p[MlpOutput + unit] * VectorMath.GeluDerivative(value);
                    if (unitDelta == 0) continue;
                    int offset = MlpWeight + unit * MlpInputs;
                    Span<double> productGradient = g.AsSpan(offset, D), distanceGradient = g.AsSpan(offset + D, D);
                    TensorPrimitives.MultiplyAdd(product, unitDelta, productGradient, productGradient);
                    TensorPrimitives.MultiplyAdd(distance, unitDelta, distanceGradient, distanceGradient);
                    classGradient[unit] += unitDelta;
                    shared[unit] += unitDelta;
                    if (fields)
                    {
                        // d(s*o)/ds = o and d|s-o|/ds = sign(s-o).
                        Span<double> optionGradient = work.OptionGradient;
                        TensorPrimitives.Multiply(p.AsSpan(offset, D), unitDelta, optionGradient);
                        TensorPrimitives.Multiply(optionGradient, data.Option(options[j]), optionGradient);
                        TensorPrimitives.Add(stateGradient, optionGradient, stateGradient);
                        AddSignGradient(s, data.Option(options[j]), p.AsSpan(offset + D, D), unitDelta, stateGradient);
                    }
                }
            }
            for (int unit = 0; unit < Hidden; unit++)
            {
                if (shared[unit] == 0) continue;
                int offset = MlpWeight + unit * MlpInputs + 2 * D;
                Span<double> sharedRow = g.AsSpan(offset, D);
                TensorPrimitives.MultiplyAdd(work.StateQuestion, shared[unit], sharedRow, sharedRow);
                if (fields)
                {
                    Span<double> optionGradient = work.OptionGradient;
                    TensorPrimitives.Multiply(p.AsSpan(offset, D), shared[unit], optionGradient);
                    TensorPrimitives.Multiply(optionGradient, data.Question, optionGradient);
                    TensorPrimitives.Add(stateGradient, optionGradient, stateGradient);
                }
            }
        }

        double noneDelta = delta[k], maximumGradient = 0;
        g[NoneOutputBias] += noneDelta;
        for (int unit = 0; unit < Hidden; unit++)
        {
            double value = work.NoneActivations[unit];
            g[NoneOutput + unit] += noneDelta * VectorMath.Gelu(value);
            double unitDelta = noneDelta * p[NoneOutput + unit] * VectorMath.GeluDerivative(value);
            int offset = NoneWeight + unit * NoneInputs;
            Span<double> noneRow = g.AsSpan(offset, D);
            TensorPrimitives.MultiplyAdd(s, unitDelta, noneRow, noneRow);
            g[offset + 2 * D] += unitDelta * maximum;
            g[offset + 2 * D + 1] += unitDelta * logCount;
            gradient.NoneQuestion[unit] += unitDelta;
            if (fields)
            {
                TensorPrimitives.MultiplyAdd(p.AsSpan(offset, D), unitDelta, stateGradient, stateGradient);
                maximumGradient += unitDelta * p[offset + 2 * D];
            }
        }
        if (fields)
        {
            dotGradient[best] += maximumGradient;
            Span<double> hiddenGradient = work.UniversalHiddenGradient.AsSpan(0, uh);
            Span<double> universalDots = work.UniversalDotGradient.AsSpan(0, k);
            universal.Backward(work.Subset, dots, work.UniversalActivations, delta, hiddenGradient, universalDots);
            TensorPrimitives.Add(dotGradient, universalDots, dotGradient);
            PoolBackward(data, row, options, work, gradient);
        }
        return loss;
    }

    private static void AddSignGradient(ReadOnlySpan<double> state, ReadOnlySpan<double> option, ReadOnlySpan<double> weights,
        double scale, Span<double> destination)
    {
        for (int i = 0; i < state.Length; i++)
        {
            double difference = state[i] - option[i];
            if (difference != 0) destination[i] += scale * weights[i] * Math.Sign(difference);
        }
    }

    /// <summary>
    /// Fill <c>work.State</c>, the universal projection and the subset dot products. Multi-field rows are
    /// attention-pooled with the learned query and normalized; <paramref name="baseline"/> instead averages fields.
    /// </summary>
    private void Pool(FamilyData data, Constants constants, int row, ReadOnlySpan<int> options, Work work, bool baseline)
    {
        int fields = data.FieldCount, uh = data.Universal.Hidden, k = options.Length;
        Span<double> s = work.State, hidden = work.UniversalHidden.AsSpan(0, uh), dots = work.Dots.AsSpan(0, k);
        Span<double> beta = work.Beta.AsSpan(0, fields);
        if (!Fields && !baseline)
        {
            ReadOnlySpan<float> state = data.State(row, 0);
            for (int i = 0; i < D; i++) s[i] = state[i];
            ReadOnlySpan<float> projection = data.Projection(row, 0);
            for (int i = 0; i < uh; i++) hidden[i] = projection[i];
            ReadOnlySpan<float> rowDots = data.Dots(row, 0);
            for (int j = 0; j < k; j++) dots[j] = rowDots[options[j]];
            return;
        }
        if (baseline || !Fields)
        {
            beta.Fill(1.0 / fields);
            work.Norm = 1;
        }
        else
        {
            Span<double> attention = work.Attention.AsSpan(0, fields);
            for (int f = 0; f < fields; f++)
                attention[f] = Dot(data.State(row, f), constants.Query);
            double max = TensorPrimitives.Max(attention), sum = 0;
            for (int f = 0; f < fields; f++) sum += attention[f] = Math.Exp(attention[f] - max);
            for (int f = 0; f < fields; f++) attention[f] /= sum;
            s.Clear();
            for (int f = 0; f < fields; f++) AddScaled(data.State(row, f), attention[f], s);
            double norm = Math.Max(Math.Sqrt(TensorPrimitives.Dot(s, s)), 1e-12);
            work.Norm = norm;
            for (int f = 0; f < fields; f++) beta[f] = attention[f] / norm;
        }
        s.Clear();
        hidden.Clear();
        dots.Clear();
        for (int f = 0; f < fields; f++)
        {
            AddScaled(data.State(row, f), beta[f], s);
            AddScaled(data.Projection(row, f), beta[f], hidden);
            ReadOnlySpan<float> rowDots = data.Dots(row, f);
            for (int j = 0; j < k; j++) dots[j] += beta[f] * rowDots[options[j]];
        }
    }

    private void PoolBackward(FamilyData data, int row, ReadOnlySpan<int> options, Work work, Gradient gradient)
    {
        int fields = data.FieldCount, uh = data.Universal.Hidden, k = options.Length;
        Span<double> betaGradient = work.BetaGradient.AsSpan(0, fields);
        ReadOnlySpan<double> hiddenGradient = work.UniversalHiddenGradient.AsSpan(0, uh);
        ReadOnlySpan<double> dotGradient = work.DotGradient.AsSpan(0, k);
        for (int f = 0; f < fields; f++)
        {
            double value = Dot(data.State(row, f), work.StateGradient) + Dot(data.Projection(row, f), hiddenGradient);
            ReadOnlySpan<float> rowDots = data.Dots(row, f);
            for (int j = 0; j < k; j++) value += dotGradient[j] * rowDots[options[j]];
            betaGradient[f] = value;
        }
        // s = sum(a_f F_f) / |p|, so beta_f = a_f / |p| and |p| depends on every a_g through p.F_f.
        ReadOnlySpan<double> attention = work.Attention.AsSpan(0, fields);
        double norm = work.Norm, coupling = 0;
        for (int f = 0; f < fields; f++) coupling += betaGradient[f] * attention[f];
        Span<double> attentionGradient = work.AttentionGradient.AsSpan(0, fields);
        double weighted = 0;
        for (int f = 0; f < fields; f++)
        {
            double projection = Dot(data.State(row, f), work.State) * norm;
            attentionGradient[f] = betaGradient[f] / norm - coupling / (norm * norm * norm) * projection;
            weighted += attention[f] * attentionGradient[f];
        }
        for (int f = 0; f < fields; f++)
            AddScaled(data.State(row, f), attention[f] * (attentionGradient[f] - weighted), gradient.Query);
    }

    /// <summary>Fold batch-level class and question terms into the parameter gradient.</summary>
    public void Finish(FamilyData data, Gradient gradient)
    {
        double[] g = gradient.Values;
        int classes = data.Classes;
        if (LowRank)
        {
            for (int c = 0; c < classes; c++)
                for (int r = 0; r < Rank; r++)
                {
                    double value = gradient.RightOptions[c * Rank + r];
                    if (value == 0) continue;
                    Span<double> row = g.AsSpan(Right + r * D, D);
                    TensorPrimitives.MultiplyAdd(data.Option(c), value, row, row);
                }
        }
        else
        {
            Span<double> product = stackalloc double[D];
            for (int c = 0; c < classes; c++)
            {
                TensorPrimitives.Multiply(data.Option(c), data.Question, product);
                for (int unit = 0; unit < Hidden; unit++)
                {
                    double value = gradient.MlpOptions[c * Hidden + unit];
                    if (value == 0) continue;
                    g[MlpBias + unit] += value;
                    Span<double> row = g.AsSpan(MlpWeight + unit * MlpInputs + 3 * D, D);
                    TensorPrimitives.MultiplyAdd(product, value, row, row);
                }
            }
        }
        for (int unit = 0; unit < Hidden; unit++)
        {
            double value = gradient.NoneQuestion[unit];
            g[NoneBias + unit] += value;
            Span<double> row = g.AsSpan(NoneWeight + unit * NoneInputs + D, D);
            TensorPrimitives.MultiplyAdd(data.Question, value, row, row);
        }
        if (Fields)
            for (int i = 0; i < D; i++)
            {
                double value = gradient.Query[i];
                if (value == 0) continue;
                Span<double> row = g.AsSpan(Query + i * D, D);
                TensorPrimitives.MultiplyAdd(data.Question, value, row, row);
            }
    }

    private static double LogSumExp(ReadOnlySpan<double> values)
    {
        double max = TensorPrimitives.Max(values), sum = 0;
        foreach (double value in values) sum += Math.Exp(value - max);
        return max + Math.Log(sum);
    }

    private static double Dot(ReadOnlySpan<float> left, ReadOnlySpan<double> right)
    {
        double sum = 0;
        for (int i = 0; i < left.Length; i++) sum += left[i] * right[i];
        return sum;
    }

    private static void AddScaled(ReadOnlySpan<float> source, double scale, Span<double> destination)
    {
        for (int i = 0; i < source.Length; i++) destination[i] += scale * source[i];
    }

    /// <summary>Parameter-dependent terms shared by a batch.</summary>
    internal sealed class Constants(int classes)
    {
        public double[] NoneQuestion { get; } = new double[Hidden];
        public double[] RightOptions { get; } = new double[classes * Rank];
        public double[] MlpOptions { get; } = new double[classes * Hidden];
        public double[] Query { get; } = new double[D];
    }

    /// <summary>A gradient accumulator, including batch-level class and question terms.</summary>
    internal sealed class Gradient(int count, int classes)
    {
        public double[] Values { get; } = new double[count];
        public double[] RightOptions { get; } = new double[classes * Rank];
        public double[] MlpOptions { get; } = new double[classes * Hidden];
        public double[] NoneQuestion { get; } = new double[Hidden];
        public double[] Query { get; } = new double[D];

        public void Clear()
        {
            Array.Clear(Values);
            Array.Clear(RightOptions);
            Array.Clear(MlpOptions);
            Array.Clear(NoneQuestion);
            Array.Clear(Query);
        }

        public void Add(Gradient other)
        {
            TensorPrimitives.Add(Values, other.Values, Values);
            TensorPrimitives.Add(RightOptions, other.RightOptions, RightOptions);
            TensorPrimitives.Add(MlpOptions, other.MlpOptions, MlpOptions);
            TensorPrimitives.Add(NoneQuestion, other.NoneQuestion, NoneQuestion);
            TensorPrimitives.Add(Query, other.Query, Query);
        }
    }

    /// <summary>Per-thread scratch space.</summary>
    internal sealed class Work(int classes, int fields, int universalHidden, bool mlp)
    {
        public double[] State { get; } = new double[D];
        public double[] StateGradient { get; } = new double[D];
        public double[] StateQuestion { get; } = new double[D];
        public double[] OptionGradient { get; } = new double[D];
        public double[] UniversalHidden { get; } = new double[universalHidden];
        public double[] UniversalActivations { get; } = new double[universalHidden];
        public double[] UniversalHiddenGradient { get; } = new double[universalHidden];
        public double[] Dots { get; } = new double[classes];
        public double[] DotGradient { get; } = new double[classes];
        public double[] UniversalDotGradient { get; } = new double[classes];
        public double[] Logits { get; } = new double[classes + 1];
        public double[] Delta { get; } = new double[classes + 1];
        public double[] LeftState { get; } = new double[Rank];
        public double[] LeftGradient { get; } = new double[Rank];
        public double[] MlpShared { get; } = new double[Hidden];
        public double[] MlpSharedGradient { get; } = new double[Hidden];
        public double[] MlpActivations { get; } = new double[mlp ? classes * Hidden : 0];
        public double[] Product { get; } = new double[mlp ? classes * D : 0];
        public double[] Distance { get; } = new double[mlp ? classes * D : 0];
        public double[] NoneActivations { get; } = new double[Hidden];
        public double[] Attention { get; } = new double[fields];
        public double[] AttentionGradient { get; } = new double[fields];
        public double[] Beta { get; } = new double[fields];
        public double[] BetaGradient { get; } = new double[fields];
        public double Norm { get; set; }
        public UniversalHead.Subset Subset { get; } = new(classes, universalHidden);
    }
}

/// <summary>
/// Registered states (one or more unit fields per row), their frozen universal projections and raw option dot
/// products, and the family's question and option vectors.
/// </summary>
internal sealed class FamilyData
{
    private readonly float[] _states, _projections, _dots;
    private readonly double[] _options;

    public FamilyData(UniversalHead universal, UniversalHead.Basis basis, float[] question, float[][] options,
        IReadOnlyList<float[][]> rows, int fieldCount, bool multiField)
    {
        Universal = universal;
        Basis = basis;
        Classes = options.Length;
        FieldCount = fieldCount;
        MultiField = multiField;
        Rows = rows.Count;
        Question = Array.ConvertAll(question, value => (double)value);
        _options = new double[Classes * FamilyScorer.D];
        for (int c = 0; c < Classes; c++)
            for (int i = 0; i < FamilyScorer.D; i++) _options[c * FamilyScorer.D + i] = options[c][i];
        int d = FamilyScorer.D, uh = universal.Hidden;
        _states = new float[checked(Rows * fieldCount * d)];
        _projections = new float[checked(Rows * fieldCount * uh)];
        _dots = new float[checked(Rows * fieldCount * Classes)];
        Parallel.For(0, Rows, row =>
        {
            for (int f = 0; f < fieldCount; f++)
            {
                int index = row * fieldCount + f;
                Span<float> state = _states.AsSpan(index * d, d);
                rows[row][f].CopyTo(state);
                universal.Project(state, _projections.AsSpan(index * uh, uh));
                for (int c = 0; c < Classes; c++)
                    _dots[index * Classes + c] = TensorPrimitives.Dot(state, options[c]);
            }
        });
    }

    public UniversalHead Universal { get; }
    public UniversalHead.Basis Basis { get; }
    public int Classes { get; }
    public int FieldCount { get; }
    public bool MultiField { get; }
    public int Rows { get; }
    public double[] Question { get; }
    public ReadOnlySpan<double> Option(int index) => _options.AsSpan(index * FamilyScorer.D, FamilyScorer.D);
    public ReadOnlySpan<float> State(int row, int field)
        => _states.AsSpan((row * FieldCount + field) * FamilyScorer.D, FamilyScorer.D);
    public ReadOnlySpan<float> Projection(int row, int field)
        => _projections.AsSpan((row * FieldCount + field) * Universal.Hidden, Universal.Hidden);
    public ReadOnlySpan<float> Dots(int row, int field)
        => _dots.AsSpan((row * FieldCount + field) * Classes, Classes);
}
