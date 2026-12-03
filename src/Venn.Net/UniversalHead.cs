using System.Numerics.Tensors;

namespace VennNet;

/// <summary>
/// A frozen upstream abstention head (<c>CosineAbstention</c> or <c>ContextAbstention</c>) used as the base of a
/// residual family. Options and the question are centered on the centroid of the asked option subset.
/// </summary>
/// <remarks>
/// Every quantity the head needs from a state is linear in it: <c>W·s</c> for the abstention MLP and the raw option
/// dot products <c>s·O</c>. Callers therefore project states once and evaluate any option subset from a
/// precomputed option Gram matrix, which also makes attention-pooled field states cheap to differentiate.
/// </remarks>
internal sealed class UniversalHead
{
    private const int D = VennModel.Dimensions;
    private readonly Dictionary<string, object?> _tensors;
    private readonly float[] _stateWeight, _questionWeight;
    private readonly double[] _bias, _output, _maximumWeight, _countWeight;
    private readonly double _outputBias;

    private UniversalHead(string className, Dictionary<string, object?> tensors)
    {
        ClassName = className;
        IsContext = className == "ContextAbstention";
        string[] expected = IsContext
            ? ["log_temperature", "none_intercept", "none.0.weight", "none.0.bias", "none.2.weight", "none.2.bias"]
            : ["temperature", "none_intercept", "none.0.weight", "none.0.bias", "none.2.weight", "none.2.bias"];
        if (tensors.Count != expected.Length || expected.Any(key => !tensors.ContainsKey(key)))
            throw new InvalidDataException($"Unexpected {className} state dictionary.");
        _tensors = expected.ToDictionary(key => key, key => tensors[key], StringComparer.Ordinal);
        int inputs = IsContext ? 2 * D + 2 : 2 * D;
        TorchArchive.Tensor first = Get(tensors, "none.0.weight");
        if (first.Shape.Length != 2 || first.Shape[1] != inputs || first.Shape[0] is < 1 or > 4096)
            throw new InvalidDataException($"Unexpected {className} hidden layer.");
        Hidden = first.Shape[0];
        float scale = Scalar(tensors, IsContext ? "log_temperature" : "temperature");
        Temperature = IsContext ? Math.Exp(Math.Clamp(scale, -7, 3)) : scale;
        if (!(Temperature > 0)) throw new InvalidDataException("Universal temperature must be positive.");
        NoneIntercept = Scalar(tensors, "none_intercept");
        _bias = Vector(tensors, "none.0.bias", [Hidden]);
        _output = Vector(tensors, "none.2.weight", [1, Hidden]);
        _outputBias = Vector(tensors, "none.2.bias", [1])[0];
        _stateWeight = new float[Hidden * D];
        _questionWeight = new float[Hidden * D];
        _maximumWeight = new double[IsContext ? Hidden : 0];
        _countWeight = new double[IsContext ? Hidden : 0];
        for (int unit = 0; unit < Hidden; unit++)
        {
            first.Values.AsSpan(unit * inputs, D).CopyTo(_stateWeight.AsSpan(unit * D));
            first.Values.AsSpan(unit * inputs + D, D).CopyTo(_questionWeight.AsSpan(unit * D));
            if (IsContext)
            {
                _maximumWeight[unit] = first.Values[unit * inputs + 2 * D];
                _countWeight[unit] = first.Values[unit * inputs + 2 * D + 1];
            }
        }
    }

    /// <summary>The upstream class name recorded in family metadata.</summary>
    public string ClassName { get; }
    /// <summary>Whether this is upstream's <c>ContextAbstention</c>.</summary>
    public bool IsContext { get; }
    /// <summary>Width of the abstention MLP.</summary>
    public int Hidden { get; }
    /// <summary>The cosine temperature.</summary>
    public double Temperature { get; }
    /// <summary>The abstention bias.</summary>
    public double NoneIntercept { get; }

    public static UniversalHead Create(string className, Dictionary<string, object?> tensors)
    {
        if (className is not ("CosineAbstention" or "ContextAbstention"))
            throw new InvalidDataException("Unsupported universal head class.");
        return new UniversalHead(className, tensors);
    }

    /// <summary>The upstream state dictionary in module order.</summary>
    public Dictionary<string, object?> StateDictionary() => new(_tensors, StringComparer.Ordinal);

    /// <summary>Precompute the question and option terms for a family's registered options.</summary>
    public Basis CreateBasis(ReadOnlySpan<float> question, float[][] options)
    {
        int classes = options.Length;
        var basis = new Basis(classes, Hidden);
        for (int unit = 0; unit < Hidden; unit++)
        {
            ReadOnlySpan<float> weights = _questionWeight.AsSpan(unit * D, D);
            basis.Question[unit] = TensorPrimitives.Dot(weights, question);
            for (int option = 0; option < classes; option++)
                basis.Options[option * Hidden + unit] = TensorPrimitives.Dot(weights, options[option]);
        }
        double[] q = Doubles(question);
        double[][] o = options.Select(Doubles).ToArray();
        basis.QuestionSquared = TensorPrimitives.Dot(q, q);
        for (int i = 0; i < classes; i++)
        {
            basis.QuestionDots[i] = TensorPrimitives.Dot(q, o[i]);
            for (int j = i; j < classes; j++)
                basis.Gram[i * classes + j] = basis.Gram[j * classes + i] = TensorPrimitives.Dot(o[i], o[j]);
        }
        return basis;
    }

    /// <summary>Write the abstention-MLP state projection <c>W·s</c>.</summary>
    public void Project(ReadOnlySpan<float> state, Span<float> hidden)
    {
        for (int unit = 0; unit < Hidden; unit++)
            hidden[unit] = TensorPrimitives.Dot(_stateWeight.AsSpan(unit * D, D), state);
    }

    /// <summary>Center the selected options and question and fill <paramref name="subset"/>.</summary>
    public void Prepare(Basis basis, ReadOnlySpan<int> classes, Subset subset)
    {
        int k = classes.Length, count = basis.Classes;
        subset.Count = k;
        double total = 0, questionDots = 0;
        for (int j = 0; j < k; j++)
        {
            double row = 0;
            for (int i = 0; i < k; i++) row += basis.Gram[classes[j] * count + classes[i]];
            subset.RowMeans[j] = row / k;
            total += row;
            questionDots += basis.QuestionDots[classes[j]];
        }
        double meanGram = total / ((double)k * k);
        for (int j = 0; j < k; j++)
            subset.Norms[j] = Math.Max(Math.Sqrt(Math.Max(basis.Gram[classes[j] * (count + 1)] - 2 * subset.RowMeans[j] + meanGram, 0)), 1e-12);
        double questionNorm = Math.Max(Math.Sqrt(Math.Max(basis.QuestionSquared - 2 * questionDots / k + meanGram, 0)), 1e-12);
        Span<double> centroid = subset.Hidden.AsSpan(0, Hidden);
        centroid.Clear();
        for (int j = 0; j < k; j++)
        {
            ReadOnlySpan<double> option = basis.Options.AsSpan(classes[j] * Hidden, Hidden);
            TensorPrimitives.Add(centroid, option, centroid);
        }
        for (int unit = 0; unit < Hidden; unit++)
            subset.Hidden[unit] = _bias[unit] + (basis.Question[unit] - centroid[unit] / k) / questionNorm;
        subset.LogCount = Math.Log(k);
    }

    /// <summary>
    /// Write option logits and the abstention logit from a state's projection <paramref name="hidden"/> and its raw
    /// dot products <paramref name="dots"/> with the subset options. <paramref name="activations"/> keeps the
    /// pre-activations for <see cref="Backward"/>.
    /// </summary>
    public void Forward(Subset subset, ReadOnlySpan<double> hidden, ReadOnlySpan<double> dots, Span<double> logits,
        Span<double> activations)
    {
        int k = subset.Count;
        double mean = 0;
        for (int j = 0; j < k; j++) mean += dots[j];
        mean /= k;
        double maximum = double.NegativeInfinity;
        for (int j = 0; j < k; j++)
        {
            double cosine = (dots[j] - mean) / subset.Norms[j];
            maximum = Math.Max(maximum, cosine);
            logits[j] = cosine / Temperature;
        }
        double none = _outputBias + NoneIntercept;
        for (int unit = 0; unit < Hidden; unit++)
        {
            double value = hidden[unit] + subset.Hidden[unit];
            if (IsContext) value += _maximumWeight[unit] * maximum + _countWeight[unit] * subset.LogCount;
            activations[unit] = value;
            none += _output[unit] * VectorMath.Gelu(value);
        }
        logits[k] = IsContext ? none + subset.LogCount : none;
    }

    /// <summary>Backpropagate logit gradients to the state projection and the raw option dot products.</summary>
    public void Backward(Subset subset, ReadOnlySpan<double> dots, ReadOnlySpan<double> activations,
        ReadOnlySpan<double> gradient, Span<double> hiddenGradient, Span<double> dotGradient)
    {
        int k = subset.Count;
        double noneGradient = gradient[k], maximumGradient = 0;
        for (int unit = 0; unit < Hidden; unit++)
        {
            double delta = noneGradient * _output[unit] * VectorMath.GeluDerivative(activations[unit]);
            hiddenGradient[unit] = delta;
            if (IsContext) maximumGradient += delta * _maximumWeight[unit];
        }
        int best = 0;
        double mean = 0;
        for (int j = 0; j < k; j++) mean += dots[j];
        mean /= k;
        if (IsContext)
        {
            double maximum = double.NegativeInfinity;
            for (int j = 0; j < k; j++)
            {
                double cosine = (dots[j] - mean) / subset.Norms[j];
                if (cosine > maximum) { maximum = cosine; best = j; }
            }
        }
        double sum = 0;
        for (int j = 0; j < k; j++)
        {
            double cosine = gradient[j] / Temperature + (IsContext && j == best ? maximumGradient : 0);
            dotGradient[j] = cosine / subset.Norms[j];
            sum += dotGradient[j];
        }
        for (int j = 0; j < k; j++) dotGradient[j] -= sum / k;
    }

    private static double[] Doubles(float[] values) => Array.ConvertAll(values, value => (double)value);
    private static double[] Doubles(ReadOnlySpan<float> values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++) result[i] = values[i];
        return result;
    }

    private static TorchArchive.Tensor Get(Dictionary<string, object?> tensors, string key)
        => tensors[key] as TorchArchive.Tensor ?? throw new InvalidDataException($"Missing universal tensor '{key}'.");

    private static float Scalar(Dictionary<string, object?> tensors, string key)
    {
        TorchArchive.Tensor tensor = Get(tensors, key);
        if (tensor.Shape.Length != 0 || tensor.Values.Length != 1) throw new InvalidDataException($"Universal '{key}' must be a scalar.");
        return tensor.Values[0];
    }

    private static double[] Vector(Dictionary<string, object?> tensors, string key, int[] shape)
    {
        TorchArchive.Tensor tensor = Get(tensors, key);
        if (!tensor.Shape.SequenceEqual(shape)) throw new InvalidDataException($"Unexpected universal '{key}' shape.");
        return Doubles(tensor.Values);
    }

    /// <summary>Question and option terms for one family's registered options.</summary>
    internal sealed class Basis(int classes, int hidden)
    {
        public int Classes { get; } = classes;
        public double[] Question { get; } = new double[hidden];
        public double[] Options { get; } = new double[classes * hidden];
        public double[] Gram { get; } = new double[classes * classes];
        public double[] QuestionDots { get; } = new double[classes];
        public double QuestionSquared { get; set; }
    }

    /// <summary>Reusable centering terms for one option subset.</summary>
    internal sealed class Subset(int classes, int hidden)
    {
        public int Count { get; set; }
        public double[] Norms { get; } = new double[classes];
        public double[] RowMeans { get; } = new double[classes];
        public double[] Hidden { get; } = new double[hidden];
        public double LogCount { get; set; }
    }
}
