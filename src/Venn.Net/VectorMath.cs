using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace VennNet;

internal static class VectorMath
{
    public static readonly ParallelOptions Parallelism = new();

    public static float[] ValidateAndCopy(ReadOnlySpan<float> vector, int dimensions, string name)
    {
        if (vector.Length != dimensions)
            throw new ArgumentException($"Expected {dimensions} dimensions.", name);
        double squared = 0;
        foreach (float value in vector)
        {
            if (!float.IsFinite(value))
                throw new ArgumentException("Vectors must be finite.", name);
            squared += (double)value * value;
        }
        if (squared <= 1e-24)
            throw new ArgumentException("Vectors must be nonzero.", name);
        return vector.ToArray();
    }

    public static void Normalize(Span<float> vector)
    {
        double squared = 0;
        foreach (float value in vector)
        {
            if (!float.IsFinite(value)) throw new ArgumentException("Centered vectors must be finite.");
            squared += (double)value * value;
        }
        double norm = Math.Max(Math.Sqrt(squared), 1e-12);
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    /// <summary>Validate a finite nonzero vector and write its unit-length copy to <paramref name="destination"/>.</summary>
    public static void ValidateAndNormalize(ReadOnlySpan<float> vector, Span<float> destination, int dimensions, string name)
    {
        if (vector.Length != dimensions)
            throw new ArgumentException($"Expected {dimensions} dimensions.", name);
        float squared = TensorPrimitives.SumOfSquares(vector);
        if (!float.IsFinite(squared) || squared <= 1e-24f)
        {
            ValidateAndCopy(vector, dimensions, name).CopyTo(destination);
            Normalize(destination[..dimensions]);
            return;
        }
        TensorPrimitives.Multiply(vector, (float)(1 / Math.Sqrt(squared)), destination[..dimensions]);
    }

    public static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
        => TensorPrimitives.Dot(left, right);

    public static double Dot(ReadOnlySpan<double> left, ReadOnlySpan<double> right)
        => TensorPrimitives.Dot(left, right);

    /// <summary>Return the squared Euclidean distance between two equal-length vectors.</summary>
    public static float SquaredDistance(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        int length = left.Length, i = 0;
        ref float x = ref MemoryMarshal.GetReference(left);
        ref float y = ref MemoryMarshal.GetReference(right);
        Vector<float> sum0 = default, sum1 = default;
        int n = Vector<float>.Count;
        for (; i <= length - 2 * n; i += 2 * n)
        {
            Vector<float> d0 = Vector.LoadUnsafe(ref x, (nuint)i) - Vector.LoadUnsafe(ref y, (nuint)i);
            Vector<float> d1 = Vector.LoadUnsafe(ref x, (nuint)(i + n)) - Vector.LoadUnsafe(ref y, (nuint)(i + n));
            sum0 = Vector.MultiplyAddEstimate(d0, d0, sum0);
            sum1 = Vector.MultiplyAddEstimate(d1, d1, sum1);
        }
        float result = Vector.Sum(sum0 + sum1);
        for (; i < length; i++)
        {
            float delta = left[i] - right[i];
            result += delta * delta;
        }
        return result;
    }

    /// <summary>Return <c>Σ weights[i] · GELU(hidden[i])</c>, overwriting <paramref name="hidden"/>.</summary>
    public static float GeluDot(Span<float> hidden, ReadOnlySpan<float> weights)
    {
        int length = hidden.Length;
        Span<float> decay = length <= 1024 ? stackalloc float[length] : new float[length];
        TensorPrimitives.Multiply(hidden, hidden, decay);
        TensorPrimitives.Multiply(decay, -0.5f, decay);
        TensorPrimitives.Exp(decay, decay);
        ref float x = ref MemoryMarshal.GetReference(hidden);
        ref float e = ref MemoryMarshal.GetReference(decay);
        ref float w = ref MemoryMarshal.GetReference(weights);
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= length - Vector<float>.Count; i += Vector<float>.Count)
        {
            Vector<float> value = Vector.LoadUnsafe(ref x, (nuint)i);
            Vector<float> t = Vector<float>.One / (Vector<float>.One + Vector.Abs(value) * new Vector<float>(0.3275911f * 0.70710678f));
            Vector<float> poly = Vector.MultiplyAddEstimate(t, new Vector<float>(1.061405429f), new Vector<float>(-1.453152027f));
            poly = Vector.MultiplyAddEstimate(poly, t, new Vector<float>(1.421413741f));
            poly = Vector.MultiplyAddEstimate(poly, t, new Vector<float>(-0.284496736f));
            poly = Vector.MultiplyAddEstimate(poly, t, new Vector<float>(0.254829592f));
            Vector<float> tail = 0.5f * value * (poly * t * Vector.LoadUnsafe(ref e, (nuint)i));
            Vector<float> gelu = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(value, Vector<float>.Zero), value - tail, tail);
            sum = Vector.MultiplyAddEstimate(gelu, Vector.LoadUnsafe(ref w, (nuint)i), sum);
        }
        float result = Vector.Sum(sum);
        for (; i < length; i++) result += weights[i] * (float)Gelu(hidden[i]);
        return result;
    }

    /// <summary>Apply one AdamW step with decoupled weight decay to <paramref name="parameters"/>.</summary>
    public static void AdamW(Span<double> parameters, ReadOnlySpan<double> gradient, double gradientScale,
        Span<double> firstMoment, Span<double> secondMoment, int step, double learningRate, double weightDecay)
    {
        const double beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
        double correction1 = 1 - Math.Pow(beta1, step);
        double correction2 = 1 - Math.Pow(beta2, step);
        double decay = 1 - learningRate * weightDecay;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            ref double p = ref MemoryMarshal.GetReference(parameters);
            ref double g = ref MemoryMarshal.GetReference(gradient);
            ref double m = ref MemoryMarshal.GetReference(firstMoment);
            ref double v = ref MemoryMarshal.GetReference(secondMoment);
            for (; i <= parameters.Length - Vector<double>.Count; i += Vector<double>.Count)
            {
                Vector<double> scaled = Vector.LoadUnsafe(ref g, (nuint)i) * gradientScale;
                Vector<double> first = Vector.LoadUnsafe(ref m, (nuint)i) * beta1 + scaled * (1 - beta1);
                Vector<double> second = Vector.LoadUnsafe(ref v, (nuint)i) * beta2 + scaled * scaled * (1 - beta2);
                first.StoreUnsafe(ref m, (nuint)i);
                second.StoreUnsafe(ref v, (nuint)i);
                Vector<double> update = first / correction1 / (Vector.SquareRoot(second / correction2) + new Vector<double>(epsilon));
                (Vector.LoadUnsafe(ref p, (nuint)i) * decay - update * learningRate).StoreUnsafe(ref p, (nuint)i);
            }
        }
        for (; i < parameters.Length; i++)
        {
            double scaled = gradient[i] * gradientScale;
            firstMoment[i] = beta1 * firstMoment[i] + (1 - beta1) * scaled;
            secondMoment[i] = beta2 * secondMoment[i] + (1 - beta2) * scaled * scaled;
            double update = firstMoment[i] / correction1 / (Math.Sqrt(secondMoment[i] / correction2) + epsilon);
            parameters[i] = parameters[i] * decay - learningRate * update;
        }
    }

    public static double Gelu(double x)
    {
        // The approximation to erf has a maximum absolute error below 1.5e-7.
        double z = Math.Abs(x) / Math.Sqrt(2);
        double t = 1 / (1 + 0.3275911 * z);
        double erf = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
            - 0.284496736) * t + 0.254829592) * t) * Math.Exp(-z * z);
        return 0.5 * x * (1 + Math.CopySign(erf, x));
    }

    public static double GeluDerivative(double x)
    {
        double z = Math.Abs(x) / Math.Sqrt(2);
        double t = 1 / (1 + 0.3275911 * z);
        double erf = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
            - 0.284496736) * t + 0.254829592) * t) * Math.Exp(-z * z);
        double cdf = 0.5 * (1 + Math.CopySign(erf, x));
        return cdf + x * Math.Exp(-0.5 * x * x) / Math.Sqrt(2 * Math.PI);
    }
}
