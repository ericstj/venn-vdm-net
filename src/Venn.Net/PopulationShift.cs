using System.Numerics.Tensors;

namespace VennNet;

/// <summary>Permutation-calibrated RBF MMD test for differences between two vector populations.</summary>
public static class PopulationShift
{
    /// <summary>Compare two populations with a seeded permutation test; the p-value is not P(shifted).</summary>
    public static PopulationShiftResult Test(IReadOnlyList<float[]> populationA, IReadOnlyList<float[]> populationB,
        double bandwidth, int permutations = 199, ulong seed = 42, double alpha = 0.05)
    {
        ArgumentNullException.ThrowIfNull(populationA);
        ArgumentNullException.ThrowIfNull(populationB);
        if (populationA.Count < 2 || populationB.Count < 2 || permutations < 19)
            throw new ArgumentException("Need two nonempty populations and at least 19 permutations.");
        if (!double.IsFinite(bandwidth) || bandwidth <= 0) throw new ArgumentOutOfRangeException(nameof(bandwidth));
        if (!double.IsFinite(alpha) || alpha <= 0 || alpha >= 1) throw new ArgumentOutOfRangeException(nameof(alpha));

        int dimensions = populationA[0]?.Length ?? 0;
        if (dimensions == 0) throw new ArgumentException("Vectors cannot be empty.", nameof(populationA));
        int count = checked(populationA.Count + populationB.Count);
        var vectors = new double[checked(count * dimensions)];
        Copy(populationA, vectors, 0, dimensions, nameof(populationA));
        Copy(populationB, vectors, populationA.Count, dimensions, nameof(populationB));

        double denominator = 2 * bandwidth * bandwidth;
        if (denominator == 0) throw new ArgumentOutOfRangeException(nameof(bandwidth), "Bandwidth is too small to square.");
        var kernel = new double[checked(count * count)];
        var norms = new double[count];
        for (int i = 0; i < count; i++)
            norms[i] = TensorPrimitives.Dot(vectors.AsSpan(i * dimensions, dimensions), vectors.AsSpan(i * dimensions, dimensions));
        for (int i = 0; i < count; i++)
        {
            kernel[i * count + i] = 1;
            for (int j = i + 1; j < count; j++)
            {
                double dot = TensorPrimitives.Dot(vectors.AsSpan(i * dimensions, dimensions), vectors.AsSpan(j * dimensions, dimensions));
                double squaredDistance = Math.Max(0, norms[i] + norms[j] - 2 * dot);
                double value = Math.Exp(-squaredDistance / denominator);
                kernel[i * count + j] = value;
                kernel[j * count + i] = value;
            }
        }

        var weights = new double[count];
        Array.Fill(weights, 1.0 / populationA.Count, 0, populationA.Count);
        Array.Fill(weights, -1.0 / populationB.Count, populationA.Count, populationB.Count);
        double observed = Statistic(kernel, weights, count);
        var random = new NumpyRandom(seed);
        var permuted = new double[count];
        int exceedances = 0;
        for (int repeat = 0; repeat < permutations; repeat++)
        {
            int[] order = random.Permutation(count);
            for (int i = 0; i < count; i++) permuted[i] = weights[order[i]];
            if (Statistic(kernel, permuted, count) >= observed) exceedances++;
        }
        double pValue = (1.0 + exceedances) / (permutations + 1.0);
        return new PopulationShiftResult(pValue <= alpha, pValue, Math.Sqrt(Math.Max(observed, 0)),
            "permutation-calibrated RBF MMD; p-value is not P(shifted)");
    }

    private static double Statistic(double[] kernel, double[] weights, int count)
    {
        double result = 0;
        for (int i = 0; i < count; i++)
        {
            double row = 0;
            for (int j = 0; j < count; j++) row += kernel[i * count + j] * weights[j];
            result += weights[i] * row;
        }
        return result;
    }

    private static void Copy(IReadOnlyList<float[]> source, double[] destination, int rowOffset, int dimensions, string parameter)
    {
        for (int row = 0; row < source.Count; row++)
        {
            float[] vector = source[row] ?? throw new ArgumentException("Vectors cannot be null.", parameter);
            if (vector.Length != dimensions) throw new ArgumentException("Population vectors must have equal dimensions.", parameter);
            Span<double> values = destination.AsSpan((rowOffset + row) * dimensions, dimensions);
            for (int column = 0; column < dimensions; column++)
            {
                if (!float.IsFinite(vector[column])) throw new ArgumentException("Population vectors must be finite.", parameter);
                values[column] = vector[column];
            }
        }
    }
}

/// <summary>RBF MMD population-shift test result; <see cref="PValue"/> is not a posterior probability.</summary>
public sealed record PopulationShiftResult(bool Shifted, double PValue, double EffectSize, string Test);
