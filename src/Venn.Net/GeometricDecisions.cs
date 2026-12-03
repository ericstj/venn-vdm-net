using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;

namespace VennNet;

/// <summary>Geometric decision helpers for nearest references and collection density.</summary>
public static class GeometricDecisions
{
    /// <summary>Choose the nearest reference label using its best reference cosine score.</summary>
    public static NearestReferenceResult NearestReference(ReadOnlySpan<float> query,
        IReadOnlyList<float[]> references, IReadOnlyList<string> labels, IReadOnlyList<string> ids,
        int k = 5, double temperature = 1.048267123796744, double? threshold = null)
    {
        ArgumentNullException.ThrowIfNull(references);
        ArgumentNullException.ThrowIfNull(labels);
        ArgumentNullException.ThrowIfNull(ids);
        if (references.Count < 2 || labels.Count != references.Count || ids.Count != references.Count ||
            labels.Any(string.IsNullOrEmpty) || ids.Any(string.IsNullOrEmpty) || labels.Distinct(StringComparer.Ordinal).Count() < 2)
            throw new ArgumentException("Provide at least two references with IDs and at least two distinct labels.");
        if (k is < 1 or > 100) throw new ArgumentOutOfRangeException(nameof(k));
        if (!double.IsFinite(temperature) || temperature <= 0) throw new ArgumentOutOfRangeException(nameof(temperature));
        if (threshold is not null && (!double.IsFinite(threshold.Value) || threshold < 0 || threshold > 1))
            throw new ArgumentOutOfRangeException(nameof(threshold));
        var normalizedQuery = new float[query.Length];
        VectorMath.ValidateAndNormalize(query, normalizedQuery, query.Length, nameof(query));
        var scores = new float[references.Count];
        ForChunks(references.Count, 2048, (start, end) =>
        {
            for (int i = start; i < end; i++) scores[i] = Cosine(normalizedQuery, references[i], nameof(references));
        });
        var maxima = new Dictionary<string, float>(StringComparer.Ordinal);
        for (int i = 0; i < references.Count; i++)
        {
            ref float maximum = ref CollectionsMarshal.GetValueRefOrAddDefault(maxima, labels[i], out bool exists);
            if (!exists || scores[i] > maximum) maximum = scores[i];
        }
        var ranked = maxima.OrderBy(pair => pair.Value).ThenBy(pair => pair.Key, StringComparer.Ordinal).ToArray();
        string label = ranked[^1].Key;
        double margin = ranked[^1].Value - ranked[^2].Value;
        double probability = Sigmoid(margin / temperature);
        string answer = threshold is not null && probability < threshold ? "none" : label;
        var probabilities = new Dictionary<string, double>(StringComparer.Ordinal)
        {
            [label] = probability,
            ["none"] = 1 - probability
        };
        int[] best = Largest(scores, Math.Min(k, scores.Length));
        var evidence = new string[best.Length];
        for (int i = 0; i < best.Length; i++) evidence[i] = ids[best[i]];
        return new NearestReferenceResult(answer, label, probability, margin, probabilities, evidence);
    }

    /// <summary>Test membership by comparing the candidate's k-NN distance with the members' 95th percentile.</summary>
    public static SetMembershipResult SetMembership(ReadOnlySpan<float> candidate,
        IReadOnlyList<float[]> members)
    {
        ArgumentNullException.ThrowIfNull(members);
        if (members.Count < 2) throw new ArgumentException("Membership needs at least two reference members.", nameof(members));
        int dimensions = candidate.Length;
        var normalizedCandidate = new float[dimensions];
        VectorMath.ValidateAndNormalize(candidate, normalizedCandidate, dimensions, nameof(candidate));
        int count = members.Count;
        var vectors = new float[checked(count * dimensions)];
        for (int i = 0; i < count; i++)
            VectorMath.ValidateAndNormalize(members[i] ?? throw new ArgumentException("Members cannot be null.", nameof(members)),
                vectors.AsSpan(i * dimensions, dimensions), dimensions, nameof(members));
        int k = Math.Min(10, count - 1);
        var candidateDistances = new double[count];
        for (int j = 0; j < count; j++)
            candidateDistances[j] = 1 - VectorMath.Dot(vectors.AsSpan(j * dimensions, dimensions), normalizedCandidate);
        double distance = KthSmallest(candidateDistances, k, -1);
        var packed = new PackedMatrix(vectors, count, dimensions, 0, dimensions);
        var referenceDistances = new double[count];
        const int block = 32;
        ForChunks(count, block, (start, end) =>
        {
            float[] gram = ArrayPool<float>.Shared.Rent(block * packed.Rows);
            var row = new double[count];
            try
            {
                for (int first = start; first < end; first += block)
                {
                    int rows = Math.Min(block, end - first);
                    packed.Multiply(vectors.AsSpan(first * dimensions, rows * dimensions), rows, gram);
                    for (int r = 0; r < rows; r++)
                    {
                        for (int j = 0; j < count; j++) row[j] = Math.Max(0, 1 - gram[r * packed.Rows + j]);
                        referenceDistances[first + r] = KthSmallest(row, k, first + r);
                    }
                }
            }
            finally { ArrayPool<float>.Shared.Return(gram); }
        });
        Array.Sort(referenceDistances);
        double percentile = 0.95 * (referenceDistances.Length - 1);
        int lower = (int)Math.Floor(percentile);
        int upper = (int)Math.Ceiling(percentile);
        double cutoff = referenceDistances[lower] + (referenceDistances[upper] - referenceDistances[lower]) * (percentile - lower);
        return new SetMembershipResult(distance <= cutoff, distance, cutoff, k);
    }

    /// <summary>Rank the most isolated rows by their squared distance to the leave-one-out centroid.</summary>
    public static OddOneOutResult CentroidOutliers(IReadOnlyList<float[]> vectors, int count = 1)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2 || count < 1 || count >= vectors.Count)
            throw new ArgumentOutOfRangeException(nameof(count));
        int dimensions = vectors[0]?.Length ?? 0;
        if (dimensions == 0) throw new ArgumentException("Vectors cannot be empty.", nameof(vectors));
        var values = new float[vectors.Count][];
        var sum = new double[dimensions];
        for (int i = 0; i < vectors.Count; i++)
        {
            values[i] = VectorMath.ValidateAndCopy(vectors[i], dimensions, nameof(vectors));
            for (int j = 0; j < dimensions; j++) sum[j] += values[i][j];
        }
        var distances = new double[vectors.Count];
        double maximum = double.NegativeInfinity;
        for (int i = 0; i < vectors.Count; i++)
        {
            double distance = 0;
            for (int j = 0; j < dimensions; j++)
            {
                double delta = values[i][j] - (sum[j] - values[i][j]) / (vectors.Count - 1);
                distance += delta * delta;
            }
            distances[i] = distance;
            maximum = Math.Max(maximum, distance);
        }
        double total = distances.Sum(distance => Math.Exp(distance - maximum));
        double[] probabilities = distances.Select(distance => Math.Exp(distance - maximum) / total).ToArray();
        int[] outliers = Enumerable.Range(0, vectors.Count).OrderByDescending(i => distances[i]).Take(count).ToArray();
        return new OddOneOutResult(outliers, probabilities, distances);
    }

    /// <summary>Rank rows by squared distance to their k-th nearest other row.</summary>
    public static KnnOutlierResult KnnOutliers(IReadOnlyList<float[]> vectors, int count = 1, int k = 5)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2 || count < 1 || count >= vectors.Count || k < 1 || k >= vectors.Count)
            throw new ArgumentOutOfRangeException(nameof(k));
        int dimensions = vectors[0]?.Length ?? 0;
        if (dimensions == 0) throw new ArgumentException("Vectors cannot be empty.", nameof(vectors));
        int rowCount = vectors.Count;
        var values = new float[checked(rowCount * dimensions)];
        for (int i = 0; i < rowCount; i++)
            VectorMath.ValidateAndCopy(vectors[i], dimensions, nameof(vectors)).CopyTo(values, i * dimensions);
        var norms = new float[rowCount];
        for (int i = 0; i < rowCount; i++)
            norms[i] = TensorPrimitives.SumOfSquares(values.AsSpan(i * dimensions, dimensions));
        var packed = new PackedMatrix(values, rowCount, dimensions, 0, dimensions);
        var distances = new double[rowCount];
        const int block = 32;
        ForChunks(rowCount, block, (start, end) =>
        {
            float[] gram = ArrayPool<float>.Shared.Rent(block * packed.Rows);
            var row = new double[rowCount];
            try
            {
                for (int first = start; first < end; first += block)
                {
                    int rows = Math.Min(block, end - first);
                    packed.Multiply(values.AsSpan(first * dimensions, rows * dimensions), rows, gram);
                    for (int r = 0; r < rows; r++)
                    {
                        float norm = norms[first + r];
                        int offset = r * packed.Rows;
                        for (int j = 0; j < rowCount; j++)
                            row[j] = Math.Max(0f, norm + norms[j] - 2 * gram[offset + j]);
                        distances[first + r] = KthSmallest(row, k, first + r);
                    }
                }
            }
            finally { ArrayPool<float>.Shared.Return(gram); }
        });
        int[] outliers = Enumerable.Range(0, vectors.Count).OrderByDescending(i => distances[i]).Take(count).ToArray();
        return new KnnOutlierResult(outliers, distances);
    }

    private static float Cosine(float[] unitQuery, float[]? vector, string name)
    {
        if (vector is null || vector.Length != unitQuery.Length)
            throw new ArgumentException($"Expected {unitQuery.Length} dimensions.", name);
        float squared = TensorPrimitives.SumOfSquares(vector);
        if (float.IsFinite(squared) && squared > 1e-24f) return VectorMath.Dot(unitQuery, vector) / MathF.Sqrt(squared);
        var normalized = new float[vector.Length];
        VectorMath.ValidateAndNormalize(vector, normalized, vector.Length, name);
        return VectorMath.Dot(unitQuery, normalized);
    }

    /// <summary>Return the indices of the <paramref name="count"/> largest scores, ties broken by the larger index.</summary>
    private static int[] Largest(float[] scores, int count)
    {
        var best = new int[count];
        int filled = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            if (filled == count && !(scores[i] >= scores[best[count - 1]])) continue;
            int position = filled < count ? filled++ : count - 1;
            while (position > 0 && scores[best[position - 1]] <= scores[i]) best[position] = best[--position];
            best[position] = i;
        }
        return best;
    }

    /// <summary>Return the <paramref name="k"/>-th smallest value, ignoring index <paramref name="skip"/>.</summary>
    private static double KthSmallest(double[] values, int k, int skip)
    {
        if (k > 32)
        {
            double[] copy = skip < 0 ? (double[])values.Clone() : [.. values.AsSpan(0, skip), .. values.AsSpan(skip + 1)];
            Array.Sort(copy);
            return copy[k - 1];
        }
        Span<double> smallest = stackalloc double[k];
        int filled = 0;
        for (int i = 0; i < values.Length; i++)
        {
            if (i == skip) continue;
            double value = values[i];
            if (filled == k && !(value < smallest[k - 1])) continue;
            int position = filled < k ? filled++ : k - 1;
            while (position > 0 && smallest[position - 1] > value) smallest[position] = smallest[--position];
            smallest[position] = value;
        }
        return smallest[k - 1];
    }

    private static void ForChunks(int count, int chunk, Action<int, int> body)
    {
        int chunks = (count + chunk - 1) / chunk;
        if (chunks <= 1)
        {
            body(0, count);
            return;
        }
        try
        {
            Parallel.For(0, chunks, index => body(index * chunk, Math.Min(count, (index + 1) * chunk)));
        }
        catch (AggregateException error) when (error.InnerExceptions.Count > 0)
        {
            ExceptionDispatchInfo.Throw(error.InnerExceptions[0]);
        }
    }

    private static double Sigmoid(double value) => value >= 0
        ? 1 / (1 + Math.Exp(-value))
        : Math.Exp(value) / (1 + Math.Exp(value));
}

/// <summary>Nearest-reference prediction and its cosine-margin confidence.</summary>
public sealed record NearestReferenceResult(string Answer, string PredictedLabel, double Probability,
    double Margin, IReadOnlyDictionary<string, double> Probabilities, IReadOnlyList<string> EvidenceIds);

/// <summary>Geometric k-nearest-neighbor set-membership test.</summary>
public sealed record SetMembershipResult(bool IsMember, double Distance, double ReferenceCutoff, int Neighbors);

/// <summary>Most isolated collection rows and the leave-one-out centroid scores.</summary>
public sealed record OddOneOutResult(IReadOnlyList<int> Indices, IReadOnlyList<double> Probabilities,
    IReadOnlyList<double> Distances);

/// <summary>Most isolated collection rows and their k-NN squared-distance scores.</summary>
public sealed record KnnOutlierResult(IReadOnlyList<int> Indices, IReadOnlyList<double> Distances);
