namespace VennNet;

/// <summary>
/// Upstream <c>heads.calibration</c> and the calibration helpers of <c>heads.family</c>: temperature scaling,
/// debiased expected calibration error with bootstrap intervals, and stratified train/selection/report splits.
/// </summary>
/// <remarks>
/// Rows of logits may have different widths (episodes ask different option counts). Bootstrap draws and split
/// permutations use <see cref="Random"/>, so they are seeded and repeatable but do not reproduce NumPy's streams.
/// </remarks>
internal static class Calibration
{
    /// <summary>Fit the softmax temperature minimizing mean cross-entropy, clamped to <c>[e^-5, e^5]</c>.</summary>
    /// <remarks>Cross-entropy is convex in <c>1/T</c>, so a golden-section search on <c>log T</c> finds the optimum.</remarks>
    public static double FitTemperature(IReadOnlyList<double[]> logits, IReadOnlyList<int> targets)
    {
        if (logits.Count == 0 || logits.Count != targets.Count) throw new ArgumentException("Temperature fitting needs logits for every target.");
        double left = -5, right = 5;
        const double ratio = 0.6180339887498949;
        double x1 = right - ratio * (right - left), x2 = left + ratio * (right - left);
        double f1 = Loss(logits, targets, Math.Exp(x1)), f2 = Loss(logits, targets, Math.Exp(x2));
        for (int iteration = 0; iteration < 80; iteration++)
        {
            if (f1 <= f2)
            {
                right = x2; x2 = x1; f2 = f1;
                x1 = right - ratio * (right - left);
                f1 = Loss(logits, targets, Math.Exp(x1));
            }
            else
            {
                left = x1; x1 = x2; f1 = f2;
                x2 = left + ratio * (right - left);
                f2 = Loss(logits, targets, Math.Exp(x2));
            }
        }
        return Math.Exp((left + right) / 2);
    }

    private static double Loss(IReadOnlyList<double[]> logits, IReadOnlyList<int> targets, double temperature)
    {
        double total = 0;
        for (int row = 0; row < logits.Count; row++)
        {
            double[] values = logits[row];
            double max = double.NegativeInfinity;
            foreach (double value in values) max = Math.Max(max, value / temperature);
            double sum = 0;
            foreach (double value in values) sum += Math.Exp(value / temperature - max);
            total += max + Math.Log(sum) - values[targets[row]] / temperature;
        }
        return total / logits.Count;
    }

    /// <summary>Return softmax probabilities of each row of <paramref name="logits"/> at <paramref name="temperature"/>.</summary>
    public static double[][] Probabilities(IReadOnlyList<double[]> logits, double temperature)
    {
        var result = new double[logits.Count][];
        for (int row = 0; row < logits.Count; row++)
        {
            double[] values = logits[row], p = new double[values.Length];
            double max = double.NegativeInfinity, sum = 0;
            foreach (double value in values) max = Math.Max(max, value / temperature);
            for (int i = 0; i < values.Length; i++) sum += p[i] = Math.Exp(values[i] / temperature - max);
            for (int i = 0; i < values.Length; i++) p[i] /= sum;
            result[row] = p;
        }
        return result;
    }

    /// <summary>Return each row's confidence and whether its argmax equals the target.</summary>
    public static (double[] Confidence, bool[] Correct) Outcomes(IReadOnlyList<double[]> probabilities, IReadOnlyList<int> targets)
    {
        var confidence = new double[probabilities.Count];
        var correct = new bool[probabilities.Count];
        for (int row = 0; row < probabilities.Count; row++)
        {
            double[] p = probabilities[row];
            int best = 0;
            for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
            confidence[row] = p[best];
            correct[row] = best == targets[row];
        }
        return (confidence, correct);
    }

    /// <summary>Debiased expected calibration error over 15 equal-width confidence bins.</summary>
    public static double DebiasedEce(ReadOnlySpan<double> confidence, ReadOnlySpan<bool> correct, ReadOnlySpan<int> selected = default)
    {
        const int bins = 15;
        Span<int> counts = stackalloc int[bins];
        Span<double> hits = stackalloc double[bins], sums = stackalloc double[bins];
        counts.Clear(); hits.Clear(); sums.Clear();
        int n = selected.IsEmpty ? confidence.Length : selected.Length;
        for (int i = 0; i < n; i++)
        {
            int row = selected.IsEmpty ? i : selected[i];
            int bin = Math.Min((int)(confidence[row] * bins), bins - 1);
            counts[bin]++;
            sums[bin] += confidence[row];
            if (correct[row]) hits[bin]++;
        }
        double result = 0;
        for (int bin = 0; bin < bins; bin++)
        {
            int count = counts[bin];
            if (count == 0) continue;
            double accuracy = hits[bin] / count, gap = accuracy - sums[bin] / count;
            double variance = accuracy * (1 - accuracy) / Math.Max(count - 1, 1);
            result += (double)count / n * Math.Sqrt(Math.Max(gap * gap - variance, 0));
        }
        return result;
    }

    /// <summary>
    /// Return the debiased ECE and its 95% bootstrap interval from 500 resamples of rows, or of whole groups when
    /// <paramref name="groups"/> labels each row.
    /// </summary>
    public static (double Ece, double[] Interval) EceInterval(IReadOnlyList<double[]> probabilities, IReadOnlyList<int> targets,
        int seed, IReadOnlyList<string>? groups = null, int repeats = 500)
    {
        (double[] confidence, bool[] correct) = Outcomes(probabilities, targets);
        double ece = DebiasedEce(confidence, correct);
        var random = new Random(seed);
        int[][]? positions = groups?.Select((group, row) => (group, row)).GroupBy(item => item.group, StringComparer.Ordinal)
            .OrderBy(group => group.Key, StringComparer.Ordinal).Select(group => group.Select(item => item.row).ToArray()).ToArray();
        var values = new double[repeats];
        var selected = new List<int>(confidence.Length);
        for (int repeat = 0; repeat < repeats; repeat++)
        {
            selected.Clear();
            if (positions is null)
                for (int i = 0; i < confidence.Length; i++) selected.Add(random.Next(confidence.Length));
            else
                for (int i = 0; i < positions.Length; i++) selected.AddRange(positions[random.Next(positions.Length)]);
            values[repeat] = DebiasedEce(confidence, correct, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(selected));
        }
        return (ece, Quantiles(values, 0.025, 0.975));
    }

    /// <summary>NumPy's default (linear) quantiles.</summary>
    public static double[] Quantiles(double[] values, params double[] quantiles)
    {
        double[] sorted = (double[])values.Clone();
        Array.Sort(sorted);
        return quantiles.Select(q =>
        {
            double position = q * (sorted.Length - 1);
            int low = (int)Math.Floor(position), high = Math.Min(low + 1, sorted.Length - 1);
            double t = position - low, difference = sorted[high] - sorted[low];
            return t >= 0.5 ? sorted[high] - difference * (1 - t) : sorted[low] + difference * t;
        }).ToArray();
    }

    /// <summary>
    /// Split rows about 60/20/20 into train, selection and report parts within each label (upstream
    /// <c>split_labels</c>). Every label needs at least five rows.
    /// </summary>
    public static int[][] SplitLabels(IReadOnlyList<int> labels, int seed)
    {
        var random = new Random(seed);
        var parts = new List<int>[] { [], [], [] };
        foreach (int label in labels.Distinct().Order())
        {
            int[] indices = Enumerable.Range(0, labels.Count).Where(i => labels[i] == label).ToArray();
            if (indices.Length < 5) throw new ArgumentException("Each registered label needs at least five distinct examples.");
            random.Shuffle(indices);
            int train = Math.Max(1, (int)(indices.Length * .6)), stop = Math.Max(1, (int)(indices.Length * .2));
            parts[0].AddRange(indices[..train]);
            parts[1].AddRange(indices[train..(train + stop)]);
            parts[2].AddRange(indices[(train + stop)..]);
        }
        return parts.Select(part => part.ToArray()).ToArray();
    }

    /// <summary>Split like <see cref="SplitLabels"/> but keep every row of a group in one part.</summary>
    public static int[][] SplitGroups(IReadOnlyList<int> labels, IReadOnlyList<string> groups, int seed)
    {
        string[] unique = groups.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
        var index = unique.Select((group, i) => (group, i)).ToDictionary(item => item.group, item => item.i, StringComparer.Ordinal);
        var groupLabels = new int[unique.Length];
        Array.Fill(groupLabels, -1);
        for (int row = 0; row < labels.Count; row++)
        {
            ref int label = ref groupLabels[index[groups[row]]];
            if (label >= 0 && label != labels[row]) throw new ArgumentException("Each example group must have one label.");
            label = labels[row];
        }
        int[][] parts = SplitLabels(groupLabels, seed);
        var lookup = new int[unique.Length];
        for (int part = 0; part < parts.Length; part++) foreach (int group in parts[part]) lookup[group] = part;
        return Enumerable.Range(0, 3).Select(part =>
            Enumerable.Range(0, labels.Count).Where(row => lookup[index[groups[row]]] == part).ToArray()).ToArray();
    }
}
