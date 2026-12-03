using System.Numerics.Tensors;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>
/// Upstream's regression heads (<c>venn/heads/regression.py</c>): closed-form ridge with repeated, label-stratified
/// cross-validation, RBF kernel ridge, extra text inputs and the 80% residual-quantile interval.
/// </summary>
/// <remarks>
/// Ridge systems are solved by Cholesky in whichever of the feature or row space is smaller; this equals upstream's
/// SVD form. Fold Gram matrices are the training Gram minus the fold's, so each row is accumulated about four times
/// rather than once per fold.
/// </remarks>
internal static class RegressionMath
{
    public static readonly double[] Alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0];
    public static readonly double[] KernelAlphas = [0.01, 0.1, 1.0, 10.0];
    public static readonly double[] Gammas = [0.5, 1.0, 2.0, 4.0];
    public static readonly double[] InputScales = [0.03, 0.1, 0.3];
    public const double Level = 0.80;
    public const int MinCalibrationItems = 500;
    public const string FoldScheme = "label-stratified, seeded tiebreak, seed = repeat";
    public const string CoverageMethod = "quantiles from one seeded half, coverage on the other, both ways";
    private const int Block = 256;

    /// <summary>Rows sorted by target with a seeded random tiebreak.</summary>
    private static int[] StratifiedOrder(double[] target, int seed)
    {
        double[] tiebreak = new NumpyRandom((ulong)seed).NextDoubles(target.Length);
        int[] order = Enumerable.Range(0, target.Length).ToArray();
        Array.Sort(order, (a, b) => target[a] != target[b] ? target[a].CompareTo(target[b]) : tiebreak[a].CompareTo(tiebreak[b]));
        return order;
    }

    public static int[][] StratifiedFolds(double[] target, int k, int seed)
    {
        int[] order = StratifiedOrder(target, seed);
        return Enumerable.Range(0, k).Select(i => order.Where((_, position) => position % k == i).Order().ToArray()).ToArray();
    }

    /// <summary>60/20/20 by target: sorted rows dealt 3:1:1.</summary>
    public static int[][] DefaultSplit(double[] target, int seed)
    {
        int[] order = StratifiedOrder(target, seed);
        return [order.Where((_, i) => i % 5 < 3).Order().ToArray(), order.Where((_, i) => i % 5 == 3).Order().ToArray(),
            order.Where((_, i) => i % 5 == 4).Order().ToArray()];
    }

    public static double Rmse(ReadOnlySpan<double> y, ReadOnlySpan<double> prediction)
    {
        double sum = 0;
        for (int i = 0; i < y.Length; i++) sum += (y[i] - prediction[i]) * (y[i] - prediction[i]);
        return Math.Sqrt(sum / y.Length);
    }

    /// <summary>Rank correlation with average ranks for ties; null when undefined.</summary>
    public static double? Spearman(double[] a, double[] b)
    {
        if (a.Length < 3) return null;
        double[] ra = Ranks(a), rb = Ranks(b);
        double ma = ra.Average(), mb = rb.Average(), cab = 0, caa = 0, cbb = 0;
        for (int i = 0; i < ra.Length; i++)
        {
            double da = ra[i] - ma, db = rb[i] - mb;
            cab += da * db;
            caa += da * da;
            cbb += db * db;
        }
        if (caa == 0 || cbb == 0) return null;
        int n = ra.Length - 1;
        return Math.Clamp(cab / n / Math.Sqrt(caa / n) / Math.Sqrt(cbb / n), -1, 1);
    }

    private static double[] Ranks(double[] values)
    {
        int[] order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
        var ranks = new double[values.Length];
        for (int start = 0; start < order.Length;)
        {
            int end = start + 1;
            while (end < order.Length && values[order[end]] == values[order[start]]) end++;
            double sum = 0;
            for (int i = start; i < end; i++) sum += i;
            for (int i = start; i < end; i++) ranks[order[i]] = sum / (end - start);
            start = end;
        }
        return ranks;
    }

    public static double?[] Wilson(int successes, int n, double z = 1.959963984540054)
    {
        if (n == 0) return [null, null];
        double p = (double)successes / n;
        double centre = (p + z * z / (2 * n)) / (1 + z * z / n);
        double half = z * Math.Sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / (1 + z * z / n);
        return [Math.Max(0.0, centre - half), Math.Min(1.0, centre + half)];
    }

    /// <summary>80% interval offsets from residual quantiles and their coverage by a seeded two-half swap.</summary>
    public static (double[] Offsets, double? Coverage, double?[] CoverageInterval) Interval(double[] residuals, int seed)
    {
        double low = (1 - Level) / 2, high = 1 - (1 - Level) / 2;
        double[] offsets = Calibration.Quantiles(residuals, low, high);
        if (residuals.Length < 4) return (offsets, null, [null, null]);
        int[] half = new NumpyRandom((ulong)seed).Permutation(residuals.Length);
        int[] a = half[..(half.Length / 2)], b = half[(half.Length / 2)..];
        int hits = 0;
        foreach ((int[] fit, int[] test) in new[] { (a, b), (b, a) })
        {
            double[] bounds = Calibration.Quantiles(fit.Select(i => residuals[i]).ToArray(), low, high);
            hits += test.Count(i => residuals[i] >= bounds[0] && residuals[i] <= bounds[1]);
        }
        return (offsets, (double)hits / residuals.Length, Wilson(hits, residuals.Length));
    }

    public static string Checksum(double[] coef, double intercept)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendDoubles(hash, coef);
        AppendDoubles(hash, [intercept]);
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    public static readonly string[] HeadArrays = ["X", "dual", "coef", "extra_mean", "extra_sd"];
    public static readonly string[] HeadScalars = ["form", "mu", "gamma", "intercept", "scale", "inputs", "offsets", "calibrated"];

    public static string ExtendedChecksum(IReadOnlyDictionary<string, double[]> arrays, JsonObject scalars)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (string key in HeadArrays)
            if (arrays.TryGetValue(key, out double[]? values)) AppendDoubles(hash, values);
        var selected = new JsonObject();
        foreach (string key in HeadScalars) selected[key] = scalars[key]?.DeepClone();
        hash.AppendData(Encoding.UTF8.GetBytes(PythonFormat.Dumps(selected)));
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    public static string RowHash(ReadOnlySpan<double> row)
        => Convert.ToHexString(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(row))).ToLowerInvariant();

    /// <summary>
    /// Widen float32 rows to float64 and divide each by <c>max(norm, 1e-12)</c>, bit-for-bit as NumPy's
    /// <c>np.linalg.norm(axis=1)</c> does, so row hashes match upstream's.
    /// </summary>
    public static Matrix NormalizeRows(IReadOnlyList<float[]> rows, int columns, string parameter)
    {
        var values = new double[rows.Count * columns];
        var squares = new double[columns];
        for (int i = 0; i < rows.Count; i++)
        {
            float[] state = rows[i] ?? throw new ArgumentException("States cannot be null.", parameter);
            if (state.Length != columns) throw new ArgumentException($"Rows must be single {columns}-dimensional vectors.", parameter);
            Span<double> row = values.AsSpan(i * columns, columns);
            for (int j = 0; j < columns; j++)
            {
                if (!float.IsFinite(state[j])) throw new ArgumentException("States must be finite.", parameter);
                row[j] = state[j];
                squares[j] = row[j] * row[j];
            }
            double norm = Math.Max(Math.Sqrt(0.0 + PairwiseSum(squares)), 1e-12);
            for (int j = 0; j < columns; j++) row[j] /= norm;
        }
        return new Matrix(values, rows.Count, columns);
    }

    // NumPy's pairwise_sum: eight running sums over blocks of at most 128, halving larger spans on multiples of eight.
    private static double PairwiseSum(ReadOnlySpan<double> values)
    {
        int n = values.Length;
        if (n < 8)
        {
            double sum = 0;
            foreach (double value in values) sum += value;
            return sum;
        }
        if (n > 128)
        {
            int half = n / 2;
            half -= half % 8;
            return PairwiseSum(values[..half]) + PairwiseSum(values[half..]);
        }
        double r0 = values[0], r1 = values[1], r2 = values[2], r3 = values[3], r4 = values[4], r5 = values[5], r6 = values[6], r7 = values[7];
        int i = 8;
        for (; i < n - n % 8; i += 8)
        {
            r0 += values[i]; r1 += values[i + 1]; r2 += values[i + 2]; r3 += values[i + 3];
            r4 += values[i + 4]; r5 += values[i + 5]; r6 += values[i + 6]; r7 += values[i + 7];
        }
        double result = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++) result += values[i];
        return result;
    }

    private static void AppendDoubles(IncrementalHash hash, double[] values)
    {
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Checksums assume little-endian float64.");
        hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
    }

    /// <summary>Extra numeric inputs from the state text: Python's <c>log(max(len(t.split()), 1))</c> and <c>log(max(len(t), 1))</c>.</summary>
    public static double[] InputFeatures(IReadOnlyList<string> texts, IReadOnlyList<string> names)
    {
        var features = new double[texts.Count * names.Count];
        for (int row = 0; row < texts.Count; row++)
            for (int column = 0; column < names.Count; column++)
                features[row * names.Count + column] = names[column] switch
                {
                    "log_words" => Math.Log(Math.Max(Words(texts[row]), 1)),
                    "log_chars" => Math.Log(Math.Max(CodePoints(texts[row]), 1)),
                    _ => throw new ArgumentException($"Unknown input '{names[column]}'."),
                };
        return features;
    }

    private static int Words(string text)
    {
        int count = 0;
        bool inWord = false;
        foreach (char c in text)
        {
            bool space = char.IsWhiteSpace(c) || c is >= '\x1c' and <= '\x1f';
            if (!space && !inWord) count++;
            inWord = !space;
        }
        return count;
    }

    private static int CodePoints(string text)
    {
        int count = 0;
        for (int i = 0; i < text.Length; i++, count++)
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1])) i++;
        return count;
    }

    /// <summary>A dense row-major matrix.</summary>
    public sealed class Matrix(double[] values, int rows, int columns)
    {
        public double[] Values { get; } = values;
        public int Rows { get; } = rows;
        public int Columns { get; } = columns;
        public Span<double> Row(int row) => Values.AsSpan(row * Columns, Columns);

        public Matrix Select(IReadOnlyList<int> rows)
        {
            var values = new double[rows.Count * Columns];
            for (int i = 0; i < rows.Count; i++) Row(rows[i]).CopyTo(values.AsSpan(i * Columns, Columns));
            return new Matrix(values, rows.Count, Columns);
        }
    }

    /// <summary>The head's inputs: the vector plus standardized extra inputs times <paramref name="scale"/>.</summary>
    public static Matrix Design(Matrix vectors, Matrix? extra, double[]? mean, double[]? sd, double scale)
    {
        if (extra is null) return vectors;
        int columns = vectors.Columns + extra.Columns;
        var values = new double[vectors.Rows * columns];
        for (int row = 0; row < vectors.Rows; row++)
        {
            vectors.Row(row).CopyTo(values.AsSpan(row * columns));
            for (int j = 0; j < extra.Columns; j++)
                values[row * columns + vectors.Columns + j] = scale * ((extra.Values[row * extra.Columns + j] - mean![j]) / sd![j]);
        }
        return new Matrix(values, vectors.Rows, columns);
    }

    /// <summary>Column means and population standard deviations plus 1e-9.</summary>
    public static (double[] Mean, double[] Sd) Standardization(Matrix extra)
    {
        var mean = new double[extra.Columns];
        var sd = new double[extra.Columns];
        for (int j = 0; j < extra.Columns; j++)
        {
            double sum = 0;
            for (int i = 0; i < extra.Rows; i++) sum += extra.Values[i * extra.Columns + j];
            mean[j] = sum / extra.Rows;
            double squares = 0;
            for (int i = 0; i < extra.Rows; i++)
            {
                double d = extra.Values[i * extra.Columns + j] - mean[j];
                squares += d * d;
            }
            sd[j] = Math.Sqrt(squares / extra.Rows) + 1e-9;
        }
        return (mean, sd);
    }

    /// <summary>Uncentered sufficient statistics: lower triangle of XᵀX, Xᵀ1, Xᵀy and Σy.</summary>
    private sealed class Moments
    {
        public required double[] Gram { get; init; }
        public required double[] Sum { get; init; }
        public required double[] Cross { get; init; }
        public double Target { get; init; }
        public int Count { get; init; }
    }

    private static Moments Accumulate(Matrix x, double[] y, IReadOnlyList<int> rows, bool parallel)
    {
        int p = x.Columns;
        var gram = new double[p * p];
        var sum = new double[p];
        var cross = new double[p];
        double target = 0;
        var block = new double[p * Block];
        for (int start = 0; start < rows.Count; start += Block)
        {
            int count = Math.Min(Block, rows.Count - start);
            for (int r = 0; r < count; r++)
            {
                int row = rows[start + r];
                Span<double> values = x.Row(row);
                for (int j = 0; j < p; j++) block[j * Block + r] = values[j];
                TensorPrimitives.Add(sum, values, sum);
                TensorPrimitives.MultiplyAdd(values, y[row], cross, cross);
                target += y[row];
            }
            void Accumulate(int i)
            {
                ReadOnlySpan<double> column = block.AsSpan(i * Block, count);
                Span<double> destination = gram.AsSpan(i * p, i + 1);
                for (int j = 0; j <= i; j++) destination[j] += TensorPrimitives.Dot(column, block.AsSpan(j * Block, count));
            }
            if (parallel) Parallel.For(0, p, Accumulate);
            else for (int i = 0; i < p; i++) Accumulate(i);
        }
        return new Moments { Gram = gram, Sum = sum, Cross = cross, Target = target, Count = rows.Count };
    }

    /// <summary>
    /// Ridge with an unpenalized intercept on <paramref name="rows"/>; returns one (coef, intercept) per alpha.
    /// <paramref name="total"/> may supply the moments of a superset of rows whose remainder is <paramref name="excluded"/>.
    /// </summary>
    private static (double[] Coef, double Intercept)[] FitRidge(Matrix x, double[] y, int[] rows, double[] alphas,
        Func<Moments>? total = null, int[]? excluded = null, bool parallel = false)
    {
        int p = x.Columns, n = rows.Length;
        var results = new (double[], double)[alphas.Length];
        var mean = new double[p];
        double yMean;
        if (n >= p)
        {
            Moments moments;
            if (total is not null && excluded is not null)
            {
                Moments all = total(), removed = Accumulate(x, y, excluded, parallel);
                moments = new Moments
                {
                    Gram = Subtract(all.Gram, removed.Gram),
                    Sum = Subtract(all.Sum, removed.Sum),
                    Cross = Subtract(all.Cross, removed.Cross),
                    Target = all.Target - removed.Target,
                    Count = all.Count - removed.Count,
                };
            }
            else moments = Accumulate(x, y, rows, parallel);
            TensorPrimitives.Divide(moments.Sum, n, mean);
            yMean = moments.Target / n;
            double[] gram = moments.Gram;
            for (int i = 0; i < p; i++)
                TensorPrimitives.MultiplyAdd(moments.Sum.AsSpan(0, i + 1), -moments.Sum[i] / n, gram.AsSpan(i * p, i + 1), gram.AsSpan(i * p, i + 1));
            var rhs = new double[p];
            TensorPrimitives.MultiplyAdd(moments.Sum, -moments.Target / n, moments.Cross, rhs);
            var work = new double[p * p];
            for (int a = 0; a < alphas.Length; a++)
            {
                double[] coef = SolveShifted(gram, p, alphas[a], rhs, work);
                results[a] = (coef, yMean - TensorPrimitives.Dot(mean, coef));
            }
            return results;
        }

        Matrix centered = x.Select(rows);
        foreach (int row in rows) TensorPrimitives.Add(mean, x.Row(row), mean);
        TensorPrimitives.Divide(mean, n, mean);
        yMean = 0;
        foreach (int row in rows) yMean += y[row];
        yMean /= n;
        var yc = new double[n];
        for (int i = 0; i < n; i++)
        {
            TensorPrimitives.Subtract(centered.Row(i), mean, centered.Row(i));
            yc[i] = y[rows[i]] - yMean;
        }
        var kernel = new double[n * n];
        void Kernel(int i)
        {
            for (int j = 0; j <= i; j++) kernel[i * n + j] = TensorPrimitives.Dot(centered.Row(i), centered.Row(j));
        }
        if (parallel) Parallel.For(0, n, Kernel);
        else for (int i = 0; i < n; i++) Kernel(i);
        var buffer = new double[n * n];
        for (int a = 0; a < alphas.Length; a++)
        {
            double[] dual = SolveShifted(kernel, n, alphas[a], yc, buffer);
            var coef = new double[p];
            for (int i = 0; i < n; i++) TensorPrimitives.MultiplyAdd(centered.Row(i), dual[i], coef, coef);
            results[a] = (coef, yMean - TensorPrimitives.Dot(mean, coef));
        }
        return results;
    }

    private static double[] Subtract(double[] left, double[] right)
    {
        var result = new double[left.Length];
        TensorPrimitives.Subtract(left, right, result);
        return result;
    }

    /// <summary>Solve (A + alpha I) x = b for symmetric positive semi-definite A given by its lower triangle.</summary>
    private static double[] SolveShifted(double[] lower, int m, double alpha, ReadOnlySpan<double> rhs, double[] work)
    {
        for (int i = 0; i < m; i++)
        {
            lower.AsSpan(i * m, i + 1).CopyTo(work.AsSpan(i * m));
            work[i * m + i] += alpha;
        }
        Cholesky(work, m);
        double[] x = rhs.ToArray();
        for (int i = 0; i < m; i++) x[i] = (x[i] - TensorPrimitives.Dot(work.AsSpan(i * m, i), x.AsSpan(0, i))) / work[i * m + i];
        for (int i = m - 1; i >= 0; i--)
        {
            x[i] /= work[i * m + i];
            TensorPrimitives.MultiplyAdd(work.AsSpan(i * m, i), -x[i], x.AsSpan(0, i), x.AsSpan(0, i));
        }
        return x;
    }

    private static void Cholesky(double[] a, int m)
    {
        for (int i = 0; i < m; i++)
        {
            Span<double> row = a.AsSpan(i * m, i + 1);
            for (int j = 0; j <= i; j++)
            {
                double value = row[j] - TensorPrimitives.Dot(row[..j], a.AsSpan(j * m, j));
                if (i == j)
                {
                    if (!(value > 0)) throw new ArgumentException("The ridge system is not positive definite; use a larger alpha.");
                    row[j] = Math.Sqrt(value);
                }
                else row[j] = value / a[j * m + j];
            }
        }
    }

    private static double[] Predict(Matrix x, IReadOnlyList<int> rows, double[] coef, double intercept)
    {
        var result = new double[rows.Count];
        for (int i = 0; i < result.Length; i++) result[i] = TensorPrimitives.Dot(x.Row(rows[i]), coef) + intercept;
        return result;
    }

    public static (double[] Coef, double Intercept) Ridge(Matrix x, double[] y, double alpha)
        => FitRidge(x, y, Enumerable.Range(0, x.Rows).ToArray(), [alpha], parallel: true)[0];

    /// <summary>Mean over repeats of out-of-fold RMSE per alpha; returns the best alpha, the table and its mean out-of-fold predictions.</summary>
    public static (double Alpha, double[] Table, double[] OutOfFold) ChooseAlpha(Matrix x, double[] y, int folds, int repeats, double[] alphas)
    {
        int n = y.Length;
        var oof = new double[alphas.Length][][];
        for (int a = 0; a < alphas.Length; a++) oof[a] = Enumerable.Range(0, repeats).Select(_ => new double[n]).ToArray();
        int[][][] plan = Enumerable.Range(0, repeats).Select(repeat => StratifiedFolds(y, folds, repeat)).ToArray();
        int[] all = Enumerable.Range(0, n).ToArray();
        var total = new Lazy<Moments>(() => Accumulate(x, y, all, parallel: true), LazyThreadSafetyMode.ExecutionAndPublication);
        Parallel.For(0, repeats * folds, task =>
        {
            int repeat = task / folds;
            int[] fold = plan[repeat][task % folds];
            int[] train = all.Except(fold).ToArray();
            (double[] Coef, double Intercept)[] heads = FitRidge(x, y, train, alphas, () => total.Value, fold);
            for (int a = 0; a < alphas.Length; a++)
            {
                double[] predictions = Predict(x, fold, heads[a].Coef, heads[a].Intercept);
                for (int i = 0; i < fold.Length; i++) oof[a][repeat][fold[i]] = predictions[i];
            }
        });
        double[] table = oof.Select(byRepeat => byRepeat.Average(predictions => Rmse(y, predictions))).ToArray();
        int best = Enumerable.Range(0, alphas.Length).MinBy(a => (table[a], alphas[a]));
        return (alphas[best], table, MeanOverRepeats(oof[best]));
    }

    private static double[] MeanOverRepeats(double[][] byRepeat)
    {
        var mean = new double[byRepeat[0].Length];
        foreach (double[] values in byRepeat) TensorPrimitives.Add(mean, values, mean);
        TensorPrimitives.Divide(mean, byRepeat.Length, mean);
        return mean;
    }

    /// <summary>A fitted ridge or kernel-ridge head over the design inputs.</summary>
    public sealed class Head
    {
        public required string Form { get; init; }
        public double[]? Coef { get; init; }
        public double? Intercept { get; init; }
        public Matrix? X { get; init; }
        public double[]? Dual { get; init; }
        public double? Mu { get; init; }
        public double? Gamma { get; init; }

        public double[] Predict(Matrix design)
        {
            var result = new double[design.Rows];
            if (Form == "kernel_ridge")
            {
                var row = new double[X!.Rows];
                for (int i = 0; i < design.Rows; i++)
                {
                    Rbf(design.Row(i), X, Gamma!.Value, row);
                    result[i] = TensorPrimitives.Dot(row, Dual) + Mu!.Value;
                }
            }
            else
                for (int i = 0; i < design.Rows; i++) result[i] = TensorPrimitives.Dot(design.Row(i), Coef) + Intercept!.Value;
            return result;
        }
    }

    private static void Rbf(ReadOnlySpan<double> a, Matrix b, double gamma, Span<double> destination)
    {
        double aa = TensorPrimitives.Dot(a, a);
        for (int j = 0; j < b.Rows; j++)
        {
            ReadOnlySpan<double> row = b.Row(j);
            destination[j] = Math.Exp(-gamma * Math.Max(aa + TensorPrimitives.Dot(row, row) - 2 * TensorPrimitives.Dot(a, row), 0));
        }
    }

    /// <summary>Squared distances between every pair of rows, lower triangle, clamped at zero.</summary>
    private static double[] SquaredDistances(Matrix x, bool parallel)
    {
        int n = x.Rows;
        var norms = new double[n];
        for (int i = 0; i < n; i++) norms[i] = TensorPrimitives.Dot(x.Row(i), x.Row(i));
        var distances = new double[n * n];
        void Row(int i)
        {
            for (int j = 0; j <= i; j++)
                distances[i * n + j] = Math.Max(norms[i] + norms[j] - 2 * TensorPrimitives.Dot(x.Row(i), x.Row(j)), 0);
        }
        if (parallel) Parallel.For(0, n, Row);
        else for (int i = 0; i < n; i++) Row(i);
        return distances;
    }

    private static Head[] FitKernel(Matrix x, double[] y, double[] alphas, double gamma, double[] distances)
    {
        int n = x.Rows;
        double mu = y.Average();
        var centered = new double[n];
        for (int i = 0; i < n; i++) centered[i] = y[i] - mu;
        var kernel = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++) kernel[i * n + j] = Math.Exp(-gamma * distances[i * n + j]);
        var work = new double[n * n];
        return alphas.Select(alpha => new Head
        {
            Form = "kernel_ridge",
            X = x,
            Dual = SolveShifted(kernel, n, alpha, centered, work),
            Mu = mu,
            Gamma = gamma,
        }).ToArray();
    }

    private static Head[] Fit(string form, Matrix x, double[] y, double[] alphas, double? gamma, double[]? distances, bool parallel)
    {
        if (form == "kernel_ridge") return FitKernel(x, y, alphas, gamma!.Value, distances ?? SquaredDistances(x, parallel));
        return FitRidge(x, y, Enumerable.Range(0, x.Rows).ToArray(), alphas, parallel: parallel)
            .Select(head => new Head { Form = form, Coef = head.Coef, Intercept = head.Intercept }).ToArray();
    }

    public static Head FitFinal(string form, Matrix x, double[] y, double alpha, double? gamma)
        => Fit(form, x, y, [alpha], gamma, null, parallel: true)[0];

    /// <summary>Joint choice of (input scale, alpha, gamma) by mean out-of-fold RMSE over repeats.</summary>
    public static ((double? Scale, double Alpha, double? Gamma) Best, ((double? Scale, double Alpha, double? Gamma) Key, double Rmse)[] Table, double[] OutOfFold)
        ChooseExtended(Matrix vectors, Matrix? extra, double[] y, string form, int folds, int repeats, double[]? alphas)
    {
        double[] alphaGrid = alphas ?? (form == "kernel_ridge" ? KernelAlphas : Alphas);
        double?[] gammas = form == "kernel_ridge" ? Gammas.Select(g => (double?)g).ToArray() : [null];
        double?[] scales = extra is not null ? InputScales.Select(s => (double?)s).ToArray() : [null];
        var keys = new List<(double?, double, double?)>();
        foreach (double? s in scales)
            foreach (double a in alphaGrid)
                foreach (double? g in gammas) keys.Add((s, a, g));
        int n = y.Length;
        var oof = keys.ToDictionary(key => key, _ => Enumerable.Range(0, repeats).Select(_ => new double[n]).ToArray());
        int[][][] plan = Enumerable.Range(0, repeats).Select(repeat => StratifiedFolds(y, folds, repeat)).ToArray();
        int[] all = Enumerable.Range(0, n).ToArray();
        Parallel.For(0, repeats * folds, task =>
        {
            int repeat = task / folds;
            int[] fold = plan[repeat][task % folds];
            int[] train = all.Except(fold).ToArray();
            double[] yTrain = train.Select(i => y[i]).ToArray();
            Matrix? extraTrain = extra?.Select(train), extraFold = extra?.Select(fold);
            (double[] Mean, double[] Sd)? stats = extraTrain is null ? null : Standardization(extraTrain);
            Matrix vectorTrain = vectors.Select(train), vectorFold = vectors.Select(fold);
            foreach (double? s in scales)
            {
                Matrix xTrain = Design(vectorTrain, extraTrain, stats?.Mean, stats?.Sd, s ?? 0);
                Matrix xFold = Design(vectorFold, extraFold, stats?.Mean, stats?.Sd, s ?? 0);
                double[]? distances = form == "kernel_ridge" ? SquaredDistances(xTrain, parallel: false) : null;
                foreach (double? g in gammas)
                {
                    Head[] heads = Fit(form, xTrain, yTrain, alphaGrid, g, distances, parallel: false);
                    for (int a = 0; a < alphaGrid.Length; a++)
                    {
                        double[] predictions = heads[a].Predict(xFold);
                        double[] target = oof[(s, alphaGrid[a], g)][repeat];
                        for (int i = 0; i < fold.Length; i++) target[fold[i]] = predictions[i];
                    }
                }
            }
        });
        var table = keys.Select(key => (key, oof[key].Average(predictions => Rmse(y, predictions)))).ToArray();
        var best = table.MinBy(item => (item.Item2, item.key.Item1 ?? 0, item.key.Item2, item.key.Item3 ?? 0)).key;
        return (best, table, MeanOverRepeats(oof[best]));
    }
}
