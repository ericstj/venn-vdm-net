using System.Text.Json.Nodes;
using VennNet;

namespace VennNet.Server;

internal static class VennSpaceEvaluator
{
    internal sealed record Result(JsonObject Metrics, JsonObject Predictions);

    internal static Result Evaluate(float[][] train, int[] trainLabels, int[] trainRows, float[][] test,
        int[] testLabels, int[] testRows, JsonObject protocol, ulong seed)
    {
        if (train.Length != trainLabels.Length || train.Length != trainRows.Length || test.Length != testLabels.Length || test.Length != testRows.Length)
            throw new ArgumentException("Dataset arrays must have matching row counts.");
        int[] labels = trainLabels.Intersect(testLabels).Distinct().Order().ToArray();
        if (labels.Length < 2) throw new ArgumentException("Benchmark needs at least two labels present in both splits.");
        var rng = new NumpyRandom(seed);
        var grouped = labels.ToDictionary(label => label, label => Enumerable.Range(0, trainLabels.Length).Where(i => trainLabels[i] == label).ToArray());
        JsonObject nearestSpec = protocol["nearest_reference"]!.AsObject();
        int refsPerLabel = nearestSpec["train_references_per_label"]!.GetValue<int>();
        int queriesPerLabel = nearestSpec["test_queries_per_label"]!.GetValue<int>();
        var referenceList = new List<int>();
        var queryList = new List<int>();
        foreach (int label in labels)
        {
            int[] trainPool = grouped[label];
            int[] testPool = Enumerable.Range(0, testLabels.Length).Where(i => testLabels[i] == label).ToArray();
            if (trainPool.Length < refsPerLabel || testPool.Length < queriesPerLabel)
                throw new ArgumentException($"Insufficient distinct rows for label {label}; do not borrow or resample.");
            referenceList.AddRange(rng.Choice(trainPool.Length, refsPerLabel).Select(index => trainPool[index]));
            queryList.AddRange(rng.Choice(testPool.Length, queriesPerLabel).Select(index => testPool[index]));
        }
        int[] referenceRows = referenceList.ToArray();
        int[] queryRows = queryList.ToArray();
        var predicted = new int[queryRows.Length];
        int[] targets = queryRows.Select(row => testLabels[row]).ToArray();
        var margins = new double[queryRows.Length];
        var labelScores = new double[labels.Length];
        var hitByLabel = new Dictionary<int, (int Hits, int Count)>();
        for (int query = 0; query < queryRows.Length; query++)
        {
            Array.Fill(labelScores, double.NegativeInfinity);
            for (int r = 0; r < referenceRows.Length; r++)
            {
                double score = VectorMath.Dot(test[queryRows[query]], train[referenceRows[r]]);
                int labelIndex = Array.BinarySearch(labels, trainLabels[referenceRows[r]]);
                if (score > labelScores[labelIndex]) labelScores[labelIndex] = score;
            }
            int best = 0, second = -1;
            for (int i = 1; i < labelScores.Length; i++)
            {
                if (labelScores[i] > labelScores[best]) { second = best; best = i; }
                else if (second < 0 || labelScores[i] > labelScores[second]) second = i;
            }
            predicted[query] = labels[best];
            margins[query] = labelScores[best] - labelScores[second];
            int actual = targets[query];
            (int hits, int count) = hitByLabel.GetValueOrDefault(actual);
            hitByLabel[actual] = (hits + (actual == predicted[query] ? 1 : 0), count + 1);
        }
        double nearestAccuracy = (double)predicted.Zip(targets).Count(pair => pair.First == pair.Second) / predicted.Length;
        double[] labelAccuracies = labels.Select(label => (double)hitByLabel[label].Hits / hitByLabel[label].Count).ToArray();
        double[] nearestDraws = BootstrapMeans(labelAccuracies, rng, nearestSpec["bootstrap_repeats"]!.GetValue<int>());
        var nearest = new JsonObject
        {
            ["accuracy"] = nearestAccuracy,
            ["ci95"] = Numbers(Quantiles(nearestDraws, 0.025, 0.975)),
            ["queries"] = queryRows.Length,
            ["references"] = referenceRows.Length,
            ["bootstrap_unit"] = "intent label",
        };

        JsonObject smallSpec = protocol["membership_small"]!.AsObject();
        int smallTrials = smallSpec["trials"]!.GetValue<int>();
        int inliers = smallSpec["inliers"]!.GetValue<int>();
        int outlier = smallSpec["outliers"]!.GetValue<int>();
        int[] eligibleSmall = labels.Where(label => grouped[label].Length >= inliers).ToArray();
        if (eligibleSmall.Length == 0) throw new ArgumentException("7+1 membership needs at least one label with seven distinct rows.");
        var smallTargets = new int[smallTrials];
        var smallPredictions = new int[smallTrials];
        var smallRows = new int[smallTrials][];
        for (int trial = 0; trial < smallTrials; trial++)
        {
            int label = eligibleSmall[rng.NextInt32(eligibleSmall.Length)];
            int other = labels.Where(value => value != label).ElementAt(rng.NextInt32(labels.Length - 1));
            int[] selected = rng.Choice(grouped[label].Length, inliers).Select(index => grouped[label][index])
                .Concat([grouped[other][rng.NextInt32(grouped[other].Length)]]).ToArray();
            int[] order = rng.Permutation(inliers + outlier);
            smallRows[trial] = order.Select(index => selected[index]).ToArray();
            smallTargets[trial] = Array.IndexOf(order, inliers);
            smallPredictions[trial] = GeometricDecisions.CentroidOutliers(smallRows[trial].Select(row => train[row]).ToArray()).Indices[0];
        }
        int smallCorrect = smallTargets.Zip(smallPredictions).Count(pair => pair.First == pair.Second);
        var small = new JsonObject
        {
            ["accuracy"] = (double)smallCorrect / smallTrials,
            ["trials"] = smallTrials,
            ["ci95"] = Numbers(Wilson(smallCorrect, smallTrials)),
        };

        JsonObject largeSpec = protocol["membership_large"]!.AsObject();
        int largeTrials = largeSpec["trials"]!.GetValue<int>();
        int largeInliers = largeSpec["inliers"]!.GetValue<int>();
        int largeOutliers = largeSpec["outliers"]!.GetValue<int>();
        int inlierLabels = largeSpec["inlier_labels"]!.GetValue<int>();
        var largeRows = new int[largeTrials][];
        var largeRecalls = new double[largeTrials];
        for (int trial = 0; trial < largeTrials; trial++)
        {
            int[] mixture = rng.Choice(labels.Length, inlierLabels).Select(index => labels[index]).ToArray();
            int[] inside = mixture.SelectMany(label => grouped[label]).ToArray();
            int[] outside = labels.Where(label => !mixture.Contains(label)).SelectMany(label => grouped[label]).ToArray();
            if (inside.Length < largeInliers || outside.Length < largeOutliers)
                throw new ArgumentException("190+10 membership needs enough distinct inlier and outlier rows.");
            int[] chosen = rng.Choice(inside.Length, largeInliers).Select(index => inside[index])
                .Concat(rng.Choice(outside.Length, largeOutliers).Select(index => outside[index])).ToArray();
            largeRows[trial] = chosen;
            int[] ranked = GeometricDecisions.KnnOutliers(chosen.Select(row => train[row]).ToArray(), largeOutliers, k: 5).Indices.ToArray();
            largeRecalls[trial] = (double)ranked.Count(index => index >= largeInliers) / largeOutliers;
        }
        double[] largeDraws = BootstrapMeans(largeRecalls, rng, largeSpec["bootstrap_repeats"]!.GetValue<int>());
        var large = new JsonObject
        {
            ["recall_at10"] = largeRecalls.Average(),
            ["trials"] = largeTrials,
            ["ci95"] = Numbers(Quantiles(largeDraws, 0.025, 0.975)),
        };
        var metrics = new JsonObject
        {
            ["nearest_reference"] = nearest,
            ["membership_7plus1"] = small,
            ["membership_190plus10"] = large,
        };
        var raw = new JsonObject
        {
            ["reference_rows"] = Integers(referenceRows.Select(row => trainRows[row])),
            ["query_rows"] = Integers(queryRows.Select(row => testRows[row])),
            ["nearest_predictions"] = Integers(predicted),
            ["nearest_targets"] = Integers(targets),
            ["nearest_margins"] = Numbers(margins),
            ["small_rows"] = Matrix(smallRows.Select(rows => rows.Select(row => trainRows[row]).ToArray()).ToArray()),
            ["small_predictions"] = Integers(smallPredictions),
            ["small_targets"] = Integers(smallTargets),
            ["large_rows"] = Matrix(largeRows.Select(rows => rows.Select(row => trainRows[row]).ToArray()).ToArray()),
            ["large_recalls"] = Numbers(largeRecalls),
        };
        return new Result(metrics, raw);
    }

    internal static (JsonObject Metrics, JsonObject Predictions) Shift(float[][] vectors, int[] targets, int[] sourceRows, JsonObject protocol, ulong seed)
    {
        if (vectors.Length != targets.Length || vectors.Length != sourceRows.Length)
            throw new ArgumentException("Shift arrays must have matching row counts.");
        JsonObject spec = protocol["population_shift"]!.AsObject();
        int[] eligible = targets.Distinct().Order().Where(label => targets.Count(value => value == label) >= 25).ToArray();
        if (eligible.Length < 10) throw new ArgumentException("Shift test needs ten labels with 25 distinct rows.");
        int trials = spec["trials_per_condition"]!.GetValue<int>();
        double alpha = spec["alpha"]!.GetValue<double>();
        int permutations = spec["permutations"]!.GetValue<int>();
        int populationSize = spec["population_size"]!.GetValue<int>();
        int labelCount = spec["labels"]!.GetValue<int>();
        int[] nullCounts = spec["null_counts"]!.AsArray().Select(value => value!.GetValue<int>()).ToArray();
        int[] changedCounts = spec["shift_counts"]!.AsArray().Select(value => value!.GetValue<int>()).ToArray();
        if (nullCounts.Sum() != populationSize || changedCounts.Sum() != populationSize || nullCounts.Length != labelCount || changedCounts.Length != labelCount)
            throw new InvalidDataException("Population-shift sample counts do not match the frozen protocol.");
        var random = new NumpyRandom(seed);
        var pValues = new Dictionary<string, double[]>();
        var rowSamples = new Dictionary<string, int[][][]>();
        foreach (string condition in new[] { "null", "shifted" })
        {
            int[] counts = condition == "null" ? nullCounts : changedCounts;
            var p = new double[trials];
            var samples = new int[trials][][];
            for (int trial = 0; trial < trials; trial++)
            {
                int[] mix = random.Choice(eligible.Length, labelCount).Select(index => eligible[index]).ToArray();
                var left = new List<int>(populationSize);
                var right = new List<int>(populationSize);
                for (int i = 0; i < mix.Length; i++)
                {
                    int[] pool = Enumerable.Range(0, targets.Length).Where(row => targets[row] == mix[i]).ToArray();
                    int[] selected = random.Choice(pool.Length, nullCounts[i] + counts[i]).Select(index => pool[index]).ToArray();
                    left.AddRange(selected.Take(nullCounts[i]));
                    right.AddRange(selected.Skip(nullCounts[i]));
                }
                if (left.Intersect(right).Any()) throw new InvalidOperationException("Population overlap.");
                PopulationShiftResult result = PopulationShift.Test(left.Select(row => vectors[row]).ToArray(),
                    right.Select(row => vectors[row]).ToArray(), spec["bandwidth"]!.GetValue<double>(), permutations,
                    seed + (ulong)trial, alpha);
                p[trial] = result.PValue;
                samples[trial] = [left.ToArray(), right.ToArray()];
            }
            pValues[condition] = p;
            rowSamples[condition] = samples;
        }
        var summaries = new JsonObject();
        foreach ((string condition, double[] pValuesForCondition) in pValues)
        {
            int rejected = pValuesForCondition.Count(value => value <= alpha);
            summaries[condition] = new JsonObject
            {
                ["rejection_rate"] = (double)rejected / pValuesForCondition.Length,
                ["ci95"] = Numbers(Wilson(rejected, pValuesForCondition.Length)),
                ["trials"] = pValuesForCondition.Length,
            };
        }
        var raw = new JsonObject
        {
            ["shift_null_pvalues"] = Numbers(pValues["null"]),
            ["shift_shifted_pvalues"] = Numbers(pValues["shifted"]),
            ["shift_null_rows"] = Matrix3(MapRows(rowSamples["null"], sourceRows)),
            ["shift_shifted_rows"] = Matrix3(MapRows(rowSamples["shifted"], sourceRows)),
        };
        return (summaries, raw);
    }

    internal static double[] Wilson(int successes, int count)
    {
        if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count));
        const double z = 1.959963984540054;
        double p = (double)successes / count, scale = 1 + z * z / count;
        double center = (p + z * z / (2 * count)) / scale;
        double radius = z * Math.Sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / scale;
        return [Math.Max(0, center - radius), Math.Min(1, center + radius)];
    }

    private static double[] BootstrapMeans(double[] values, NumpyRandom random, int repeats)
    {
        var means = new double[repeats];
        for (int repeat = 0; repeat < repeats; repeat++)
        {
            double sum = 0;
            for (int i = 0; i < values.Length; i++) sum += values[random.NextInt32(values.Length)];
            means[repeat] = sum / values.Length;
        }
        return means;
    }

    private static double[] Quantiles(double[] source, params double[] quantiles)
    {
        double[] sorted = (double[])source.Clone();
        Array.Sort(sorted);
        return quantiles.Select(q =>
        {
            double position = q * (sorted.Length - 1);
            int lower = (int)Math.Floor(position), upper = Math.Min(lower + 1, sorted.Length - 1);
            return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
        }).ToArray();
    }

    private static JsonArray Integers(IEnumerable<int> values) => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());
    private static JsonArray Numbers(IEnumerable<double> values) => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());
    private static int[][][] MapRows(int[][][] samples, int[] sourceRows)
        => samples.Select(population => population.Select(rows => rows.Select(row => sourceRows[row]).ToArray()).ToArray()).ToArray();
    private static JsonArray Matrix(int[][] values) => new(values.Select(value => (JsonNode?)Integers(value)).ToArray());
    private static JsonArray Matrix3(int[][][] values) => new(values.Select(value => (JsonNode?)Matrix(value)).ToArray());
}
