using System.Diagnostics;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Port of upstream <c>heads.family.fit_family</c> and its episode sampler.</summary>
/// <remarks>
/// Training runs in double precision with hand-derived gradients. Each batch is split into a fixed number of chunks
/// whose gradients are summed in order, so results are deterministic for a seed regardless of core count. Seeded
/// <see cref="Random"/> streams replace NumPy's and PyTorch's, so trained weights differ from upstream for the same
/// seed while following the same procedure.
/// </remarks>
internal static class FamilyTrainer
{
    public static readonly double[] WeightDecays = [0.001, 0.01, 0.1];
    private const int BatchSize = 128;

    internal sealed record Episodes(int[] Rows, int[][] Options, int[] Targets)
    {
        public int Count => Rows.Length;
    }

    internal sealed record Result(FamilyScorer Scorer, JsonObject Info, int[][] Parts);

    private sealed record Run(double[] Losses, double[][][] Logits, bool[][] K2Correct);

    /// <summary>
    /// Sample <paramref name="count"/> episodes from <paramref name="indices"/>: 2..classes options (or exactly
    /// <paramref name="k"/>), omitting the true class with probability 0.3 when at least three classes exist. The
    /// "none" target is the option count.
    /// </summary>
    public static Episodes Sample(int[] labels, int[] indices, int classes, int count, Random random, int? k = null)
    {
        int[] rows = new int[count];
        if (count > indices.Length)
            for (int i = 0; i < count; i++) rows[i] = indices[random.Next(indices.Length)];
        else
        {
            int[] shuffled = (int[])indices.Clone();
            random.Shuffle(shuffled);
            Array.Copy(shuffled, rows, count);
        }
        int maximum = k ?? classes;
        if (maximum < 2 || maximum > classes) throw new ArgumentException("Infeasible distinct-option count.");
        var options = new int[count][];
        var targets = new int[count];
        int[] others = new int[classes - 1];
        for (int i = 0; i < count; i++)
        {
            int size = k ?? random.Next(2, maximum + 1);
            int truth = labels[rows[i]];
            for (int c = 0, o = 0; c < classes; c++) if (c != truth) others[o++] = c;
            bool absent = classes >= 3 && random.NextDouble() < 0.3;
            if (absent && size == classes) size--;
            random.Shuffle(others);
            int[] selected = new int[size];
            int drawn = absent ? size : size - 1;
            Array.Copy(others, selected, drawn);
            if (!absent) selected[drawn] = truth;
            random.Shuffle(selected);
            options[i] = selected;
            targets[i] = absent ? size : Array.IndexOf(selected, truth);
        }
        return new Episodes(rows, options, targets);
    }

    /// <summary>Label-stratified folds: rows (or whole groups) sorted by label with a seeded tiebreak, dealt round robin.</summary>
    public static int[][] Folds(int[] labels, int k, int seed, string[]? groups)
    {
        var random = new Random(seed);
        if (groups is null)
        {
            double[] keys = labels.Select(_ => random.NextDouble()).ToArray();
            int[] order = Enumerable.Range(0, labels.Length).OrderBy(i => labels[i]).ThenBy(i => keys[i]).ToArray();
            return Enumerable.Range(0, k).Select(f => order.Where((_, i) => i % k == f).Order().ToArray()).ToArray();
        }
        string[] unique = groups.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
        var index = unique.Select((group, i) => (group, i)).ToDictionary(item => item.group, item => item.i, StringComparer.Ordinal);
        int[] first = unique.Select(group => labels[Array.FindIndex(groups, g => g == group)]).ToArray();
        double[] tiebreak = unique.Select(_ => random.NextDouble()).ToArray();
        int[] groupOrder = Enumerable.Range(0, unique.Length).OrderBy(g => first[g]).ThenBy(g => tiebreak[g]).ToArray();
        var fold = new int[unique.Length];
        for (int i = 0; i < groupOrder.Length; i++) fold[groupOrder[i]] = i % k;
        return Enumerable.Range(0, k).Select(f =>
            Enumerable.Range(0, labels.Length).Where(row => fold[index[groups[row]]] == f).ToArray()).ToArray();
    }

    /// <summary>
    /// Train on every train row with weight decay and epochs chosen by cross-validation, calibrate the temperature and
    /// report. <paramref name="classWeight"/> is recorded verbatim in the info.
    /// </summary>
    public static Result Fit(FamilyData data, int[] labels, double[] weights, int[][]? partitions, string[]? groups,
        int seed, int folds, int epochs, int patience, IReadOnlyList<double> weightDecays, JsonNode? classWeight)
    {
        var clock = Stopwatch.StartNew();
        int classes = data.Classes;
        int[][] parts = partitions ?? [Enumerable.Range(0, labels.Length).ToArray(), [], []];
        int[] train = parts[0], selection = parts[1], reportRows = parts[2];
        var trainCounts = new int[classes];
        foreach (int row in train) trainCounts[labels[row]]++;
        if (trainCounts.Min() < 2) throw new ArgumentException("Every label needs at least two train rows.");
        string[]? trainGroups = groups is null ? null : train.Select(row => groups[row]).ToArray();
        int k = trainGroups is null ? folds : Math.Min(folds, trainGroups.Distinct(StringComparer.Ordinal).Count());
        if (k < 2) throw new ArgumentException("Cross-validation needs at least two folds.");
        int[][] foldRows = Folds(train.Select(row => labels[row]).ToArray(), k, seed, trainGroups)
            .Select(fold => fold.Select(i => train[i]).ToArray()).ToArray();
        var random = new Random(seed);
        Episodes[] validation = foldRows.Select(rows => Sample(labels, rows, classes, rows.Length, random)).ToArray();
        Episodes[] k2 = foldRows.Select(rows => Sample(labels, rows, classes, rows.Length, random, 2)).ToArray();

        var tasks = weightDecays.SelectMany(wd => Enumerable.Range(0, k).Select(i => (Decay: wd, Fold: i))).ToArray();
        var runs = new Run[tasks.Length];
        Parallel.For(0, tasks.Length, VectorMath.Parallelism, t =>
        {
            (double wd, int i) = tasks[t];
            int[] rows = train.Except(foldRows[i]).Order().ToArray();
            double[] validationWeights = validation[i].Rows.Select(row => weights[row]).ToArray();
            runs[t] = Train(data, labels, weights, rows, seed + i, wd, epochs, chunks: 1,
                validation[i], validationWeights, patience, k2[i]).Run!;
        });

        var curves = new double[weightDecays.Count][];
        double chosenDecay = 0, chosenLoss = double.PositiveInfinity;
        int chosenIndex = 0, chosenEpochs = 0;
        for (int d = 0; d < weightDecays.Count; d++)
        {
            curves[d] = new double[epochs];
            for (int i = 0; i < k; i++)
                for (int e = 0; e < epochs; e++) curves[d][e] += runs[d * k + i].Losses[e] / k;
            int best = 0;
            for (int e = 1; e < epochs; e++) if (curves[d][e] < curves[d][best]) best = e;
            double decay = weightDecays[d], loss = curves[d][best];
            if (loss < chosenLoss || (loss == chosenLoss && decay < chosenDecay))
                (chosenLoss, chosenDecay, chosenIndex, chosenEpochs) = (loss, decay, d, best + 1);
        }
        Run[] chosen = Enumerable.Range(0, k).Select(i => runs[chosenIndex * k + i]).ToArray();
        double[][] oofLogits = chosen.SelectMany(run => run.Logits[chosenEpochs - 1]).ToArray();
        int[] oofTargets = validation.SelectMany(v => v.Targets).ToArray();
        int[] oofRows = validation.SelectMany(v => v.Rows).ToArray();
        FamilyScorer scorer = Train(data, labels, weights, train, seed, chosenDecay, chosenEpochs,
            chunks: Math.Max(1, Math.Min(8, Environment.ProcessorCount))).Scorer;
        var constants = new FamilyScorer.Constants(classes);
        scorer.Prepare(data, constants);

        double temperature;
        string temperatureSource;
        if (selection.Length > 0)
        {
            Episodes episodes = Sample(labels, selection, classes, selection.Length, random);
            temperature = Calibration.FitTemperature(Predict(data, scorer, constants, episodes), episodes.Targets);
            temperatureSource = "selection slice";
        }
        else
        {
            temperature = Calibration.FitTemperature(oofLogits, oofTargets);
            temperatureSource = "out-of-fold logits";
        }
        double[][] cvProbabilities = Calibration.Probabilities(oofLogits, temperature);
        (double cvEce, double[] cvInterval) = Calibration.EceInterval(cvProbabilities, oofTargets, seed,
            groups is null ? null : oofRows.Select(row => groups[row]).ToArray());
        (_, bool[] cvCorrect) = Calibration.Outcomes(cvProbabilities, oofTargets);
        var losses = new JsonObject();
        for (int d = 0; d < weightDecays.Count; d++)
            losses[PythonFloat(weightDecays[d])] = new JsonArray(curves[d].Select(value => (JsonNode)value).ToArray());
        var info = new JsonObject
        {
            ["examples"] = labels.Length,
            ["split_counts"] = new JsonArray(parts.Select(part => (JsonNode)part.Length).ToArray()),
            ["temperature"] = temperature,
            ["temperature_source"] = temperatureSource,
            ["settings"] = new JsonObject
            {
                ["weight_decay"] = chosenDecay,
                ["epochs"] = chosenEpochs,
                ["chosen_by"] = $"{k}-fold cross-validation" + (groups is null ? "" : " grouped by group_id"),
            },
            ["cv_loss_by_weight_decay"] = losses,
            ["cv_accuracy"] = cvCorrect.Average(value => value ? 1.0 : 0.0),
            ["cv_ece"] = cvEce,
            ["cv_ece_ci95"] = new JsonArray(cvInterval[0], cvInterval[1]),
            ["class_weight"] = classWeight?.DeepClone(),
            ["epochs"] = chosenEpochs,
            ["early_stopped"] = false,
            ["scorer"] = scorer.ScorerName,
            ["seed"] = seed,
        };

        bool[] learned, baseline;
        if (reportRows.Length > 0)
        {
            Episodes report = Sample(labels, reportRows, classes, reportRows.Length, random);
            double[][] p = Calibration.Probabilities(Predict(data, scorer, constants, report), temperature);
            (double ece, double[] interval) = Calibration.EceInterval(p, report.Targets, seed,
                groups is null ? null : report.Rows.Select(row => groups[row]).ToArray());
            (_, bool[] correct) = Calibration.Outcomes(p, report.Targets);
            int required = Math.Max(0, 500 - reportRows.Length);
            info["report_accuracy"] = correct.Average(value => value ? 1.0 : 0.0);
            info["report_ece"] = ece;
            info["report_ece_ci95"] = new JsonArray(interval[0], interval[1]);
            info["calibrated"] = required == 0 && interval[1] <= .05;
            info["additional_report_items_needed"] = required;
            Episodes pairs = Sample(labels, reportRows, classes, reportRows.Length, random, 2);
            learned = Correct(Predict(data, scorer, constants, pairs), pairs.Targets);
            baseline = Correct(Predict(data, scorer, constants, pairs, baseline: true), pairs.Targets);
        }
        else
        {
            info["report_accuracy"] = null;
            info["report_ece"] = null;
            info["report_ece_ci95"] = null;
            info["calibrated"] = false;
            info["additional_report_items_needed"] = 500;
            learned = chosen.SelectMany(run => run.K2Correct[chosenEpochs - 1]).ToArray();
            baseline = k2.SelectMany(pairs => Correct(Predict(data, scorer, constants, pairs, baseline: true), pairs.Targets)).ToArray();
        }
        double[] difference = learned.Zip(baseline, (a, b) => (a ? 1.0 : 0.0) - (b ? 1.0 : 0.0)).ToArray();
        double[] draws = new double[500];
        for (int i = 0; i < draws.Length; i++)
        {
            double sum = 0;
            for (int j = 0; j < difference.Length; j++) sum += difference[random.Next(difference.Length)];
            draws[i] = sum / difference.Length;
        }
        double[] gain = Calibration.Quantiles(draws, .025, .975);
        info["k2_gain_ci95"] = new JsonArray(gain[0], gain[1]);
        info["k2_fallback"] = gain[0] <= 0;
        info["wall_seconds"] = clock.Elapsed.TotalSeconds;
        return new Result(scorer, info, parts);
    }

    /// <summary>Python's <c>str(float)</c> for the weight-decay keys upstream writes.</summary>
    private static string PythonFloat(double value) => PythonFormat.Float(value);

    private static bool[] Correct(double[][] logits, int[] targets)
    {
        var result = new bool[logits.Length];
        for (int row = 0; row < logits.Length; row++)
        {
            double[] values = logits[row];
            int best = 0;
            for (int i = 1; i < values.Length; i++) if (values[i] > values[best]) best = i;
            result[row] = best == targets[row];
        }
        return result;
    }

    /// <summary>Return logits for every episode, from the universal head alone when <paramref name="baseline"/> is set.</summary>
    public static double[][] Predict(FamilyData data, FamilyScorer scorer, FamilyScorer.Constants constants, Episodes episodes,
        bool baseline = false, bool parallel = true)
    {
        var result = new double[episodes.Count][];
        void Score(int start, int end)
        {
            var work = new FamilyScorer.Work(data.Classes, data.FieldCount, data.Universal.Hidden, !scorer.LowRank);
            for (int i = start; i < end; i++)
            {
                int k = episodes.Options[i].Length;
                scorer.Evaluate(data, constants, episodes.Rows[i], episodes.Options[i], -1, 0, null, work, baseline);
                result[i] = work.Logits.AsSpan(0, k + 1).ToArray();
            }
        }
        if (!parallel || episodes.Count < 256) Score(0, episodes.Count);
        else
        {
            int chunk = Math.Max(64, episodes.Count / (Environment.ProcessorCount * 4));
            Parallel.For(0, (episodes.Count + chunk - 1) / chunk, VectorMath.Parallelism,
                c => Score(c * chunk, Math.Min(episodes.Count, (c + 1) * chunk)));
        }
        return result;
    }

    private static (FamilyScorer Scorer, Run? Run) Train(FamilyData data, int[] labels, double[] weights, int[] rows, int seed,
        double weightDecay, int epochs, int chunks, Episodes? validation = null, double[]? validationWeights = null,
        int? patience = null, Episodes? k2 = null)
    {
        var scorer = new FamilyScorer(labels.Length, data.MultiField);
        scorer.Initialize(new Random(seed));
        var random = new Random(~seed);
        double[] first = new double[scorer.Count], second = new double[scorer.Count];
        var constants = new FamilyScorer.Constants(data.Classes);
        var gradients = Enumerable.Range(0, chunks).Select(_ => new FamilyScorer.Gradient(scorer.Count, data.Classes)).ToArray();
        var works = Enumerable.Range(0, chunks)
            .Select(_ => new FamilyScorer.Work(data.Classes, data.FieldCount, data.Universal.Hidden, !scorer.LowRank)).ToArray();
        var losses = new List<double>();
        var logits = new List<double[][]>();
        var k2Correct = new List<bool[]>();
        double best = double.PositiveInfinity;
        int bad = 0, step = 0;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            if (patience is int limit && bad >= limit)
            {
                losses.Add(losses[^1]);
                logits.Add(logits[^1]);
                k2Correct.Add(k2Correct[^1]);
                continue;
            }
            Episodes training = Sample(labels, rows, data.Classes, Math.Min(8192, Math.Max(2048, rows.Length * 2)), random);
            for (int offset = 0; offset < training.Count; offset += BatchSize)
            {
                int end = Math.Min(training.Count, offset + BatchSize), size = end - offset;
                scorer.Prepare(data, constants);
                double weightSum = 0;
                for (int i = offset; i < end; i++) weightSum += weights[training.Rows[i]];
                int perChunk = (size + chunks - 1) / chunks;
                void Accumulate(int c)
                {
                    FamilyScorer.Gradient gradient = gradients[c];
                    gradient.Clear();
                    for (int i = offset + c * perChunk; i < Math.Min(end, offset + (c + 1) * perChunk); i++)
                        scorer.Evaluate(data, constants, training.Rows[i], training.Options[i], training.Targets[i],
                            weights[training.Rows[i]], gradient, works[c]);
                }
                if (chunks == 1) Accumulate(0);
                else Parallel.For(0, chunks, VectorMath.Parallelism, Accumulate);
                for (int c = 1; c < chunks; c++) gradients[0].Add(gradients[c]);
                scorer.Finish(data, gradients[0]);
                VectorMath.AdamW(scorer.Parameters, gradients[0].Values, 1 / weightSum, first, second, ++step, 0.001, weightDecay);
            }
            if (validation is null) continue;
            scorer.Prepare(data, constants);
            double[][] output = Predict(data, scorer, constants, validation, parallel: chunks > 1);
            double total = 0, weightTotal = 0;
            for (int i = 0; i < output.Length; i++)
            {
                double[] values = output[i];
                double max = values.Max(), sum = 0;
                foreach (double value in values) sum += Math.Exp(value - max);
                total += (max + Math.Log(sum) - values[validation.Targets[i]]) * validationWeights![i];
                weightTotal += validationWeights[i];
            }
            losses.Add(total / weightTotal);
            logits.Add(output);
            if (k2 is not null) k2Correct.Add(Correct(Predict(data, scorer, constants, k2, parallel: chunks > 1), k2.Targets));
            if (losses[^1] < best - 1e-5) { best = losses[^1]; bad = 0; }
            else bad++;
        }
        return (scorer, validation is null ? null : new Run(losses.ToArray(), logits.ToArray(), k2Correct.ToArray()));
    }
}
