using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;

namespace VennNet;

internal static class LinearFamilyTrainer
{
    private static readonly double[] Cs = [0.01, 0.1, 1, 10, 100];

    internal sealed record Result(LinearChoiceHead Head, JsonObject Report, int[][] Parts, string[] Hashes);

    internal static Result Fit(IReadOnlyList<VennOption> options, IReadOnlyList<FamilyExample> examples, LinearFamilyOptions settings)
    {
        var clock = Stopwatch.StartNew();
        if (examples.Count is < 10 or > 100000) throw new ArgumentException("Register 10..100000 distinct labeled examples.");
        if (options.Count is < 2 or > 256) throw new ArgumentException("Provide 2..256 labeled option vectors.");
        if (settings.Folds is < 2 or > 20) throw new ArgumentOutOfRangeException(nameof(settings), "Use 2..20 folds.");
        string[] labels = options.Select(option => option?.Label ?? throw new ArgumentException("Options cannot be null.")).ToArray();
        if (labels.Any(string.IsNullOrEmpty) || labels.Contains("none") || labels.Distinct(StringComparer.Ordinal).Count() != labels.Length)
            throw new ArgumentException("Option labels must be distinct, nonempty and cannot be 'none'.");
        foreach (VennOption option in options) VectorMath.ValidateAndCopy(option.Vector, VennModel.Dimensions, nameof(options));
        var lookup = labels.Select((label, i) => (label, i)).ToDictionary(item => item.label, item => item.i, StringComparer.Ordinal);
        var vectors = new float[examples.Count][];
        var targets = new int[examples.Count];
        var hashes = new string[examples.Count];
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < examples.Count; i++)
        {
            FamilyExample example = examples[i] ?? throw new ArgumentException("Examples cannot be null.");
            if (example.HasFields || example.Vectors.Count != 1) throw new ArgumentException("Linear families take single-vector states.");
            if (!lookup.TryGetValue(example.Label ?? "", out targets[i])) throw new ArgumentException($"Example label '{example.Label}' is not an option.");
            vectors[i] = new float[VennModel.Dimensions];
            VectorMath.ValidateAndNormalize(example.Vectors[0], vectors[i], VennModel.Dimensions, nameof(examples));
            hashes[i] = ResidualChoiceFamily.Hash([vectors[i]]);
            if (!seen.Add(hashes[i])) throw new ArgumentException("Repeated states cannot inflate registration size.");
        }
        if (Enumerable.Range(0, labels.Length).Any(label => targets.Count(target => target == label) < 5))
            throw new ArgumentException("Each option label needs at least five distinct examples.");
        string[]? groups = null;
        if (examples.Any(example => example.GroupId is not null))
        {
            if (examples.Any(example => example.GroupId is null)) throw new ArgumentException("Provide a group id for every grouped example.");
            groups = examples.Select(example => example.GroupId!).ToArray();
        }
        int[][] parts = settings.Train is null && settings.Selection is null && settings.Report is null
            ? [Enumerable.Range(0, examples.Count).ToArray(), [], []]
            : [settings.Train?.ToArray() ?? [], settings.Selection?.ToArray() ?? [], settings.Report?.ToArray() ?? []];
        int[] together = parts.SelectMany(part => part).ToArray();
        if (together.Any(row => (uint)row >= (uint)examples.Count)) throw new ArgumentException("Split indices are out of range.");
        if (together.Distinct().Count() != together.Length) throw new ArgumentException("Split slices must not share rows.");
        if (groups is not null && parts.Select(part => part.Select(row => groups[row]).Distinct(StringComparer.Ordinal)).SelectMany(g => g)
            .GroupBy(g => g, StringComparer.Ordinal).Any(g => g.Count() > 1))
            throw new ArgumentException("A group may not span split slices.");
        double[] weights = new double[examples.Count];
        JsonNode? classWeight = null;
        if (settings.BalancedClassWeights && settings.ClassWeights is not null) throw new ArgumentException("Use balanced or explicit class weights, not both.");
        if (settings.BalancedClassWeights)
        {
            int[] counts = labels.Select((_, label) => targets.Count(target => target == label)).ToArray();
            for (int i = 0; i < weights.Length; i++) weights[i] = (double)targets.Length / (labels.Length * counts[targets[i]]);
            classWeight = "balanced";
        }
        else if (settings.ClassWeights is { } explicitWeights)
        {
            double[] byClass = Enumerable.Repeat(1.0, labels.Length).ToArray();
            var node = new JsonObject();
            foreach ((string label, double weight) in explicitWeights)
            {
                if (!lookup.TryGetValue(label, out int index) || !double.IsFinite(weight) || weight <= 0)
                    throw new ArgumentException("Class weights need known labels and positive weights.");
                byClass[index] = weight;
                node[label] = weight;
            }
            for (int i = 0; i < weights.Length; i++) weights[i] = byClass[targets[i]];
            classWeight = node;
        }
        else Array.Fill(weights, 1);

        int[] train = parts[0], selection = parts[1], reportRows = parts[2];
        if (Enumerable.Range(0, labels.Length).Any(label => train.Count(row => targets[row] == label) < 2))
            throw new ArgumentException("Every label needs at least two train rows.");
        string[]? trainGroups = groups is null ? null : train.Select(row => groups[row]).ToArray();
        int k = trainGroups is null ? settings.Folds : Math.Min(settings.Folds, trainGroups.Distinct(StringComparer.Ordinal).Count());
        if (k < 2) throw new ArgumentException("Cross-validation needs at least two folds.");
        int[][] folds = FamilyTrainer.Folds(train.Select(row => targets[row]).ToArray(), k, settings.Seed, trainGroups);
        var oof = Cs.Select(_ => new double[train.Length][]).ToArray();
        for (int f = 0; f < k; f++)
        {
            if (folds[f].Length == 0) continue;
            var heldOut = folds[f].ToHashSet();
            int[] fitting = Enumerable.Range(0, train.Length).Where(i => !heldOut.Contains(i)).Select(i => train[i]).ToArray();
            for (int c = 0; c < Cs.Length; c++)
            {
                LinearChoiceHead head = FitRows(fitting, Cs[c]);
                foreach (int i in folds[f]) oof[c][i] = head.RawLogits(vectors[train[i]]);
            }
        }
        var table = new JsonObject();
        double[] losses = new double[Cs.Length];
        for (int c = 0; c < Cs.Length; c++)
        {
            double total = 0, weight = 0;
            for (int i = 0; i < train.Length; i++)
            {
                double[] logits = oof[c][i];
                double max = logits.Max(), sum = logits.Sum(value => Math.Exp(value - max));
                total += weights[train[i]] * (max + Math.Log(sum) - logits[targets[train[i]]]);
                weight += weights[train[i]];
            }
            losses[c] = total / weight;
            table[Cs[c].ToString("0.0############", CultureInfo.InvariantCulture)] = losses[c];
        }
        int best = 0;
        for (int c = 1; c < Cs.Length; c++) if (losses[c] < losses[best]) best = c;
        LinearChoiceHead final = FitRows(train, Cs[best]);
        double[][] cvLogits = oof[best].Select(FloatLogits).ToArray();
        int[] trainTargets = train.Select(row => targets[row]).ToArray();
        double[][] selectionLogits = selection.Select(row => FloatLogits(final.RawLogits(vectors[row]))).ToArray();
        double temperature = selection.Length > 0 ? Calibration.FitTemperature(selectionLogits, selection.Select(row => targets[row]).ToArray()) :
            Calibration.FitTemperature(cvLogits, trainTargets);
        double[][] cvProbabilities = Calibration.Probabilities(cvLogits, temperature);
        (double cvEce, double[] cvInterval) = Calibration.EceInterval(cvProbabilities, trainTargets, settings.Seed, trainGroups);
        var report = new JsonObject
        {
            ["examples"] = examples.Count,
            ["split_counts"] = new JsonArray(parts.Select(part => (JsonNode)part.Length).ToArray()),
            ["form"] = "linear",
            ["temperature"] = temperature,
            ["temperature_source"] = selection.Length > 0 ? "selection slice" : "out-of-fold logits",
            ["settings"] = new JsonObject { ["C"] = Cs[best], ["chosen_by"] = $"{k}-fold cross-validation log loss" + (groups is null ? "" : " grouped by group_id") },
            ["cv_log_loss_by_C"] = table,
            ["cv_accuracy"] = Accuracy(cvProbabilities, trainTargets),
            ["cv_ece"] = cvEce,
            ["cv_ece_ci95"] = new JsonArray(cvInterval.Select(value => (JsonNode)value).ToArray()),
            ["class_weight"] = classWeight,
            ["scorer"] = "linear_multinomial",
            ["k2_fallback"] = false,
            ["epochs"] = null,
            ["early_stopped"] = false,
            ["seed"] = settings.Seed,
        };
        if (reportRows.Length > 0)
        {
            int[] reportTargets = reportRows.Select(row => targets[row]).ToArray();
            double[][] probabilities = Calibration.Probabilities(reportRows.Select(row => FloatLogits(final.RawLogits(vectors[row]))).ToArray(), temperature);
            (double ece, double[] interval) = Calibration.EceInterval(probabilities, reportTargets, settings.Seed,
                groups is null ? null : reportRows.Select(row => groups[row]).ToArray());
            int needed = Math.Max(0, 500 - reportRows.Length);
            report["report_accuracy"] = Accuracy(probabilities, reportTargets);
            report["report_ece"] = ece;
            report["report_ece_ci95"] = new JsonArray(interval.Select(value => (JsonNode)value).ToArray());
            report["calibrated"] = needed == 0 && interval[1] <= 0.05;
            report["additional_report_items_needed"] = needed;
        }
        else
        {
            report["report_accuracy"] = null;
            report["report_ece"] = null;
            report["report_ece_ci95"] = null;
            report["calibrated"] = false;
            report["additional_report_items_needed"] = 500;
        }
        report["wall_seconds"] = clock.Elapsed.TotalSeconds;
        return new Result(final, report, parts, hashes);

        LinearChoiceHead FitRows(int[] rows, double c) => LinearChoiceHead.FitCore(rows.Select(row => vectors[row]).ToArray(),
            rows.Select(row => targets[row]).ToArray(), options, c, rows.Select(row => weights[row]).ToArray(), requireAllClasses: false);
    }

    private static double[] FloatLogits(double[] values) => values.Select(value => (double)(float)value).ToArray();
    private static double Accuracy(double[][] probabilities, int[] targets)
        => (double)Calibration.Outcomes(probabilities, targets).Correct.Count(correct => correct) / targets.Length;
}
