using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using static VennNet.RegressionMath;

namespace VennNet;

/// <summary>The form of a regression family head.</summary>
public enum RegressionForm
{
    /// <summary>Closed-form ridge regression on the state vector.</summary>
    Ridge,
    /// <summary>RBF kernel ridge regression; stores its training rows.</summary>
    KernelRidge,
}

/// <summary>Settings for <see cref="RegressionFamily.Fit"/>; defaults match upstream.</summary>
public sealed class RegressionFamilyOptions
{
    /// <summary>The head form.</summary>
    public RegressionForm Form { get; init; }
    /// <summary>Seeds the default split and the interval's coverage estimate.</summary>
    public int Seed { get; init; }
    /// <summary>Cross-validation folds inside the train slice.</summary>
    public int Folds { get; init; } = 5;
    /// <summary>Cross-validation repeats; repeat <c>r</c> uses fold seed <c>r</c>.</summary>
    public int Repeats { get; init; } = 3;
    /// <summary>Ridge penalties to try; upstream's grid for the form by default.</summary>
    public IReadOnlyList<double>? Alphas { get; init; }
    /// <summary>
    /// The reader prompt the states were embedded with: <c>Classification</c> (default), <c>SentenceSimilarity</c>
    /// or <c>Clustering</c>. Any other than <c>Classification</c> makes the family answer from text only.
    /// </summary>
    public string Prompt { get; init; } = "Classification";
    /// <summary>Extra numeric inputs computed from each state's text: <c>log_words</c> and/or <c>log_chars</c>.</summary>
    public IReadOnlyList<string>? Inputs { get; init; }
    /// <summary>The state texts; required with <see cref="Inputs"/>.</summary>
    public IReadOnlyList<string>? Texts { get; init; }
    /// <summary>The target's name, recorded in the report's source.</summary>
    public string Target { get; init; } = "target";
    internal JsonObject? Source { get; init; }
    /// <summary>Training rows; give all three slices or none (default: a seeded 60/20/20 split by target).</summary>
    public IReadOnlyList<int>? Train { get; init; }
    /// <summary>Rows reported for alpha diagnostics only.</summary>
    public IReadOnlyList<int>? Selection { get; init; }
    /// <summary>Rows that set the prediction interval and report metrics.</summary>
    public IReadOnlyList<int>? Report { get; init; }
}

/// <summary>A regression family's answer: a score and its 80% prediction interval.</summary>
/// <param name="Score">The predicted value.</param>
/// <param name="Lower">The interval's lower bound.</param>
/// <param name="Upper">The interval's upper bound.</param>
/// <param name="Level">The interval's nominal coverage.</param>
/// <param name="Calibrated">Whether the interval's coverage was verified on at least 500 report rows.</param>
public sealed record RegressionAnswer(double Score, double Lower, double Upper, double Level, bool Calibrated);

/// <summary>
/// A regression family: maps a 768-d state (and optionally text-derived inputs) to a number with an 80% interval.
/// Families are exchanged with upstream's registry as JSON plus NumPy weights.
/// </summary>
public sealed class RegressionFamily
{
    private static readonly string[] Prompts = ["Classification", "SentenceSimilarity", "Clustering"];
    private static readonly string[] InputNames = ["log_words", "log_chars"];
    private readonly JsonObject _metadata;
    private readonly List<(string Name, double[] Values, int[] Shape)> _arrays;
    private readonly Head _head;
    private readonly double[]? _extraMean, _extraSd;
    private readonly double _scale;
    private readonly double[] _offsets;
    private readonly string[] _inputs;

    private RegressionFamily(JsonObject metadata, List<(string, double[], int[])> arrays, Head head,
        double[]? extraMean, double[]? extraSd, double scale, double[] offsets, bool calibrated)
    {
        _metadata = metadata;
        _arrays = arrays;
        _head = head;
        _extraMean = extraMean;
        _extraSd = extraSd;
        _scale = scale;
        _offsets = offsets;
        Calibrated = calibrated;
        Name = metadata["name"]!.GetValue<string>();
        Form = head.Form == "kernel_ridge" ? RegressionForm.KernelRidge : RegressionForm.Ridge;
        _inputs = metadata["inputs"]?.AsArray().Select(value => value!.GetValue<string>()).ToArray() ?? [];
        Prompt = metadata["prompt"]?.GetValue<string>() ?? "Classification";
        TextOnly = metadata["text_only"]?.GetValue<bool>() ?? false;
    }

    /// <summary>The registered family name.</summary>
    public string Name { get; }
    /// <summary>The head form.</summary>
    public RegressionForm Form { get; }
    /// <summary>The reader prompt states must be embedded with.</summary>
    public string Prompt { get; }
    /// <summary>Text-derived inputs; when present, predictions need each state's text.</summary>
    public IReadOnlyList<string> Inputs => _inputs;
    /// <summary>Whether upstream answers this family from text only (a non-default prompt or text inputs).</summary>
    public bool TextOnly { get; }
    /// <summary>Whether the interval's coverage was verified on at least 500 report rows.</summary>
    public bool Calibrated { get; }
    /// <summary>The interval's offsets from the score, lower then upper.</summary>
    public IReadOnlyList<double> IntervalOffsets => _offsets;
    /// <summary>Upstream's training report: chosen settings, cross-validated RMSE, report metrics and interval.</summary>
    public JsonObject Report
    {
        get
        {
            var report = (JsonObject)_metadata["report"]!.DeepClone();
            report.Remove("split_hashes");
            return report;
        }
    }

    /// <summary>Fit and report a regression family, as upstream's <c>register_family(objective="regress")</c>.</summary>
    /// <param name="name">The family name, 1..128 characters.</param>
    /// <param name="states">10..1,000,000 states of 768 dimensions; each is normalized.</param>
    /// <param name="targets">The numeric target for each state.</param>
    /// <param name="options">Training settings.</param>
    public static RegressionFamily Fit(string name, IReadOnlyList<float[]> states, IReadOnlyList<double> targets,
        RegressionFamilyOptions? options = null)
    {
        var clock = Stopwatch.StartNew();
        options ??= new RegressionFamilyOptions();
        if (string.IsNullOrEmpty(name) || name.Length > 128)
            throw new ArgumentException("Family names must contain 1..128 characters.", nameof(name));
        ArgumentNullException.ThrowIfNull(states);
        ArgumentNullException.ThrowIfNull(targets);
        if (!Prompts.Contains(options.Prompt))
            throw new ArgumentException($"Use one of the reader's prompts: {string.Join(", ", Prompts)}.", nameof(options));
        string[] inputs = options.Inputs?.ToArray() ?? [];
        if (inputs.Any(input => !InputNames.Contains(input)) || inputs.Distinct().Count() != inputs.Length)
            throw new ArgumentException($"Inputs must be distinct names from {string.Join(", ", InputNames)}.", nameof(options));
        if (states.Count is < 10 or > 1_000_000) throw new ArgumentException("Register 10..1000000 examples.", nameof(states));
        if (targets.Count != states.Count) throw new ArgumentException("Provide one target per state.", nameof(targets));
        if (inputs.Length > 0 && (options.Texts is null || options.Texts.Count != states.Count || options.Texts.Any(text => text is null)))
            throw new ArgumentException("Text inputs need one text per state.", nameof(options));
        if (options.Folds < 2 || options.Repeats < 1) throw new ArgumentException("Use at least two folds and one repeat.", nameof(options));
        double[]? alphas = options.Alphas?.ToArray();
        if (alphas is { Length: 0 } || alphas?.Any(alpha => !double.IsFinite(alpha) || alpha <= 0) == true)
            throw new ArgumentException("Alphas must be positive and finite.", nameof(options));
        bool textOnly = options.Prompt != "Classification" || inputs.Length > 0;
        string form = options.Form == RegressionForm.KernelRidge ? "kernel_ridge" : "ridge";

        int n = states.Count, p = VennModel.Dimensions;
        Matrix vectors = NormalizeRows(states, p, nameof(states));
        double[] values = vectors.Values;
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            y[i] = targets[i];
            if (!double.IsFinite(y[i])) throw new ArgumentException("Targets must be finite.", nameof(targets));
        }
        int[][] parts = Split(options, y);
        int[] train = parts[0], selection = parts[1], reportRows = parts[2];

        bool extended = form == "kernel_ridge" || inputs.Length > 0;
        Matrix? extra = inputs.Length > 0 ? new Matrix(InputFeatures(options.Texts!, inputs), n, inputs.Length) : null;
        double[] yTrain = train.Select(i => y[i]).ToArray();
        Matrix vectorTrain = vectors.Select(train);
        Matrix? extraTrain = extra?.Select(train);
        JsonObject report;
        Head head;
        double[]? extraMean = null, extraSd = null;
        double scale = 0;
        double[] outOfFold;
        if (extended)
        {
            var (best, table, oof) = ChooseExtended(vectorTrain, extraTrain, yTrain, form, options.Folds, options.Repeats, alphas);
            outOfFold = oof;
            if (extraTrain is not null) (extraMean, extraSd) = Standardization(extraTrain);
            scale = best.Scale ?? 0;
            head = FitFinal(form, Design(vectorTrain, extraTrain, extraMean, extraSd, scale), yTrain, best.Alpha, best.Gamma);
            var byKey = new JsonObject();
            foreach (var ((s, a, g), rmse) in table)
                byKey[PythonFormat.Dumps(new JsonArray(Number(s), a, Number(g)))] = rmse;
            report = new JsonObject
            {
                ["objective"] = "regress",
                ["form"] = form,
                ["alpha"] = best.Alpha,
                ["gamma"] = Number(best.Gamma),
                ["input_scale"] = Number(best.Scale),
                ["inputs"] = Strings(inputs),
                ["cv_rmse_by_setting"] = byKey,
            };
        }
        else
        {
            var (alpha, table, oof) = ChooseAlpha(vectorTrain, yTrain, options.Folds, options.Repeats, alphas ?? RegressionMath.Alphas);
            outOfFold = oof;
            (double[] coef, double intercept) = Ridge(vectorTrain, yTrain, alpha);
            head = new Head { Form = "ridge", Coef = coef, Intercept = intercept };
            double[] grid = alphas ?? RegressionMath.Alphas;
            var byAlpha = new JsonObject();
            for (int a = 0; a < grid.Length; a++) byAlpha[PythonFormat.Float(grid[a])] = table[a];
            report = new JsonObject
            {
                ["objective"] = "regress",
                ["form"] = "ridge",
                ["alpha"] = alpha,
                ["cv_rmse_by_alpha"] = byAlpha,
            };
        }
        report["cv"] = new JsonObject { ["folds"] = options.Folds, ["repeats"] = options.Repeats, ["scheme"] = FoldScheme };
        report["slices"] = new JsonObject { ["train"] = train.Length, ["selection"] = selection.Length, ["report"] = reportRows.Length };
        double[] Score(int[] rows) => head.Predict(Design(vectors.Select(rows), extra?.Select(rows), extraMean, extraSd, scale));
        if (selection.Length > 0)
            report["selection"] = new JsonObject { ["rmse"] = Rmse(selection.Select(i => y[i]).ToArray(), Score(selection)) };
        double[] residuals;
        string source;
        if (reportRows.Length > 0)
        {
            double[] predicted = Score(reportRows), actual = reportRows.Select(i => y[i]).ToArray();
            residuals = actual.Select((value, i) => value - predicted[i]).ToArray();
            report["report"] = new JsonObject
            {
                ["rmse"] = Rmse(actual, predicted),
                ["mae"] = residuals.Average(Math.Abs),
                ["spearman"] = Number(Spearman(actual, predicted)),
            };
            source = "report-slice residuals";
        }
        else
        {
            residuals = yTrain.Select((value, i) => value - outOfFold[i]).ToArray();
            report["report"] = null;
            source = "cross-validated train residuals (no report slice was given)";
        }
        var (offsets, coverage, coverageInterval) = Interval(residuals, options.Seed);
        bool calibrated = reportRows.Length >= MinCalibrationItems && coverageInterval[0] is double low && coverageInterval[1] is double high &&
            low >= Level - 0.05 && high <= Level + 0.05;
        report["interval"] = new JsonObject
        {
            ["level"] = Level,
            ["offsets"] = new JsonArray(offsets[0], offsets[1]),
            ["source"] = source,
            ["coverage"] = Number(coverage),
            ["coverage_ci95"] = new JsonArray(Number(coverageInterval[0]), Number(coverageInterval[1])),
            ["coverage_method"] = CoverageMethod,
        };
        report["calibrated"] = calibrated;

        var arrays = new List<(string, double[], int[])>();
        JsonObject? scalars = null;
        if (extended)
        {
            int columns = p + inputs.Length;
            if (head.X is not null) arrays.Add(("X", head.X.Values, [head.X.Rows, columns]));
            if (head.Dual is not null) arrays.Add(("dual", head.Dual, [head.Dual.Length]));
            if (head.Coef is not null) arrays.Add(("coef", head.Coef, [columns]));
            if (extraMean is not null) arrays.Add(("extra_mean", extraMean, [extraMean.Length]));
            if (extraSd is not null) arrays.Add(("extra_sd", extraSd, [extraSd.Length]));
            scalars = new JsonObject
            {
                ["form"] = form,
                ["mu"] = Number(head.Mu),
                ["gamma"] = Number(head.Gamma),
                ["intercept"] = Number(head.Intercept),
                ["scale"] = extra is null ? null : scale,
                ["inputs"] = Strings(inputs),
                ["offsets"] = new JsonArray(offsets[0], offsets[1]),
                ["calibrated"] = calibrated,
            };
            report["checksum"] = ExtendedChecksum(arrays.ToDictionary(item => item.Item1, item => item.Item2), scalars);
        }
        else
        {
            arrays.Add(("coef", head.Coef!, [p]));
            arrays.Add(("intercept", [head.Intercept!.Value], []));
            report["checksum"] = Checksum(head.Coef!, head.Intercept!.Value);
        }
        report["seconds"] = clock.Elapsed.TotalSeconds;
        report["source"] = options.Source?.DeepClone() ?? new JsonObject { ["kind"] = "examples", ["rows"] = n, ["target"] = options.Target };
        report["split_hashes"] = new JsonArray(parts.Select(part =>
            (JsonNode)new JsonArray(part.Select(i => (JsonNode)RowHash(values.AsSpan(i * p, p))!).ToArray())).ToArray());

        var metadata = new JsonObject
        {
            ["name"] = name,
            ["objective"] = "regress",
            ["form"] = form,
            ["report"] = report,
            ["tag"] = new JsonObject
            {
                ["profile"] = "venn-1",
                ["revision"] = VectorTag.Venn1Revision,
                ["representation"] = "text-classification",
                ["dimensions"] = p,
                ["fields"] = new JsonArray(),
            },
            ["revision"] = VectorTag.Venn1Revision,
            ["profile"] = "venn-1",
            ["fields"] = false,
            ["extended"] = extended,
            ["prompt"] = options.Prompt,
            ["inputs"] = Strings(inputs),
            ["text_only"] = textOnly,
        };
        if (scalars is not null) metadata["head_scalars"] = scalars;
        return new RegressionFamily(metadata, arrays, head, extraMean, extraSd, scale, offsets, calibrated);
    }

    private static int[][] Split(RegressionFamilyOptions options, double[] y)
    {
        int[][] parts;
        if (options.Train is null && options.Selection is null && options.Report is null) parts = DefaultSplit(y, options.Seed);
        else
        {
            parts = [options.Train?.ToArray() ?? [], options.Selection?.ToArray() ?? [], options.Report?.ToArray() ?? []];
            if (parts.Any(part => part.Any(i => i < 0 || i >= y.Length)))
                throw new ArgumentException("Split indices are out of range.", nameof(options));
        }
        if (parts[0].Length < 10) throw new ArgumentException("The train slice needs at least 10 rows.", nameof(options));
        if (parts.SelectMany(part => part).Distinct().Count() != parts.Sum(part => part.Length))
            throw new ArgumentException("Split slices must not share rows.", nameof(options));
        return parts;
    }

    /// <summary>Load upstream regression-family metadata and its NumPy weights, verifying the recorded checksum.</summary>
    public static RegressionFamily Load(string metadataPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(metadataPath);
        try
        {
            JsonObject metadata = JsonNode.Parse(File.ReadAllBytes(metadataPath))?.AsObject()
                ?? throw new InvalidDataException("Family metadata must be an object.");
            if (metadata["objective"]?.GetValue<string>() != "regress" || (metadata["profile"]?.GetValue<string>() ?? "venn-1") != "venn-1" ||
                metadata["revision"]?.GetValue<string>() != VectorTag.Venn1Revision)
                throw new InvalidDataException("Only venn-1 regression families are supported.");
            if (metadata["name"]?.GetValue<string>() is not { Length: > 0 and <= 128 }) throw new InvalidDataException("Invalid family name.");
            string form = metadata["form"]?.GetValue<string>() ?? "ridge";
            if (form is not ("ridge" or "kernel_ridge")) throw new InvalidDataException("Unknown regression form.");
            string[] inputs = metadata["inputs"]?.AsArray().Select(value => value!.GetValue<string>()).ToArray() ?? [];
            if (inputs.Any(input => !InputNames.Contains(input)) || inputs.Distinct().Count() != inputs.Length)
                throw new InvalidDataException("Unknown regression inputs.");
            string prompt = metadata["prompt"]?.GetValue<string>() ?? "Classification";
            if (!Prompts.Contains(prompt)) throw new InvalidDataException("Unknown regression prompt.");
            bool textOnly = prompt != "Classification" || inputs.Length > 0;
            if (metadata["text_only"] is not null && metadata["text_only"]!.GetValue<bool>() != textOnly)
                throw new InvalidDataException("Regression text-only flag does not match its inputs and prompt.");
            metadata["text_only"] ??= JsonValue.Create(textOnly);
            JsonObject report = metadata["report"]!.AsObject();
            string checksum = report["checksum"]!.GetValue<string>();
            Dictionary<string, (int[] Shape, double[] Values)> stored =
                NumpyArchive.ReadAll(FamilyRegistry.WeightsBase(metadataPath, metadata) + ".npz", 1L << 28);
            metadata.Remove("weights");
            int p = VennModel.Dimensions;
            double[] Array(string key, params int[] shape)
            {
                if (!stored.TryGetValue(key, out var array) || !array.Shape.AsSpan().SequenceEqual(shape))
                    throw new InvalidDataException($"Missing or misshapen weights '{key}'.");
                return array.Values;
            }
            var arrays = new List<(string, double[], int[])>();
            if (metadata["extended"]?.GetValue<bool>() == true)
            {
                JsonObject scalars = metadata["head_scalars"]!.AsObject();
                if (scalars["form"]?.GetValue<string>() != form) throw new InvalidDataException("The head form does not match the family.");
                int columns = p + inputs.Length;
                double[]? mean = null, sd = null;
                if (inputs.Length > 0)
                {
                    mean = Array("extra_mean", inputs.Length);
                    sd = Array("extra_sd", inputs.Length);
                }
                Head head;
                if (form == "kernel_ridge")
                {
                    int rows = stored.TryGetValue("X", out var x) && x.Shape.Length == 2 ? x.Shape[0] : -1;
                    double[] values = Array("X", rows, columns), dual = Array("dual", rows);
                    arrays.Add(("X", values, [rows, columns]));
                    arrays.Add(("dual", dual, [rows]));
                    head = new Head
                    {
                        Form = form,
                        X = new Matrix(values, rows, columns),
                        Dual = dual,
                        Mu = scalars["mu"]!.GetValue<double>(),
                        Gamma = scalars["gamma"]!.GetValue<double>(),
                    };
                }
                else
                {
                    double[] coef = Array("coef", columns);
                    arrays.Add(("coef", coef, [columns]));
                    head = new Head { Form = form, Coef = coef, Intercept = scalars["intercept"]!.GetValue<double>() };
                }
                if (mean is not null)
                {
                    arrays.Add(("extra_mean", mean, [mean.Length]));
                    arrays.Add(("extra_sd", sd!, [sd!.Length]));
                }
                if (ExtendedChecksum(arrays.ToDictionary(item => item.Item1, item => item.Item2), scalars) != checksum)
                    throw new InvalidDataException("Registered regression family checksum mismatch.");
                double scale = inputs.Length > 0 ? scalars["scale"]!.GetValue<double>() : 0;
                double[] offsets = scalars["offsets"]!.AsArray().Select(value => value!.GetValue<double>()).ToArray();
                if (offsets.Length != 2) throw new InvalidDataException("Invalid interval offsets.");
                return new RegressionFamily(metadata, arrays, head, mean, sd, scale, offsets, scalars["calibrated"]!.GetValue<bool>());
            }
            if (form != "ridge" || inputs.Length > 0) throw new InvalidDataException("Kernel and text-input heads must be extended.");
            double[] linear = Array("coef", p);
            double intercept = Array("intercept")[0];
            if (Checksum(linear, intercept) != checksum) throw new InvalidDataException("Registered regression family checksum mismatch.");
            arrays.Add(("coef", linear, [p]));
            arrays.Add(("intercept", [intercept], []));
            double[] interval = report["interval"]!["offsets"]!.AsArray().Select(value => value!.GetValue<double>()).ToArray();
            if (interval.Length != 2) throw new InvalidDataException("Invalid interval offsets.");
            return new RegressionFamily(metadata, arrays, new Head { Form = form, Coef = linear, Intercept = intercept },
                null, null, 0, interval, report["calibrated"]!.GetValue<bool>());
        }
        catch (Exception error) when (error is JsonException or KeyNotFoundException or FormatException or NullReferenceException or
            InvalidOperationException or ArgumentException or OverflowException)
        {
            throw new InvalidDataException("Invalid regression-family metadata or weights.", error);
        }
    }

    /// <summary>
    /// Save upstream-compatible metadata and NumPy weights in a family registry directory. Weights are written to a new
    /// generation before the metadata is atomically replaced; the previous generation's weights are then removed.
    /// </summary>
    /// <returns>The path to the family metadata JSON file.</returns>
    public string Save(string directory)
        => FamilyRegistry.Commit(directory, Name, _metadata, (stem, create) =>
        {
            using FileStream stream = create(stem + ".npz");
            NumpyArchive.Write(stream, _arrays);
        });

    /// <summary>Predict one state.</summary>
    /// <param name="state">A 768-d state embedded with <see cref="Prompt"/>; it is normalized.</param>
    /// <param name="text">The state's text; required when the family has <see cref="Inputs"/>.</param>
    public RegressionAnswer Predict(ReadOnlySpan<float> state, string? text = null)
        => Predict([state.ToArray()], text is null ? null : [text])[0];

    /// <summary>Predict each state.</summary>
    /// <param name="states">768-d states embedded with <see cref="Prompt"/>; each is normalized.</param>
    /// <param name="texts">The state texts; required when the family has <see cref="Inputs"/>.</param>
    public RegressionAnswer[] Predict(IReadOnlyList<float[]> states, IReadOnlyList<string>? texts = null)
    {
        ArgumentNullException.ThrowIfNull(states);
        if (_inputs.Length > 0 && (texts is null || texts.Count != states.Count || texts.Any(text => text is null)))
            throw new ArgumentException("This family uses text inputs; supply each state's text.", nameof(texts));
        int p = VennModel.Dimensions;
        Matrix? extra = _inputs.Length > 0 ? new Matrix(InputFeatures(texts!, _inputs), states.Count, _inputs.Length) : null;
        double[] scores = _head.Predict(Design(NormalizeRows(states, p, nameof(states)), extra, _extraMean, _extraSd, _scale));
        return scores.Select(score => new RegressionAnswer(score, score + _offsets[0], score + _offsets[1], Level, Calibrated)).ToArray();
    }

    private static JsonValue? Number(double? value) => value is double number ? JsonValue.Create(number) : null;
    private static JsonArray Strings(IEnumerable<string> values) => new(values.Select(value => (JsonNode)value!).ToArray());
}
