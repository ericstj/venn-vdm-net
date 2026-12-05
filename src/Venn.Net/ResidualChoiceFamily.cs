using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>One labeled registration example: a single state vector or several field vectors.</summary>
public sealed class FamilyExample
{
    /// <summary>Create a single-vector example.</summary>
    public FamilyExample(string label, float[] state, string? groupId = null)
    {
        ArgumentNullException.ThrowIfNull(state);
        Label = label;
        Vectors = [state];
        GroupId = groupId;
    }

    /// <summary>Create a multi-field example; fields are attention-pooled by the family.</summary>
    public FamilyExample(string label, IReadOnlyList<float[]> fields, string? groupId = null)
    {
        ArgumentNullException.ThrowIfNull(fields);
        Label = label;
        Vectors = fields.ToArray();
        HasFields = true;
        GroupId = groupId;
    }

    /// <summary>The option label this example belongs to.</summary>
    public string Label { get; }
    /// <summary>The state vector, or each field vector.</summary>
    public IReadOnlyList<float[]> Vectors { get; }
    /// <summary>Whether this is a multi-field example.</summary>
    public bool HasFields { get; }
    /// <summary>Optional group; every row of a group stays in one fold and split slice.</summary>
    public string? GroupId { get; }
}

/// <summary>Training settings for <see cref="ResidualChoiceFamily.Fit"/>, mirroring upstream registration.</summary>
public sealed record ResidualFamilyOptions
{
    /// <summary>Seed for folds, episodes, initialization and bootstrap draws.</summary>
    public int Seed { get; init; }
    /// <summary>Cross-validation folds (2..20).</summary>
    public int Folds { get; init; } = 5;
    /// <summary>Maximum epochs tried by cross-validation (1..100).</summary>
    public int MaxEpochs { get; init; } = 24;
    /// <summary>Weight rows inversely to their label frequency.</summary>
    public bool BalancedClassWeights { get; init; }
    /// <summary>Positive per-label loss weights; labels not listed weigh 1.</summary>
    public IReadOnlyDictionary<string, double>? ClassWeights { get; init; }
    /// <summary>Optional caller split: train rows. When any slice is given, rows outside the slices are unused.</summary>
    public IReadOnlyList<int>? Train { get; init; }
    /// <summary>Optional selection rows used to fit the temperature.</summary>
    public IReadOnlyList<int>? Selection { get; init; }
    /// <summary>Optional report rows used for held-out accuracy, ECE and the k=2 comparison.</summary>
    public IReadOnlyList<int>? Report { get; init; }
}

/// <summary>
/// An upstream residual Choice family: the frozen universal head plus a learned <c>FamilyScorer</c> residual,
/// exchangeable with the upstream Venn family registry (<c>.json</c>, <c>.pt</c> and <c>.universal.pt</c> files).
/// </summary>
public sealed class ResidualChoiceFamily
{
    private const int D = VennModel.Dimensions;
    private static readonly string[] MetadataKeys =
        ["name", "labels", "options", "question", "fields", "universal_class", "split_hashes", "revision", "profile", "form", "weights"];
    private readonly VennModel _model;
    private readonly JsonObject _metadata;
    private readonly string[] _labels;
    private readonly float[][] _options;
    private readonly float[] _question;
    private readonly UniversalHead _universal;
    private readonly UniversalHead.Basis _basis;
    private readonly FamilyScorer _scorer;
    private readonly FamilyScorer.Constants _constants;
    private readonly Dictionary<string, int> _index;

    private ResidualChoiceFamily(VennModel model, JsonObject metadata, string[] labels, float[][] options, float[] question,
        UniversalHead universal, FamilyScorer scorer)
    {
        _model = model;
        _metadata = metadata;
        _labels = labels;
        _options = options;
        _question = question;
        _universal = universal;
        _scorer = scorer;
        _basis = universal.CreateBasis(question, options);
        _constants = new FamilyScorer.Constants(options.Length);
        _index = labels.Select((label, i) => (label, i)).ToDictionary(item => item.label, item => item.i, StringComparer.Ordinal);
        Name = (string)metadata["name"]!;
        Temperature = (double)metadata["temperature"]!;
        Calibrated = (bool)metadata["calibrated"]!;
        K2Fallback = (bool)metadata["k2_fallback"]!;
        if (!double.IsFinite(Temperature) || Temperature <= 0) throw new InvalidDataException("Family temperature must be positive.");
        scorer.Prepare(CreateData([], 1, scorer.Fields), _constants);
    }

    /// <summary>The registered family name.</summary>
    public string Name { get; }
    /// <summary>The registered option labels.</summary>
    public IReadOnlyList<string> Labels => _labels;
    internal IReadOnlyList<VennOption> Options => _labels.Select((label, i) => new VennOption(label, (float[])_options[i].Clone())).ToArray();
    internal ResidualChoiceFamily WithInstructions(float[] instructions)
        => new(_model, _metadata, _labels, _options, VectorMath.ValidateAndCopy(instructions, D, nameof(instructions)), _universal, _scorer);
    /// <summary>The family's question vector.</summary>
    public float[] Instructions => (float[])_question.Clone();
    /// <summary>The family's decision temperature.</summary>
    public double Temperature { get; }
    /// <summary>Whether a large enough report slice confirmed calibration.</summary>
    public bool Calibrated { get; }
    /// <summary>Whether two-option questions use the universal head because the residual did not help at k=2.</summary>
    public bool K2Fallback { get; }
    /// <summary>Whether states are multi-field and attention-pooled.</summary>
    public bool Fields => _scorer.Fields;
    /// <summary>The residual architecture: <c>rank16_bilinear</c> or <c>residual_mlp_hidden64</c>.</summary>
    public string Scorer => _scorer.ScorerName;
    /// <summary>The training report (settings, cross-validation curves, ECE, k=2 gain and timing).</summary>
    public JsonObject Report
    {
        get
        {
            var report = new JsonObject();
            foreach ((string key, JsonNode? value) in _metadata)
                if (!MetadataKeys.Contains(key)) report[key] = value?.DeepClone();
            return report;
        }
    }

    /// <summary>
    /// Train a residual family with upstream's procedure: episodic training over random option subsets, weight decay
    /// and epochs chosen by stratified (optionally grouped) cross-validation, temperature scaling and a k=2 check.
    /// </summary>
    /// <param name="model">The published universal head the residual is trained on.</param>
    /// <param name="name">Family name (1..128 characters).</param>
    /// <param name="instructions">The question vector, used as supplied.</param>
    /// <param name="options">2..256 labeled option vectors, used as supplied.</param>
    /// <param name="examples">10..100000 distinct examples, at least five per label; states are normalized.</param>
    /// <param name="settings">Seed, cross-validation, class weights and an optional split.</param>
    public static ResidualChoiceFamily Fit(VennModel model, string name, ReadOnlySpan<float> instructions,
        IReadOnlyList<VennOption> options, IReadOnlyList<FamilyExample> examples, ResidualFamilyOptions? settings = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(examples);
        settings ??= new ResidualFamilyOptions();
        if (string.IsNullOrEmpty(name) || name.Length > 128)
            throw new ArgumentException("Family names must contain 1..128 characters.", nameof(name));
        if (examples.Count is < 10 or > 100000) throw new ArgumentException("Register 10..100000 distinct labeled examples.", nameof(examples));
        if (options.Count is < 2 or > 256) throw new ArgumentException("Provide 2..256 labeled option vectors.", nameof(options));
        if (settings.Folds is < 2 or > 20 || settings.MaxEpochs is < 1 or > 100)
            throw new ArgumentOutOfRangeException(nameof(settings), "Use 2..20 folds and 1..100 epochs.");
        string[] labels = options.Select(option => option?.Label ?? throw new ArgumentException("Options cannot be null.", nameof(options))).ToArray();
        if (labels.Any(string.IsNullOrEmpty) || labels.Contains("none") || labels.Distinct(StringComparer.Ordinal).Count() != labels.Length)
            throw new ArgumentException("Option labels must be distinct, nonempty and cannot be 'none'.", nameof(options));
        var lookup = labels.Select((label, i) => (label, i)).ToDictionary(item => item.label, item => item.i, StringComparer.Ordinal);
        float[][] optionVectors = options.Select(option => VectorMath.ValidateAndCopy(option.Vector, D, nameof(options))).ToArray();
        float[] question = VectorMath.ValidateAndCopy(instructions, D, nameof(instructions));

        bool fields = examples[0]?.HasFields ?? throw new ArgumentException("Examples cannot be null.", nameof(examples));
        int fieldCount = examples[0].Vectors.Count;
        if (fieldCount is < 1 or > 512) throw new ArgumentException("Multi-field states need 1..512 fields.", nameof(examples));
        var rows = new float[examples.Count][][];
        var targets = new int[examples.Count];
        var hashes = new string[examples.Count];
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < examples.Count; i++)
        {
            FamilyExample example = examples[i] ?? throw new ArgumentException("Examples cannot be null.", nameof(examples));
            if (example.HasFields != fields || example.Vectors.Count != fieldCount)
                throw new ArgumentException("Use consistent single-vector or multi-vector states.", nameof(examples));
            if (!lookup.TryGetValue(example.Label ?? "", out targets[i]))
                throw new ArgumentException($"Example label '{example.Label}' is not an option.", nameof(examples));
            rows[i] = example.Vectors.Select(vector =>
            {
                var normalized = new float[D];
                VectorMath.ValidateAndNormalize(vector, normalized, D, nameof(examples));
                return normalized;
            }).ToArray();
            hashes[i] = Hash(rows[i]);
            if (!seen.Add(hashes[i])) throw new ArgumentException("Repeated states cannot inflate registration size.", nameof(examples));
        }
        if (Enumerable.Range(0, labels.Length).Any(label => targets.Count(target => target == label) < 5))
            throw new ArgumentException("Each option label needs at least five distinct examples.", nameof(examples));
        string[]? groups = null;
        if (examples.Any(example => example.GroupId is not null))
        {
            if (examples.Any(example => example.GroupId is null))
                throw new ArgumentException("Provide a group id for every grouped example.", nameof(examples));
            groups = examples.Select(example => example.GroupId!).ToArray();
        }
        int[][]? parts = null;
        if (settings.Train is not null || settings.Selection is not null || settings.Report is not null)
        {
            parts = [settings.Train?.ToArray() ?? [], settings.Selection?.ToArray() ?? [], settings.Report?.ToArray() ?? []];
            int[] together = parts.SelectMany(part => part).ToArray();
            if (together.Any(row => (uint)row >= (uint)examples.Count))
                throw new ArgumentException("Split indices are out of range.", nameof(settings));
            if (together.Distinct().Count() != together.Length)
                throw new ArgumentException("Split slices must not share rows.", nameof(settings));
            if (groups is not null && parts.Select(part => part.Select(row => groups[row]).Distinct(StringComparer.Ordinal)).SelectMany(g => g)
                .GroupBy(g => g, StringComparer.Ordinal).Any(g => g.Count() > 1))
                throw new ArgumentException("A group may not span split slices.", nameof(settings));
        }
        double[] weights = new double[examples.Count];
        JsonNode? classWeight = null;
        if (settings.BalancedClassWeights && settings.ClassWeights is not null)
            throw new ArgumentException("Use balanced or explicit class weights, not both.", nameof(settings));
        if (settings.BalancedClassWeights)
        {
            int[] counts = new int[labels.Length];
            foreach (int target in targets) counts[target]++;
            for (int i = 0; i < weights.Length; i++) weights[i] = (double)targets.Length / (labels.Length * counts[targets[i]]);
            classWeight = "balanced";
        }
        else if (settings.ClassWeights is { } explicitWeights)
        {
            var byClass = new double[labels.Length];
            Array.Fill(byClass, 1);
            var node = new JsonObject();
            foreach ((string label, double weight) in explicitWeights)
            {
                if (!lookup.TryGetValue(label, out int index) || !double.IsFinite(weight) || weight <= 0)
                    throw new ArgumentException("Class weights need known labels and positive weights.", nameof(settings));
                byClass[index] = weight;
                node[label] = weight;
            }
            for (int i = 0; i < weights.Length; i++) weights[i] = byClass[targets[i]];
            classWeight = node;
        }
        else Array.Fill(weights, 1);

        UniversalHead universal = model.Universal;
        var data = new FamilyData(universal, universal.CreateBasis(question, optionVectors), question, optionVectors, rows, fieldCount, fields);
        FamilyTrainer.Result result = FamilyTrainer.Fit(data, targets, weights, parts, groups, settings.Seed, settings.Folds,
            settings.MaxEpochs, patience: 4, FamilyTrainer.WeightDecays, classWeight);

        JsonObject metadata = result.Info;
        metadata["name"] = name;
        metadata["labels"] = new JsonArray(labels.Select(label => (JsonNode)label).ToArray());
        metadata["options"] = new JsonArray(optionVectors.Select(Vector).ToArray());
        metadata["question"] = Vector(question);
        metadata["fields"] = fields;
        metadata["universal_class"] = universal.ClassName;
        metadata["split_hashes"] = new JsonArray(result.Parts.Select(part =>
            (JsonNode)new JsonArray(part.Select(row => (JsonNode)hashes[row]).ToArray())).ToArray());
        metadata["revision"] = VectorTag.Venn1Revision;
        metadata["profile"] = "venn-1";
        metadata["form"] = "residual";
        return new ResidualChoiceFamily(model, metadata, labels, optionVectors, question, universal, result.Scorer);
    }

    /// <summary>Load upstream residual-family metadata and its <c>.pt</c> and <c>.universal.pt</c> weights.</summary>
    /// <param name="metadataPath">The family's metadata JSON file.</param>
    /// <param name="model">The published universal head, used for two-option fallback questions.</param>
    public static ResidualChoiceFamily Load(string metadataPath, VennModel model)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(metadataPath);
        ArgumentNullException.ThrowIfNull(model);
        try
        {
            JsonObject metadata = JsonNode.Parse(File.ReadAllBytes(metadataPath))?.AsObject()
                ?? throw new InvalidDataException("Family metadata must be an object.");
            string form = metadata["form"]?.GetValue<string>() ?? "residual";
            string profile = metadata["profile"]?.GetValue<string>() ?? "venn-1";
            if (form != "residual" || metadata["objective"] is not null || profile != "venn-1" ||
                metadata["revision"]?.GetValue<string>() != VectorTag.Venn1Revision)
                throw new InvalidDataException("Only venn-1 residual Choice families are supported.");
            if (metadata["name"]?.GetValue<string>() is not { Length: > 0 and <= 128 })
                throw new InvalidDataException("Invalid family name.");
            string[] labels = metadata["labels"]!.AsArray().Select(value => value!.GetValue<string>()).ToArray();
            if (labels.Length is < 2 or > 256 || labels.Any(label => string.IsNullOrEmpty(label) || label == "none") ||
                labels.Distinct(StringComparer.Ordinal).Count() != labels.Length)
                throw new InvalidDataException("Invalid family option labels.");
            float[][] options = metadata["options"]!.AsArray().Select(value => ReadVector(value!, "options")).ToArray();
            if (options.Length != labels.Length) throw new InvalidDataException("Family options do not match its labels.");
            float[] question = ReadVector(metadata["question"]!, "question");
            int examples = metadata["examples"]!.GetValue<int>();
            if (examples < 1) throw new InvalidDataException("Invalid example count.");
            bool fields = metadata["fields"]?.GetValue<bool>() ?? false;
            _ = metadata["temperature"]!.GetValue<double>();
            _ = metadata["calibrated"]!.GetValue<bool>();
            _ = metadata["k2_fallback"]!.GetValue<bool>();
            string universalClass = metadata["universal_class"]?.GetValue<string>() ?? "CosineAbstention";

            string stem = FamilyRegistry.WeightsBase(metadataPath, metadata);
            var scorer = new FamilyScorer(examples, fields);
            scorer.Load(TorchArchive.Load(stem + ".pt"));
            UniversalHead universal = UniversalHead.Create(universalClass, TorchArchive.Load(stem + ".universal.pt"));
            metadata.Remove("weights");
            return new ResidualChoiceFamily(model, metadata, labels, options, question, universal, scorer);
        }
        catch (Exception error) when (error is JsonException or KeyNotFoundException or FormatException or NullReferenceException or
            InvalidOperationException or ArgumentException or OverflowException)
        {
            throw new InvalidDataException("Invalid residual-family metadata or weights.", error);
        }
    }

    /// <summary>
    /// Save upstream-compatible metadata and weights in a family registry directory. Weights are written to a new
    /// generation before the metadata is atomically replaced; the previous generation's weights are then removed.
    /// </summary>
    /// <returns>The path to the family metadata JSON file.</returns>
    public string Save(string directory)
        => FamilyRegistry.Commit(directory, Name, _metadata, (stem, create) =>
        {
            using (FileStream stream = create(stem + ".pt")) TorchArchive.Save(stream, _scorer.StateDictionary());
            using (FileStream stream = create(stem + ".universal.pt")) TorchArchive.Save(stream, _universal.StateDictionary());
        });

    /// <summary>Return option logits followed by the abstention logit for a single-vector state.</summary>
    /// <param name="state">The state; it is normalized.</param>
    /// <param name="labels">The asked subset of family labels, in answer order; all labels by default.</param>
    public double[] Logits(ReadOnlySpan<float> state, IReadOnlyList<string>? labels = null)
        => Score([[Single(state)]], labels, fields: false).Logits[0];

    /// <summary>Return logits for each single-vector state.</summary>
    public double[][] Logits(IReadOnlyList<float[]> states, IReadOnlyList<string>? labels = null)
    {
        ArgumentNullException.ThrowIfNull(states);
        return Score(states.Select(state => new[] { Single(state) }).ToArray(), labels, fields: false).Logits;
    }

    /// <summary>Return option logits followed by the abstention logit for a multi-field state.</summary>
    /// <param name="fields">1..512 field vectors, used as supplied (attention pooling sees their norms).</param>
    /// <param name="labels">The asked subset of family labels; all labels by default.</param>
    public double[] FieldLogits(IReadOnlyList<float[]> fields, IReadOnlyList<string>? labels = null)
        => Score([FieldStates(fields)], labels, fields: true).Logits[0];

    /// <summary>Answer a Choice question for a single-vector state.</summary>
    public DecisionResult Decide(ReadOnlySpan<float> state, IReadOnlyList<string>? labels = null, double? threshold = null)
    {
        (double[][] logits, string[] names, double temperature, bool calibrated) = Score([[Single(state)]], labels, fields: false);
        return Answer(logits[0], names, temperature, calibrated, threshold);
    }

    /// <summary>Answer a Choice question for each single-vector state.</summary>
    public DecisionResult[] Decide(IReadOnlyList<float[]> states, IReadOnlyList<string>? labels = null, double? threshold = null)
    {
        ArgumentNullException.ThrowIfNull(states);
        (double[][] logits, string[] names, double temperature, bool calibrated) =
            Score(states.Select(state => new[] { Single(state) }).ToArray(), labels, fields: false);
        return logits.Select(values => Answer(values, names, temperature, calibrated, threshold)).ToArray();
    }

    /// <summary>Answer a Choice question for a multi-field state.</summary>
    public DecisionResult DecideFields(IReadOnlyList<float[]> fields, IReadOnlyList<string>? labels = null, double? threshold = null)
    {
        (double[][] logits, string[] names, double temperature, bool calibrated) = Score([FieldStates(fields)], labels, fields: true);
        return Answer(logits[0], names, temperature, calibrated, threshold);
    }

    private (double[][] Logits, string[] Labels, double Temperature, bool Calibrated) Score(float[][][] rows,
        IReadOnlyList<string>? labels, bool fields)
    {
        if (fields != Fields)
            throw new ArgumentException(Fields ? "This family requires multi-field states." : "This family was registered with single-vector states.");
        string[] names = labels?.ToArray() ?? _labels;
        if (names.Length is < 1 or > 256 || names.Distinct(StringComparer.Ordinal).Count() != names.Length)
            throw new ArgumentException("Ask 1..256 distinct family labels.", nameof(labels));
        int[] subset = names.Select(label => label is not null && _index.TryGetValue(label, out int i) ? i
            : throw new ArgumentException("Options must belong to the family.", nameof(labels))).ToArray();
        if (subset.Length == 2 && K2Fallback)
        {
            PreparedQuestion prepared = _model.Prepare(_question, subset.Select(i => new VennOption(_labels[i], _options[i])).ToArray());
            double[][] fallback = rows.Select(row =>
            {
                float[] state = row.Length == 1 && !fields ? row[0] : Mean(row);
                return Array.ConvertAll(prepared.Logits(state), value => (double)value);
            }).ToArray();
            return (fallback, names, _model.Temperature, false);
        }
        FamilyData data = CreateData(rows, rows.Length == 0 ? 1 : rows[0].Length, Fields);
        var episodes = new FamilyTrainer.Episodes(Enumerable.Range(0, rows.Length).ToArray(),
            Enumerable.Repeat(subset, rows.Length).ToArray(), new int[rows.Length]);
        return (FamilyTrainer.Predict(data, _scorer, _constants, episodes), names, Temperature, Calibrated);
    }

    private FamilyData CreateData(float[][][] rows, int fieldCount, bool multiField)
    {
        if (rows.Any(row => row.Length != fieldCount))
            throw new ArgumentException("Every multi-field state in a batch needs the same field count.");
        return new FamilyData(_universal, _basis, _question, _options, rows, fieldCount, multiField);
    }

    private static DecisionResult Answer(double[] logits, string[] labels, double temperature, bool calibrated, double? threshold)
    {
        if (threshold is not null && (!double.IsFinite(threshold.Value) || threshold < 0 || threshold > 1))
            throw new ArgumentOutOfRangeException(nameof(threshold));
        double[] p = Calibration.Probabilities([logits], temperature)[0];
        int best = 0;
        for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
        var probabilities = new Dictionary<string, double>(p.Length, StringComparer.Ordinal);
        for (int i = 0; i < labels.Length; i++) probabilities.Add(labels[i], p[i]);
        probabilities.Add("none", p[^1]);
        string answer = best == labels.Length || (threshold is not null && p[best] < threshold) ? "none" : labels[best];
        return new DecisionResult(answer, probabilities, p[best], calibrated);
    }

    private static float[] Single(ReadOnlySpan<float> state)
    {
        var normalized = new float[D];
        VectorMath.ValidateAndNormalize(state, normalized, D, nameof(state));
        return normalized;
    }

    private static float[][] FieldStates(IReadOnlyList<float[]> fields)
    {
        ArgumentNullException.ThrowIfNull(fields);
        if (fields.Count is < 1 or > 512) throw new ArgumentException("Multi-field states need 1..512 fields.", nameof(fields));
        return fields.Select(field => VectorMath.ValidateAndCopy(field, D, nameof(fields))).ToArray();
    }

    private static float[] Mean(float[][] fields)
    {
        var mean = new float[D];
        for (int i = 0; i < D; i++)
        {
            double sum = 0;
            foreach (float[] field in fields) sum += field[i];
            mean[i] = (float)(sum / fields.Length);
        }
        return mean;
    }

    internal static string Hash(float[][] fields)
    {
        byte[] bytes = new byte[fields.Length * D * sizeof(float)];
        for (int f = 0; f < fields.Length; f++)
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(fields[f].AsSpan()).CopyTo(bytes.AsSpan(f * D * sizeof(float)));
        return Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    }

    private static JsonNode Vector(float[] values) => new JsonArray(values.Select(value => (JsonNode)(double)value).ToArray());

    private static float[] ReadVector(JsonNode node, string name)
        => VectorMath.ValidateAndCopy(node.AsArray().Select(value => (float)value!.GetValue<double>()).ToArray(), D, name);
}
