using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>A linear Choice family that can be exchanged with the upstream Venn registry.</summary>
public sealed class LinearChoiceFamily
{
    private readonly float[] _instructions;
    private readonly IReadOnlyList<string> _labels;

    /// <summary>Create an uncalibrated family for the pinned venn-1 reader.</summary>
    public LinearChoiceFamily(string name, LinearChoiceHead head, ReadOnlySpan<float> instructions, double temperature = 1)
        : this(name, head, instructions, temperature, calibrated: false)
    {
    }

    private LinearChoiceFamily(string name, LinearChoiceHead head, ReadOnlySpan<float> instructions,
        double temperature, bool calibrated)
    {
        if (string.IsNullOrEmpty(name) || name.Length > 128)
            throw new ArgumentException("Family names must contain 1..128 characters.", nameof(name));
        ArgumentNullException.ThrowIfNull(head);
        if (head.Dimensions != VennModel.Dimensions)
            throw new ArgumentException("A venn-1 family requires 768-dimensional vectors.", nameof(head));
        if (!double.IsFinite(temperature) || temperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(temperature));
        Name = name;
        Head = head;
        _instructions = VectorMath.ValidateAndCopy(instructions, VennModel.Dimensions, nameof(instructions));
        _labels = Array.AsReadOnly(head.Options.Select(option => option.Label).ToArray());
        Temperature = temperature;
        Calibrated = calibrated;
    }

    /// <summary>The registered family name.</summary>
    public string Name { get; }
    /// <summary>The trained linear head.</summary>
    public LinearChoiceHead Head { get; }
    /// <summary>The registered option labels in score order.</summary>
    public IReadOnlyList<string> Labels => _labels;
    /// <summary>The family's question vector.</summary>
    public float[] Instructions => (float[])_instructions.Clone();
    /// <summary>The family's decision temperature.</summary>
    public double Temperature { get; }
    /// <summary>Whether the upstream registration marked this family as calibrated.</summary>
    public bool Calibrated { get; }

    /// <summary>Score a state as supplied, matching upstream family inference.</summary>
    /// <remarks>Unlike <see cref="LinearChoiceHead.Logits"/>, this does not normalize the state.</remarks>
    public double[] Logits(ReadOnlySpan<float> state) => Head.RawLogits(state);

    /// <summary>Answer using the saved temperature and calibration status.</summary>
    /// <remarks>The state is scored as supplied, so use unit vectors when that is how the head was trained.</remarks>
    public DecisionResult Decide(ReadOnlySpan<float> state, IReadOnlyList<string>? labels = null, double? threshold = null)
        => Head.DecideRaw(state, labels ?? _labels, Temperature, threshold) with { Calibrated = Calibrated };

    /// <summary>Save the upstream-compatible JSON and NumPy files in a family registry directory.</summary>
    /// <returns>The path to the family metadata JSON file.</returns>
    public string Save(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        IReadOnlyList<VennOption> options = Head.Options;
        var metadata = new Dictionary<string, object?>
        {
            ["name"] = Name,
            ["form"] = "linear",
            ["labels"] = _labels,
            ["options"] = options.Select(option => option.Vector).ToArray(),
            ["question"] = _instructions,
            ["fields"] = false,
            ["k2_fallback"] = false,
            ["temperature"] = Temperature,
            ["calibrated"] = Calibrated,
            ["profile"] = "venn-1",
            ["revision"] = VectorTag.Venn1Revision,
        };
        if (Head.C > 0) metadata["settings"] = new Dictionary<string, double> { ["C"] = Head.C };
        if (Head.Iterations > 0) metadata["dotnet_iterations"] = Head.Iterations;
        JsonObject node = JsonSerializer.SerializeToNode(metadata)!.AsObject();
        return FamilyRegistry.Commit(directory, Name, node, (stem, create) =>
        {
            using FileStream stream = create(stem + ".npz");
            NumpyArchive.WriteLinear(stream, Head.Weights, Head.Bias, _labels.Count, Head.Dimensions);
        });
    }

    /// <summary>Load an upstream linear-family metadata JSON file and its referenced NumPy weights.</summary>
    public static LinearChoiceFamily Load(string metadataPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(metadataPath);
        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(metadataPath));
            JsonElement root = document.RootElement;
            if (root.GetProperty("form").GetString() != "linear" ||
                (root.TryGetProperty("objective", out JsonElement objective) && objective.GetString() == "regress") ||
                (root.TryGetProperty("profile", out JsonElement profile) && profile.GetString() != "venn-1") ||
                root.GetProperty("revision").GetString() != VectorTag.Venn1Revision ||
                root.GetProperty("fields").GetBoolean() || root.GetProperty("k2_fallback").GetBoolean())
                throw new InvalidDataException("Only single-vector venn-1 linear Choice families are supported.");

            string name = root.GetProperty("name").GetString() ?? throw new InvalidDataException("Missing family name.");
            string[] labels = root.GetProperty("labels").EnumerateArray()
                .Select(value => value.GetString() ?? throw new InvalidDataException("Missing option label.")).ToArray();
            if (labels.Length is < 2 or > 256 || labels.Any(label => string.IsNullOrEmpty(label) || label == "none") ||
                labels.Distinct(StringComparer.Ordinal).Count() != labels.Length)
                throw new InvalidDataException("Invalid family option labels.");
            JsonElement optionValues = root.GetProperty("options");
            if (optionValues.GetArrayLength() != labels.Length)
                throw new InvalidDataException("Family options do not match its labels.");
            VennOption[] options = optionValues.EnumerateArray().Select((vector, i) =>
                new VennOption(labels[i], VectorMath.ValidateAndCopy(ReadVector(vector), VennModel.Dimensions, "options"))).ToArray();
            float[] instructions = ReadVector(root.GetProperty("question"));
            double temperature = root.GetProperty("temperature").GetDouble();
            bool calibrated = root.GetProperty("calibrated").GetBoolean();
            double c = 0;
            if (root.TryGetProperty("settings", out JsonElement settings) &&
                settings.TryGetProperty("C", out JsonElement cValue))
            {
                c = cValue.GetDouble();
                if (!double.IsFinite(c) || c <= 0) throw new InvalidDataException("Invalid regularization parameter.");
            }
            int iterations = root.TryGetProperty("dotnet_iterations", out JsonElement count) ? count.GetInt32() : 0;
            if (iterations < 0) throw new InvalidDataException("Invalid iteration count.");
            string weights = root.TryGetProperty("weights", out JsonElement weightsValue)
                ? weightsValue.GetString() ?? throw new InvalidDataException("Missing weights name.")
                : Path.GetFileNameWithoutExtension(metadataPath);
            if (string.IsNullOrEmpty(weights) || weights is "." or ".." ||
                weights.Contains('/') || weights.Contains('\\') || weights.Contains(':') || Path.IsPathRooted(weights))
                throw new InvalidDataException("Invalid family weights name.");
            int suffix = weights.LastIndexOf('.');
            string fileName = (suffix > 0 ? weights[..suffix] : weights) + ".npz";
            string weightsPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(metadataPath))!, fileName);
            (double[] flattened, double[] bias) = NumpyArchive.ReadLinear(weightsPath, labels.Length, VennModel.Dimensions);
            var matrix = new double[labels.Length, VennModel.Dimensions];
            flattened.CopyTo(System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref matrix[0, 0], matrix.Length));
            var head = new LinearChoiceHead(matrix, bias, options, c, iterations);
            return new LinearChoiceFamily(name, head, instructions, temperature, calibrated);
        }
        catch (Exception error) when (error is JsonException or KeyNotFoundException or FormatException or
            InvalidOperationException or ArgumentException or OverflowException)
        {
            throw new InvalidDataException("Invalid linear-family metadata or weights.", error);
        }
    }

    private static float[] ReadVector(JsonElement value)
        => value.EnumerateArray().Select(element => element.GetSingle()).ToArray();
}
