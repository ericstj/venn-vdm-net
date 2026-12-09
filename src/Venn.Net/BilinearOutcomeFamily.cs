using System.Text.Json;

namespace VennNet;

/// <summary>A bilinear outcome family that can be exchanged with upstream's PyTorch format.</summary>
public sealed class BilinearOutcomeFamily
{
    private readonly Dictionary<string, object?> _memoryQuestion;
    private readonly Dictionary<string, object?> _report;

    /// <summary>Create a portable family from a trained head and its representation.</summary>
    public BilinearOutcomeFamily(BilinearOutcomeHead head, VectorTag tag, OutcomeTrainingObjective objective,
        bool minimize = false, int k = 11, bool exactMatch = false, double? unsupportedValue = null,
        OutcomeHeadTrainingReport? report = null)
    {
        Head = head ?? throw new ArgumentNullException(nameof(head));
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        if (head.StateDimensions != tag.Dimensions) throw new ArgumentException("The tag does not match the head's state dimensions.", nameof(tag));
        if (head.OptionDimensions > 65536 || head.Labels.Any(label => label == "none"))
            throw new ArgumentException("The head is not valid for an outcome family.", nameof(head));
        if (!Enum.IsDefined(objective)) throw new ArgumentOutOfRangeException(nameof(objective));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        if (unsupportedValue is not null && !double.IsFinite(unsupportedValue.Value)) throw new ArgumentOutOfRangeException(nameof(unsupportedValue));
        if (report is not null && (report.Objective != objective || report.Minimize != minimize))
            throw new ArgumentException("The training report does not match the family objective and goal.", nameof(report));
        Objective = objective;
        Minimize = minimize;
        K = k;
        ExactMatch = exactMatch;
        UnsupportedValue = unsupportedValue;
        _memoryQuestion = new Dictionary<string, object?> { ["k"] = k, ["exact_match"] = exactMatch, ["unsupported_value"] = unsupportedValue };
        _report = MakeReport(head, report);
        Report = JsonSerializer.SerializeToElement(_report);
    }

    private BilinearOutcomeFamily(BilinearOutcomeHead head, VectorTag tag, OutcomeTrainingObjective objective,
        bool minimize, int k, bool exactMatch, double? unsupportedValue, Dictionary<string, object?> memoryQuestion,
        Dictionary<string, object?> report)
        : this(head, tag, objective, minimize, k, exactMatch, unsupportedValue)
    {
        _memoryQuestion = CloneMetadata(memoryQuestion);
        _report = CloneMetadata(report);
        Report = JsonSerializer.SerializeToElement(_report);
    }

    /// <summary>The trained or imported head.</summary>
    public BilinearOutcomeHead Head { get; }
    /// <summary>The state-vector representation used by the head.</summary>
    public VectorTag Tag { get; }
    /// <summary>The training objective.</summary>
    public OutcomeTrainingObjective Objective { get; }
    /// <summary>Whether the original policy minimized outcomes.</summary>
    public bool Minimize { get; }
    /// <summary>The number of nearest cases used to derive the training policy.</summary>
    public int K { get; }
    /// <summary>Whether exact matching was used to derive the training policy.</summary>
    public bool ExactMatch { get; }
    /// <summary>The prior utility for options without evidence, if supplied.</summary>
    public double? UnsupportedValue { get; }
    /// <summary>The saved training report, which may be empty when no report was supplied.</summary>
    public JsonElement Report { get; }

    /// <summary>Score a state as supplied, after checking its representation.</summary>
    public double[] Scores(ReadOnlySpan<float> state, VectorTag tag)
    {
        CheckTag(tag);
        return Head.Scores(state);
    }

    /// <summary>Select the option with the highest score.</summary>
    public string Decide(ReadOnlySpan<float> state, VectorTag tag)
    {
        CheckTag(tag);
        return Head.Decide(state);
    }

    /// <summary>Save a CPU float32 PyTorch outcome-family archive readable by upstream Venn.</summary>
    public void Save(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        BilinearOutcomeHead.Artifact artifact = Head.ExportArtifact();
        var state = new Dictionary<string, object?>
        {
            ["bias"] = new TorchArchive.Tensor([artifact.Bias], []),
            ["left.weight"] = new TorchArchive.Tensor(artifact.Left, [artifact.Rank, artifact.StateDimensions]),
            ["right.weight"] = new TorchArchive.Tensor(artifact.Right, [artifact.Rank, artifact.OptionDimensions])
        };
        var payload = new Dictionary<string, object?>
        {
            ["state_dict"] = state,
            ["options"] = artifact.Labels.Cast<object?>().ToList(),
            ["option_vectors"] = new TorchArchive.Tensor(artifact.Options, [artifact.Labels.Length, artifact.OptionDimensions]),
            ["tag"] = new Dictionary<string, object?>
            {
                ["profile"] = Tag.Profile,
                ["revision"] = Tag.Revision,
                ["representation"] = Tag.Representation,
                ["dimensions"] = Tag.Dimensions,
                ["fields"] = Tag.Fields.Cast<object?>().ToList()
            },
            ["objective"] = Objective == OutcomeTrainingObjective.BehaviorCloning ? "bc" : "awr",
            ["goal"] = Minimize ? "minimize" : "maximize",
            ["rank"] = artifact.Rank,
            ["memory_question"] = _memoryQuestion,
            ["report"] = _report
        };
        string destination = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
        string temporary = destination + "." + Guid.NewGuid().ToString("N") + ".tmp";
        bool created = false;
        try
        {
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                created = true;
                TorchArchive.Save(stream, payload);
                stream.Flush(flushToDisk: true);
            }
            File.Move(temporary, destination, overwrite: true);
        }
        catch
        {
            if (created) File.Delete(temporary);
            throw;
        }
    }

    /// <summary>Load an upstream outcome-family archive without executing pickle code.</summary>
    /// <remarks>Only the protocol-2, CPU float32 tensor format written by upstream is supported.</remarks>
    public static BilinearOutcomeFamily Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        try
        {
            Dictionary<string, object?> payload = TorchArchive.Load(path);
            Dictionary<string, object?> state = Dictionary(payload, "state_dict");
            Dictionary<string, object?> tagValues = Dictionary(payload, "tag");
            Dictionary<string, object?> memory = Dictionary(payload, "memory_question");
            Dictionary<string, object?> report = Dictionary(payload, "report");
            string[] labels = Strings(payload, "options"), fields = Strings(tagValues, "fields");
            var tag = new VectorTag(String(tagValues, "profile"), String(tagValues, "revision"),
                String(tagValues, "representation"), Integer(tagValues, "dimensions"), fields);
            int rank = Integer(payload, "rank");
            TorchArchive.Tensor left = Tensor(state, "left.weight"), right = Tensor(state, "right.weight"),
                bias = Tensor(state, "bias"), options = Tensor(payload, "option_vectors");
            if (state.Count != 3 || left.Shape.Length != 2 || right.Shape.Length != 2 ||
                options.Shape.Length != 2 || bias.Shape.Length != 0 || bias.Values.Length != 1 ||
                left.Shape[0] != rank || left.Shape[1] != tag.Dimensions || right.Shape[0] != rank ||
                options.Shape[0] != labels.Length || options.Shape[1] != right.Shape[1])
                throw new InvalidDataException("Invalid outcome-family tensor shapes.");
            var artifact = new BilinearOutcomeHead.Artifact(labels, tag.Dimensions, right.Shape[1], rank,
                options.Values, left.Values, right.Values, bias.Values[0]);
            BilinearOutcomeHead head = BilinearOutcomeHead.ImportArtifact(artifact);
            OutcomeTrainingObjective objective = String(payload, "objective") switch
            {
                "bc" => OutcomeTrainingObjective.BehaviorCloning,
                "awr" => OutcomeTrainingObjective.AdvantageWeightedRegression,
                _ => throw new InvalidDataException("Invalid outcome-family objective.")
            };
            bool minimize = String(payload, "goal") switch
            {
                "minimize" => true,
                "maximize" => false,
                _ => throw new InvalidDataException("Invalid outcome-family goal.")
            };
            int k = Integer(memory, "k");
            bool exactMatch = memory.TryGetValue("exact_match", out object? exact) && exact is bool flag ? flag :
                throw new InvalidDataException("Invalid outcome-family exact-match setting.");
            if (!memory.TryGetValue("unsupported_value", out object? value))
                throw new InvalidDataException("Missing outcome-family unsupported-value setting.");
            double? unsupported = value switch
            {
                null => null,
                int integer => integer,
                long integer => integer,
                double number when double.IsFinite(number) => number,
                _ => throw new InvalidDataException("Invalid outcome-family unsupported value.")
            };
            return new BilinearOutcomeFamily(head, tag, objective, minimize, k, exactMatch, unsupported, memory, report);
        }
        catch (Exception error) when (error is ArgumentException or OverflowException or JsonException)
        {
            throw new InvalidDataException("Invalid outcome-family archive.", error);
        }
    }

    private void CheckTag(VectorTag tag)
    {
        ArgumentNullException.ThrowIfNull(tag);
        if (!Tag.Matches(tag)) throw new ArgumentException("Vector representation does not match the family.", nameof(tag));
    }

    private static Dictionary<string, object?> MakeReport(BilinearOutcomeHead head, OutcomeHeadTrainingReport? report)
    {
        if (report is null) return new Dictionary<string, object?>();
        var metadata = new Dictionary<string, object?>
        {
            ["parameters"] = head.ParameterCount,
            ["rank"] = head.Rank,
            ["epochs"] = report.Epochs,
            ["early_stop_history"] = report.ValidationLosses.Cast<object?>().ToList(),
            ["losses"] = new Dictionary<string, object?>
            {
                ["train"] = report.TrainLoss,
                ["early_stop"] = report.ValidationLoss,
                ["report"] = report.ReportLoss,
                ["report_agreement_with_labels"] = report.ReportAgreementWithLabels,
                ["report_agreement_with_stored_option"] = report.ReportAgreementWithStoredOption
            },
            ["records"] = new Dictionary<string, object?>
            {
                ["total"] = report.TotalRecords,
                ["train"] = report.TrainRecords,
                ["early_stop"] = report.ValidationRecords,
                ["report"] = report.ReportRecords
            },
            ["weighted"] = report.Objective == OutcomeTrainingObjective.AdvantageWeightedRegression,
            ["warm_start"] = false,
            ["labels"] = new Dictionary<string, object?>
            {
                ["objective"] = report.Objective == OutcomeTrainingObjective.BehaviorCloning ? "bc" : "awr",
                ["tau"] = report.Tau,
                ["store_greedy_agreement_with_stored_option"] = report.StoreGreedyAgreementWithStoredOption
            }
        };
        if (report.MuonLearningRate is { } rate)
            metadata["hyperparameters"] = new Dictionary<string, object?> { ["optimizer"] = "muon", ["muon_lr"] = rate };
        return metadata;
    }

    private static Dictionary<string, object?> CloneMetadata(Dictionary<string, object?> source)
    {
        var ancestors = new HashSet<object>(ReferenceEqualityComparer.Instance);
        int count = 0;
        long characters = 0;
        object? Copy(object? value, int depth)
        {
            if (++count > 50_000 || depth > 32) throw new InvalidDataException("Outcome-family metadata is too complex.");
            if (value is string text)
            {
                characters += text.Length;
                if (characters > 4 * 1024 * 1024) throw new InvalidDataException("Outcome-family metadata is too large.");
                return text;
            }
            if (value is null or bool or int or long or double) return value;
            if (!ancestors.Add(value)) throw new InvalidDataException("Outcome-family metadata contains a cycle.");
            object result = value switch
            {
                Dictionary<string, object?> dictionary => dictionary.ToDictionary(pair => (string)Copy(pair.Key, depth + 1)!, pair => Copy(pair.Value, depth + 1), StringComparer.Ordinal),
                List<object?> list => list.Select(item => Copy(item, depth + 1)).ToList(),
                object?[] tuple => tuple.Select(item => Copy(item, depth + 1)).ToList(),
                _ => throw new InvalidDataException("Unsupported outcome-family metadata.")
            };
            ancestors.Remove(value);
            return result;
        }
        return (Dictionary<string, object?>)Copy(source, 0)!;
    }

    private static Dictionary<string, object?> Dictionary(Dictionary<string, object?> values, string name)
        => values.TryGetValue(name, out object? value) && value is Dictionary<string, object?> result ? result :
            throw new InvalidDataException($"Missing outcome-family {name}.");
    private static TorchArchive.Tensor Tensor(Dictionary<string, object?> values, string name)
        => values.TryGetValue(name, out object? value) && value is TorchArchive.Tensor result ? result :
            throw new InvalidDataException($"Missing outcome-family {name} tensor.");
    private static string String(Dictionary<string, object?> values, string name)
        => values.TryGetValue(name, out object? value) && value is string result ? result :
            throw new InvalidDataException($"Missing outcome-family {name} string.");
    private static int Integer(Dictionary<string, object?> values, string name)
        => values.TryGetValue(name, out object? value) ? TorchArchive.Integer(value) :
            throw new InvalidDataException($"Missing outcome-family {name} integer.");
    private static string[] Strings(Dictionary<string, object?> values, string name)
    {
        if (!values.TryGetValue(name, out object? value) || value is not List<object?> items || items.Any(item => item is not string))
            throw new InvalidDataException($"Invalid outcome-family {name} list.");
        return items.Cast<string>().ToArray();
    }
}
