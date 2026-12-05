using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

internal static class VennChoiceRegistration
{
    internal static async Task<JsonObject> RegisterAsync(string name, JsonObject request, VennDecisionsApi api,
        VennIndexService indexes, CancellationToken cancellationToken)
    {
        string? form = Text(request["form"]);
        if (request["form"] is not null && form is null || form is not (null or "residual" or "linear"))
            throw Error("family_form", "Choice families use form residual or linear");
        if (request["examples"] is not JsonArray examples || request["options"] is not JsonArray options || request["instructions_vec"] is null)
            throw Error("family_fields", "Provide examples, options and instructions_vec");
        if (examples.Count is < 10 or > 100_000) throw Error("family_examples", "Register 10..100000 examples");
        if (options.Count is < 2 or > 256) throw Error("family_options", "Provide 2..256 options");
        try
        {
            var pending = new List<(float[][] Rows, int Index, string Text)>();
            (float[][] question, bool questionFields) = Resolve(request["instructions_vec"], pending);
            if (questionFields) throw Error("instructions", "Instructions must be one vector");
            var labels = new string[options.Count];
            var optionVectors = new float[options.Count][][];
            for (int i = 0; i < options.Count; i++)
            {
                if (options[i] is not JsonObject option || Text(option["label"]) is not { Length: > 0 } label || option["vector"] is null)
                    throw Error("family_options", "Options need labels and vectors");
                labels[i] = label;
                (float[][] value, bool fields) = Resolve(option["vector"], pending);
                if (fields) throw Error("family_options", "Each option must be one vector");
                optionVectors[i] = value;
            }
            var rows = new (string Label, string? Group, float[][] Vectors, bool Fields)[examples.Count];
            for (int i = 0; i < examples.Count; i++)
            {
                if (examples[i] is not JsonObject row || Text(row["label"]) is not { Length: > 0 } label)
                    throw Error("family_examples", "Every example needs a state and label");
                string? group = Text(row["group_id"]);
                if (row["group_id"] is not null && group is null) throw Error("family_examples", "Group IDs must be strings");
                (float[][] vectors, bool fields) = Resolve(row["state"], pending);
                rows[i] = (label, group, vectors, fields);
            }
            if (pending.Count > 0)
            {
                float[][] embedded = await api.EmbedAsync(pending.Select(item => item.Text).ToArray(), cancellationToken).ConfigureAwait(false);
                if (embedded is null || embedded.Length != pending.Count) throw new InvalidDataException("The embedding generator returned an invalid batch.");
                for (int i = 0; i < embedded.Length; i++) pending[i].Rows[pending[i].Index] = embedded[i];
            }
            VennOption[] registered = labels.Select((label, i) => new VennOption(label, optionVectors[i][0])).ToArray();
            FamilyExample[] training = rows.Select(row => row.Fields ? new FamilyExample(row.Label, row.Vectors, row.Group) :
                new FamilyExample(row.Label, row.Vectors[0], row.Group)).ToArray();
            JsonObject? cv = request["cv"] is null ? null : request["cv"] as JsonObject ?? throw Error("family_cv", "CV must be an object");
            if (cv is not null && cv.Any(pair => pair.Key is not ("folds" or "max_epochs")))
                throw Error("family_cv", "CV accepts folds and max_epochs");
            JsonObject? split = request["split"] is null ? null : request["split"] as JsonObject ?? throw Error("family_split", "Split must be an object");
            if (split is not null && split.Any(pair => pair.Key is not ("train" or "selection" or "report")))
                throw Error("family_split", "Split accepts train, selection and report");
            JsonNode? classWeight = request["class_weight"];
            bool balanced = Text(classWeight) == "balanced";
            Dictionary<string, double>? classWeights = classWeight is JsonObject weights ? weights.Deserialize<Dictionary<string, double>>() : null;
            if (classWeight is not null && !balanced && classWeights is null)
                throw Error("family_class_weight", "Class weight must be balanced or a label-to-weight object");
            var settings = new ResidualFamilyOptions
            {
                Seed = request["seed"]?.GetValue<int>() ?? 0,
                Folds = cv?["folds"]?.GetValue<int>() ?? 5,
                MaxEpochs = cv?["max_epochs"]?.GetValue<int>() ?? 24,
                BalancedClassWeights = balanced,
                ClassWeights = classWeights,
                Train = split is null ? null : split["train"]?.Deserialize<int[]>() ?? [],
                Selection = split is null ? null : split["selection"]?.Deserialize<int[]>() ?? [],
                Report = split is null ? null : split["report"]?.Deserialize<int[]>() ?? [],
            };
            if (form == "linear")
            {
                if (settings.MaxEpochs is < 1 or > 100) throw Error("family_cv", "Use 1..100 max_epochs");
                var linearSettings = new LinearFamilyOptions
                {
                    Seed = settings.Seed,
                    Folds = settings.Folds,
                    BalancedClassWeights = settings.BalancedClassWeights,
                    ClassWeights = settings.ClassWeights,
                    Train = settings.Train,
                    Selection = settings.Selection,
                    Report = settings.Report,
                };
                LinearChoiceFamily linear = await Task.Run(() => LinearChoiceFamily.Fit(name, question[0], registered, training, linearSettings), cancellationToken).ConfigureAwait(false);
                cancellationToken.ThrowIfCancellationRequested();
                indexes.SaveFamily(linear);
                return linear.Report;
            }
            ResidualChoiceFamily family = await Task.Run(() => ResidualChoiceFamily.Fit(api.Model, name, question[0], registered, training, settings), cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            indexes.SaveFamily(family);
            return family.Report;
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException or ArgumentException or OverflowException)
        {
            throw Error("family_examples", error.Message);
        }
    }

    private static (float[][] Vectors, bool Fields) Resolve(JsonNode? value, List<(float[][] Rows, int Index, string Text)> pending)
    {
        if (value is JsonObject obj)
        {
            if (obj["revision"] is not null && Text(obj["revision"]) != VectorTag.Venn1Revision)
                throw Error("embedder_revision", "Use the pinned reader revision");
            if (obj.ContainsKey("texts") || obj.ContainsKey("vectors"))
            {
                if (new[] { "texts", "vectors", "text", "vector", "image", "audio" }.Count(obj.ContainsKey) != 1)
                    throw Error("state_shape", "Provide one kind of state");
                if (obj.ContainsKey("texts"))
                {
                    if (obj["texts"] is not JsonArray texts || texts.Any(item => Text(item) is null))
                        throw Error("family_state", "Provide text fields");
                    return ResolveFields(texts, pending);
                }
                if (obj["vectors"] is not JsonArray vectors || vectors.Any(item => item is not JsonArray))
                    throw Error("family_state", "Provide vector fields");
                return ResolveFields(vectors, pending);
            }
        }
        if (value is JsonArray array && array.Count > 0 && array[0] is JsonArray) return ResolveFields(array, pending);
        var single = new float[1][];
        ResolveOne(value, single, 0, pending);
        return (single, false);
    }

    private static (float[][] Vectors, bool Fields) ResolveFields(JsonArray values, List<(float[][] Rows, int Index, string Text)> pending)
    {
        if (values.Count is < 1 or > 512) throw Error("family_state", "Provide 1..512 fields");
        var result = new float[values.Count][];
        for (int i = 0; i < result.Length; i++) ResolveOne(values[i], result, i, pending);
        return (result, true);
    }

    private static void ResolveOne(JsonNode? value, float[][] rows, int index, List<(float[][] Rows, int Index, string Text)> pending)
    {
        if (value is JsonObject obj && obj["revision"] is not null && Text(obj["revision"]) != VectorTag.Venn1Revision)
            throw Error("embedder_revision", "Use the pinned reader revision");
        string? text = Text(value) ?? (value is JsonObject item ? Text(item["text"]) : null);
        if (text is null) rows[index] = VennIndexService.Vector(value);
        else pending.Add((rows, index, text));
    }

    private static string? Text(JsonNode? node) => node is JsonValue json && json.TryGetValue<string>(out string? value) ? value : null;
    private static VennDecisionApiException Error(string code, string message) => new(code, message, 422);
}
