using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

internal static class VennFamilyRegistration
{
    internal static async Task<JsonObject> RegisterAsync(string name, JsonObject request, VennDecisionsApi api,
        VennIndexService indexes, CancellationToken cancellationToken)
    {
        if (string.IsNullOrEmpty(name) || name.Length > 128)
            throw Error("family_name", "Family name must contain 1..128 characters");
        string? objective = Text(request["objective"]);
        if (request["objective"] is not null && objective is null) throw Error("family_objective", "Use objective choice or regress");
        if (objective is null or "choice")
            return await VennChoiceRegistration.RegisterAsync(name, request, api, indexes, cancellationToken).ConfigureAwait(false);
        if (objective != "regress") throw Error("family_objective", "Use objective choice or regress");
        string form = Text(request["form"]) ?? "ridge";
        if (request["form"] is not null && Text(request["form"]) is null) throw Error("family_form", "Use ridge or kernel_ridge");
        if (form is not ("ridge" or "kernel_ridge")) throw Error("family_form", "Use ridge or kernel_ridge");
        string promptName = Text(request["prompt"]) ?? "Classification";
        if (request["prompt"] is not null && Text(request["prompt"]) is null ||
            !Enum.TryParse(promptName, out EmbeddingPrompt prompt) || !Enum.IsDefined(prompt) || Enum.GetName(prompt) != promptName)
            throw Error("embed_prompt", "Use Classification, SentenceSimilarity or Clustering");
        try
        {
            string[] inputs = request["inputs"] is null ? [] : request["inputs"]!.Deserialize<string[]>()!;
            if (inputs is null || inputs.Any(input => input is not ("log_words" or "log_chars")) || inputs.Distinct().Count() != inputs.Length)
                throw Error("family_inputs", "Inputs must be distinct names from log_words and log_chars");
            bool textOnly = prompt != EmbeddingPrompt.Classification || inputs.Length > 0;
            bool examplesProvided = request["examples"] is not null;
            bool storeProvided = request["from_store"] is not null;
            if (examplesProvided == storeProvided) throw Error("family_examples", "Provide either examples or from_store");
            if (textOnly && storeProvided) throw Error("family_inputs", "Prompt and inputs require text examples");
            float[][] vectors;
            double[] targets;
            string[]? texts = null;
            string target;
            JsonObject source;
            if (examplesProvided)
            {
                target = Text(request["target"]) ?? throw Error("family_target", "Name the numeric target field");
                if (target.Length == 0) throw Error("family_target", "Name the numeric target field");
                if (request["examples"] is not JsonArray examples || examples.Count is < 10 or > 1_000_000)
                    throw Error("family_examples", "Register 10..1000000 examples");
                vectors = new float[examples.Count][];
                targets = new double[examples.Count];
                var pending = new List<string>();
                var positions = new List<int>();
                if (textOnly) texts = new string[examples.Count];
                for (int i = 0; i < examples.Count; i++)
                {
                    if (examples[i] is not JsonObject row || !Number(row[target], out targets[i]))
                        throw Error("family_examples", "Every example needs a state and a finite numeric target");
                    JsonNode? state = row["state"];
                    string? text = Text(state) ?? (state is JsonObject obj ? Text(obj["text"]) : null);
                    if (text is not null)
                    {
                        pending.Add(text);
                        positions.Add(i);
                        if (texts is not null) texts[i] = text;
                    }
                    else if (textOnly) throw Error("family_state", "Prompt and inputs require text states");
                    else vectors[i] = VennIndexService.Vector(state);
                }
                if (pending.Count > 0)
                {
                    float[][] embedded = await api.EmbedAsync(pending, prompt, cancellationToken).ConfigureAwait(false);
                    if (embedded is null || embedded.Length != pending.Count)
                        throw new InvalidDataException("The embedding generator returned an invalid batch.");
                    for (int i = 0; i < positions.Count; i++) vectors[positions[i]] = embedded[i];
                }
                source = new JsonObject { ["kind"] = "examples", ["rows"] = targets.Length, ["target"] = target };
            }
            else
            {
                string handle = Text(request["from_store"]) ?? throw Error("family_store", "Unknown index handle", 404);
                VennIndexService.Index index;
                try { index = indexes.GetIndex(handle); }
                catch (VennDecisionApiException) { throw Error("family_store", "Unknown index handle", 404); }
                if (index.Outcomes is null) throw Error("family_store", "The index has no outcomes");
                vectors = index.Vectors;
                targets = new double[index.Outcomes.Length];
                for (int i = 0; i < targets.Length; i++)
                    if (!Number(index.Outcomes[i], out targets[i])) throw Error("family_store", "Index outcomes must be finite numbers");
                target = "outcome";
                source = new JsonObject { ["kind"] = "index", ["handle"] = handle, ["rows"] = targets.Length, ["target"] = target };
            }
            JsonObject? cv = request["cv"] is null ? null : request["cv"] as JsonObject ?? throw Error("family_cv", "CV must be an object");
            JsonObject? split = request["split"] is null ? null : request["split"] as JsonObject ?? throw Error("family_split", "Split must be an object");
            var settings = new RegressionFamilyOptions
            {
                Form = form == "ridge" ? RegressionForm.Ridge : RegressionForm.KernelRidge,
                Seed = request["seed"]?.GetValue<int>() ?? 0,
                Folds = cv?["folds"]?.GetValue<int>() ?? 5,
                Repeats = cv?["repeats"]?.GetValue<int>() ?? 3,
                Alphas = request["alphas"]?.Deserialize<double[]>(),
                Prompt = promptName,
                Inputs = inputs,
                Texts = texts,
                Target = target,
                Source = source,
                Train = split is null ? null : split["train"]?.Deserialize<int[]>() ?? [],
                Selection = split is null ? null : split["selection"]?.Deserialize<int[]>() ?? [],
                Report = split is null ? null : split["report"]?.Deserialize<int[]>() ?? [],
            };
            RegressionFamily family = await Task.Run(() => RegressionFamily.Fit(name, vectors, targets, settings), cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            indexes.SaveFamily(family);
            return family.Report;
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException or ArgumentException or OverflowException)
        {
            throw Error("family_examples", error.Message);
        }
    }

    private static bool Number(JsonNode? node, out double result)
    {
        result = 0;
        return node is JsonValue json && (VennDecisionsApi.TryNumber(json, out result) ||
            json.TryGetValue<string>(out string? text) && double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out result)) &&
            double.IsFinite(result);
    }

    private static string? Text(JsonNode? node) => node is JsonValue json && json.TryGetValue<string>(out string? value) ? value : null;
    private static VennDecisionApiException Error(string code, string message, int status = 422) => new(code, message, status);
}
