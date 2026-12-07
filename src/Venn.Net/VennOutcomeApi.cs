using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Answers tagged-vector batches using application-owned outcome searches or compiled families.</summary>
public sealed class VennOutcomeApi
{
    private readonly ConcurrentDictionary<string, OutcomeAdapterService> _stores = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, BilinearOutcomeFamily> _families = new(StringComparer.Ordinal);

    /// <summary>Register an adapter and return its opaque store handle. The caller retains ownership.</summary>
    public string RegisterStore(IOutcomeAdapter adapter)
    {
        var service = new OutcomeAdapterService(adapter);
        string handle;
        do handle = Guid.NewGuid().ToString("N"); while (!_stores.TryAdd(handle, service));
        return handle;
    }

    /// <summary>Register a compiled outcome family by name for nearest-outcome questions.</summary>
    public void RegisterFamily(string name, BilinearOutcomeFamily family)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(family);
        if (name.Length > 128) throw new ArgumentOutOfRangeException(nameof(name));
        _families[name] = family;
    }

    /// <summary>Load and register an outcome family archive under the supplied name.</summary>
    public void LoadFamily(string name, string path) => RegisterFamily(name, BilinearOutcomeFamily.Load(path));

    /// <summary>Remove a registered outcome family, if present.</summary>
    public bool DeleteFamily(string name) => _families.TryRemove(name, out _);

    /// <summary>Answer named nearest-outcome questions for tagged vector states.</summary>
    public JsonObject DecideBatch(JsonObject request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.ContainsKey("model") && ReadString(request["model"]) != "venn-1")
            throw new VennOutcomeApiException("decision_model", "Use venn-1");
        if (request["states"] is not JsonArray states || states.Count is < 1 or > 128)
            throw Error("Provide 1..128 tagged states");
        if (request["questions"] is not JsonObject questions || questions.Count is < 1 or > 32)
            throw Error("Provide 1..32 named nearest_outcome questions");
        var vectors = new float[states.Count][];
        VectorTag? tag = null;
        for (int row = 0; row < states.Count; row++)
        {
            if (states[row] is not JsonObject state || state["tag"] is not JsonObject tagJson || state["vector"] is not JsonArray vector)
                throw Error("Every vector needs its complete representation tag");
            VectorTag current;
            try { current = VectorTag.Parse(tagJson); }
            catch (ArgumentException error) { throw Error(error.Message); }
            tag ??= current;
            if (!tag.Matches(current)) throw Error("Vector tag mismatch: re-embed the store; layouts are not interchangeable");
            if (vector.Count != tag.Dimensions) throw Error("Invalid vectors for the representation tag");
            vectors[row] = new float[vector.Count];
            for (int i = 0; i < vector.Count; i++)
            {
                if (!TryNumber(vector[i], out double number) || !double.IsFinite(number) || !float.IsFinite((float)number))
                    throw Error("Invalid vectors for the representation tag");
                vectors[row][i] = (float)number;
            }
            try { VectorMath.ValidateAndCopy(vectors[row], tag.Dimensions, "states"); }
            catch (ArgumentException) { throw Error("Invalid vectors for the representation tag"); }
        }
        double[]? epsilon = null;
        if (request["epsilon"] is not null)
        {
            if (request["epsilon"] is not JsonArray values || values.Count != states.Count)
                throw Error("Provide one exploration probability in [0,1] per state");
            epsilon = new double[values.Count];
            for (int i = 0; i < values.Count; i++)
                if (!TryNumber(values[i], out epsilon[i]) || !double.IsFinite(epsilon[i]) || epsilon[i] < 0 || epsilon[i] > 1)
                    throw Error("Provide one exploration probability in [0,1] per state");
        }
        var answers = Enumerable.Range(0, vectors.Length).Select(_ => new JsonObject()).ToArray();
        foreach ((string name, JsonNode? node) in questions)
        {
            if (string.IsNullOrEmpty(name) || node is not JsonObject question || ReadString(question["type"]) != "nearest_outcome")
                throw Error("Use named nearest_outcome questions");
            if (question["family"] is not null)
            {
                DecideFromFamily(name, question, vectors, tag!, answers, epsilon);
                continue;
            }
            string? handle = ReadString(question["store"]);
            if (handle is null || !_stores.TryGetValue(handle, out OutcomeAdapterService? service))
                throw Error("Unknown app-owned outcome store");
            if (question["options"] is not JsonArray optionsJson)
                throw Error("Invalid options, k, min_support or goal");
            string[] options = optionsJson.Select(item => ReadString(item) ?? "").ToArray();
            int k = ReadInteger(question, "k", 11), minimum = ReadInteger(question, "min_support", 1);
            string goal = question.ContainsKey("goal") ? ReadString(question["goal"]) ?? "" : "maximize";
            if (goal is not ("maximize" or "minimize")) throw Error("Invalid options, k, min_support or goal");
            bool exact = false;
            if (question.ContainsKey("exact_match") &&
                (question["exact_match"] is not JsonValue boolValue || !boolValue.TryGetValue(out exact)))
                throw Error("exact_match must be boolean");
            double? prior = null;
            if (question["unsupported_value"] is not null)
            {
                if (!TryNumber(question["unsupported_value"], out double number) || !double.IsFinite(number))
                    throw Error("Unsupported utility prior must be finite");
                prior = number;
            }
            Dictionary<string, object?>? filters = ReadFilters(question);
            OutcomeResult[] results;
            try { results = service.DecideBatch(vectors, tag!, options, k, minimum, goal == "minimize", filters, exact, prior, epsilon); }
            catch (ArgumentException error) { throw Error(error.Message); }
            catch (NotSupportedException error) { throw Error(error.Message); }
            for (int row = 0; row < results.Length; row++)
            {
                OutcomeResult result = results[row];
                var stats = new JsonObject();
                foreach ((string option, OutcomeStatistics value) in result.Options)
                    stats[option] = new JsonObject
                    {
                        ["mean"] = value.Mean,
                        ["count"] = value.Count,
                        ["spread"] = value.Spread,
                        ["mean_distance"] = value.MeanDistance,
                        ["evidence_ids"] = new JsonArray(value.EvidenceIds.Select(id => (JsonNode?)JsonValue.Create(id)).ToArray()),
                        ["supported"] = value.Supported,
                    };
                answers[row][name] = new JsonObject
                {
                    ["answer"] = result.Answer,
                    ["action"] = result.Action,
                    ["options"] = stats,
                    ["action_probability"] = result.ActionProbability,
                    ["probabilities"] = null,
                    ["confidence"] = null,
                    ["calibrated"] = false,
                    ["goal"] = goal,
                    ["exploratory"] = result.Exploratory,
                    ["read_after_write"] = service.ReadAfterWrite,
                    ["distance"] = service.Distance,
                };
            }
        }
        var rows = new JsonArray();
        for (int row = 0; row < vectors.Length; row++)
            rows.Add(new JsonObject
            {
                ["answers"] = answers[row],
                ["vector"] = new JsonArray(vectors[row].Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()),
                ["vector_tag"] = tag!.ToJsonObject(),
            });
        return new JsonObject { ["results"] = rows, ["vector_tag"] = tag!.ToJsonObject() };
    }

    private void DecideFromFamily(string questionName, JsonObject question, float[][] vectors, VectorTag tag,
        JsonObject[] answers, double[]? epsilon)
    {
        string? familyName = ReadString(question["family"]);
        if (familyName is null || !_families.TryGetValue(familyName, out BilinearOutcomeFamily? family))
            throw Error("Unknown registered family");
        if (!family.Tag.Matches(tag)) throw Error("Vector tag mismatch: re-embed the store; layouts are not interchangeable");

        IReadOnlyList<string> labels = family.Head.Labels;
        if (question.ContainsKey("options"))
        {
            if (question["options"] is not JsonArray options || options.Any(option => ReadString(option) is null) ||
                !options.Select(option => ReadString(option)!).SequenceEqual(labels, StringComparer.Ordinal))
                throw Error("Family options must match the registered options");
        }
        string goal = question.ContainsKey("goal") ? ReadString(question["goal"]) ?? "" : family.Minimize ? "minimize" : "maximize";
        if (goal != (family.Minimize ? "minimize" : "maximize"))
            throw Error("A family answers under the goal it was registered with");

        for (int row = 0; row < vectors.Length; row++)
        {
            double[] scores;
            try { scores = family.Scores(vectors[row], tag); }
            catch (ArgumentException error) { throw Error(error.Message); }
            double maximum = scores.Max();
            int[] greedy = Enumerable.Range(0, scores.Length).Where(index => scores[index] == maximum).ToArray();
            double exploreProbability = epsilon?[row] ?? 0;
            bool exploratory = Random.Shared.NextDouble() < exploreProbability;
            int action = exploratory ? Random.Shared.Next(labels.Count) : greedy[Random.Shared.Next(greedy.Length)];
            answers[row][questionName] = new JsonObject
            {
                ["answer"] = labels[greedy[0]],
                ["action"] = labels[action],
                ["options"] = null,
                ["action_probability"] = exploreProbability / labels.Count +
                    (Array.IndexOf(greedy, action) >= 0 ? (1 - exploreProbability) / greedy.Length : 0),
                ["family"] = familyName,
                ["objective"] = family.Objective == OutcomeTrainingObjective.BehaviorCloning ? "bc" : "awr",
                ["head"] = new JsonArray(scores.Select(score => (JsonNode?)JsonValue.Create(score)).ToArray()),
                ["probabilities"] = null,
                ["confidence"] = null,
                ["calibrated"] = false,
                ["goal"] = goal,
                ["exploratory"] = exploratory,
                ["read_after_write"] = null,
                ["distance"] = null,
            };
        }
    }

    private static Dictionary<string, object?>? ReadFilters(JsonObject question)
    {
        if (!question.ContainsKey("filters")) return null;
        if (question["filters"] is not JsonObject obj) throw Error("Filters must be finite scalar equality predicates");
        var filters = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach ((string key, JsonNode? node) in obj)
        {
            object? value = node switch
            {
                null => null,
                JsonValue json when json.TryGetValue(out string? text) => text,
                JsonValue json when json.TryGetValue(out bool boolean) => boolean,
                JsonValue json when json.TryGetValue(out int integer) => integer,
                JsonValue json when json.TryGetValue(out long integer) => integer,
                JsonValue json when json.TryGetValue(out ulong integer) => integer,
                _ when TryNumber(node, out double number) && double.IsFinite(number) => number,
                _ => throw Error("Filters must be finite scalar equality predicates"),
            };
            filters.Add(key, value);
        }
        try { OutcomeStore.ValidateFilters(filters); }
        catch (ArgumentException) { throw Error("Filters must be finite scalar equality predicates"); }
        return filters;
    }

    private static int ReadInteger(JsonObject obj, string name, int defaultValue)
    {
        if (!obj.ContainsKey(name)) return defaultValue;
        if (obj[name] is JsonValue value && value.TryGetValue(out int result)) return result;
        throw Error("Invalid options, k, min_support or goal");
    }

    private static string? ReadString(JsonNode? node)
        => node is JsonValue value && value.TryGetValue(out string? text) ? text : null;

    private static bool TryNumber(JsonNode? node, out double number)
    {
        if (node is JsonValue value)
        {
            if (value.TryGetValue(out number)) return true;
            if (value.TryGetValue(out float single)) { number = single; return true; }
            if (value.TryGetValue(out long integer)) { number = integer; return true; }
            if (value.TryGetValue(out int small)) { number = small; return true; }
            if (value.TryGetValue(out JsonElement element) && element.ValueKind == JsonValueKind.Number && element.TryGetDouble(out number)) return true;
        }
        number = 0;
        return false;
    }

    private static VennOutcomeApiException Error(string message) => new("outcome_request", message);
}

/// <summary>An outcome batch request error with an HTTP-compatible code.</summary>
public sealed class VennOutcomeApiException(string code, string message) : Exception(message)
{
    /// <summary>Stable error code for the client response.</summary>
    public string Code { get; } = code;
}
