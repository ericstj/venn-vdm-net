using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

internal sealed class VennIndexService(VennDecisionsApi api, VennFamilyService? families = null)
{
    private readonly ConcurrentDictionary<string, Index> _indexes = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, Question> _questions = new(StringComparer.Ordinal);
    private readonly object _familyGate = new();

    internal string RegisterIndex(JsonObject request)
    {
        JsonNode? vectorInput = request["vectors"];
        if (vectorInput is JsonObject vectorObject)
        {
            if (vectorObject["revision"] is not null && Text(vectorObject["revision"]) != VectorTag.Venn1Revision)
                throw Error("embedder_revision", "Use the pinned reader revision");
            vectorInput = vectorObject["vectors"];
        }
        if (vectorInput is not JsonArray vectors || request["ids"] is not JsonArray ids)
            throw Error("index_fields", "Provide vectors and IDs");
        if (vectors.Count is < 1 or > 1_000_000 || ids.Count != vectors.Count ||
            request["outcomes"] is not null && (request["outcomes"] is not JsonArray outcomes || outcomes.Count != vectors.Count))
            throw Error("invalid_index", "Distinct IDs and outcomes must match index rows");
        var parsedIds = new JsonNode[vectors.Count];
        var parsedVectors = new float[vectors.Count][];
        var unique = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < vectors.Count; i++)
        {
            if (ids[i] is not JsonValue id || !unique.Add(IdKey(id)))
                throw Error("invalid_index", "Distinct IDs must match index rows");
            parsedIds[i] = id.DeepClone();
            parsedVectors[i] = Vector(vectors[i]);
            Normalize(parsedVectors[i]);
        }
        JsonNode?[]? parsedOutcomes = (request["outcomes"] as JsonArray)?.Select(outcome => outcome?.DeepClone()).ToArray();
        return Register(new Index(parsedIds, parsedVectors, parsedOutcomes), ids.ToJsonString(),
            request["outcomes"]?.ToJsonString() ?? "null");
    }

    internal string RegisterSequentialIndex(float[][] vectors)
    {
        if (vectors.Length is < 1 or > 1_000_000) throw Error("invalid_index", "Provide 1..1000000 vectors");
        var ids = new JsonNode[vectors.Length];
        for (int i = 0; i < vectors.Length; i++) ids[i] = JsonValue.Create(i)!;
        return Register(new Index(ids, vectors, null), JsonSerializer.Serialize(Enumerable.Range(0, vectors.Length)), "null");
    }

    private string Register(Index index, string ids, string outcomes)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var bytes = new byte[VennModel.Dimensions * sizeof(float)];
        foreach (float[] vector in index.Vectors)
        {
            for (int i = 0; i < vector.Length; i++)
                BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * sizeof(float)), BitConverter.SingleToInt32Bits(vector[i]));
            hash.AppendData(bytes);
        }
        hash.AppendData(Encoding.UTF8.GetBytes(ids));
        hash.AppendData(Encoding.UTF8.GetBytes(outcomes));
        string handle = Convert.ToHexStringLower(hash.GetHashAndReset());
        _indexes[handle] = index;
        return handle;
    }

    internal void DeleteIndex(string handle)
    {
        if (!_indexes.TryRemove(handle, out _)) throw Error("index_handle", "Missing index handle", 404);
    }

    internal Index GetIndex(string? handle)
    {
        if (handle is null || !_indexes.TryGetValue(handle, out Index? index))
            throw Error("index_handle", "Missing index handle", 404);
        return index;
    }

    internal async Task<string> RegisterQuestionAsync(JsonObject request, CancellationToken cancellationToken)
    {
        ValidateQuestionType(request);
        if (families?.GetRegression(Text(request["family"])) is not null)
            throw Error("family_unsupported", "Regression questions do not use option prewarming");
        Question prepared = await PrepareAsync(request, cancellationToken).ConfigureAwait(false);
        JsonObject definition = request.DeepClone().AsObject();
        definition["type"] = "IndexApply";
        definition.Remove("threshold");
        string handle = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(Canonical(definition).ToJsonString())));
        lock (_familyGate)
        {
            if (families?.GetRegression(Text(request["family"])) is not null)
                throw Error("family_unsupported", "Regression questions do not use option prewarming");
            _ = families?.GetChoice(prepared.Family, api.Model)?.Bind(prepared.Instructions, prepared.Options);
            _questions[handle] = prepared with { Definition = definition };
        }
        return handle;
    }

    internal void SaveFamily(RegressionFamily family)
    {
        lock (_familyGate)
        {
            if (_questions.Values.Any(question => question.Family == family.Name))
                throw Error("family_questions", "Prepared option questions cannot use a regression family");
            families!.Save(family);
        }
    }

    internal void SaveFamily(ResidualChoiceFamily family)
    {
        lock (_familyGate)
        {
            var choice = new VennFamilyService.ChoiceFamily(family);
            foreach (Question question in _questions.Values.Where(question => question.Family == family.Name))
                _ = choice.Bind(question.Instructions, question.Options);
            families!.Save(family);
        }
    }

    internal void SaveFamily(LinearChoiceFamily family)
    {
        lock (_familyGate)
        {
            var choice = new VennFamilyService.ChoiceFamily(family);
            foreach (Question question in _questions.Values.Where(question => question.Family == family.Name))
                _ = choice.Bind(question.Instructions, question.Options);
            families!.Save(family);
        }
    }

    internal Task<StreamRequest> PrepareStreamAsync(string handle, JsonObject request, CancellationToken cancellationToken)
        => PrepareStreamAsync(GetIndex(handle), request, false, cancellationToken);

    internal async Task<StreamRequest> PrepareStreamAsync(Index index, JsonObject request, bool inline, CancellationToken cancellationToken)
    {
        ValidateQuestionType(request);
        if (inline && request.ContainsKey("question_ref") && request.Any(pair =>
            pair.Key is not ("type" or "question_ref" or "threshold" or "row_cap" or "batch_size")))
            throw Error("prewarm_override", "Re-register changed options or instructions");
        RegressionFamily? regression = families?.GetRegression(Text(request["family"]));
        if (regression is not null && request.ContainsKey("question_ref"))
            throw Error("family_unsupported", "Regression questions do not use option prewarming");
        if (regression?.TextOnly == true) throw Error("family_state", "This family requires text states");
        Question? question = regression is null ? await PrepareAsync(request, cancellationToken).ConfigureAwait(false) : null;
        JsonObject defaults = question?.Definition ?? request;
        bool hasCap = request.ContainsKey("row_cap") || defaults.ContainsKey("row_cap");
        bool hasBatch = request.ContainsKey("batch_size") || defaults.ContainsKey("batch_size");
        int cap = Limit(request.ContainsKey("row_cap") ? request["row_cap"] : defaults["row_cap"], hasCap, index.Vectors.Length, 0, 1_000_000);
        int batch = Limit(request.ContainsKey("batch_size") ? request["batch_size"] : defaults["batch_size"], hasBatch, 65_536, 1, 65_536);
        if (inline && cap > 512) throw Error("stream_required", "Use /index-apply for responses above 512 rows", 413);
        double? threshold = request["threshold"] is null ? null : Number(request["threshold"], "threshold");
        if (threshold is < 0 or > 1) throw Error("threshold", "Threshold must be in [0,1]");
        string? family = Text(request["family"]) ?? question?.Family;
        Func<float[][], double?, DecisionResult[]>? choice = null;
        if (question is not null && families?.GetChoice(family, api.Model) is { } choiceFamily)
        {
            choice = choiceFamily.Bind(question.Instructions, question.Options);
            if (choiceFamily.Fields && (inline || !choiceFamily.UsesFallback(question.Options.Length)))
                throw Error("family_state", "Multi-vector families cannot consume single-vector index rows");
            if (choiceFamily.UsesFallback(question.Options.Length)) choice = null;
        }
        double? temperature = family is not null && api.Calibrations is not null && question is not null
            ? api.Calibrations.GetTemperature(family, "Choice", question.Prepared.CalibrationTemperature) : null;
        return new StreamRequest(index.Ids, index.Vectors, question?.Prepared, regression, choice,
            Math.Min(cap, index.Vectors.Length), batch, threshold, temperature);
    }

    private async Task<Question> PrepareAsync(JsonObject request, CancellationToken cancellationToken)
    {
        if (request.ContainsKey("question_ref"))
        {
            string? reference = Text(request["question_ref"]);
            if (reference is null || !_questions.TryGetValue(reference, out Question? result))
                throw Error("question_handle", "Missing or stale question handle", 404);
            return result;
        }
        if (request["options"] is not JsonArray options || options.Count is < 1 or > 256)
            throw Error("option_limit", "Provide 1..256 options");
        var texts = new List<string>();
        var pending = new List<(int Position, string Text)>();
        var values = new float[options.Count + 1][];
        var labels = new HashSet<string>(StringComparer.Ordinal);
        var optionLabels = new string[options.Count];
        Resolve(request["instructions_vec"] ?? request["instructions"] ?? JsonValue.Create("What is the topic?"), 0);
        for (int i = 0; i < options.Count; i++)
        {
            JsonNode? option = options[i];
            string label = option is JsonObject obj ? Text(obj["label"]) ?? i.ToString(System.Globalization.CultureInfo.InvariantCulture) :
                Text(option) ?? i.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (string.IsNullOrEmpty(label) || label == "none" || !labels.Add(label))
                throw Error("option_labels", "Option labels must be distinct and cannot be none");
            optionLabels[i] = label;
            Resolve(option is JsonObject item && !item.ContainsKey("vector") ? item["label"] : option, i + 1);
        }
        if (texts.Count > 0)
        {
            float[][] embeddings = await api.EmbedAsync(texts, cancellationToken).ConfigureAwait(false);
            if (embeddings is null || embeddings.Length != texts.Count)
                throw new InvalidDataException("The embedding generator returned an invalid batch.");
            for (int i = 0; i < pending.Count; i++) values[pending[i].Position] = ValidateVector(embeddings[i]);
        }
        VennOption[] preparedOptions = optionLabels.Select((label, i) => new VennOption(label, values[i + 1])).ToArray();
        JsonObject definition = request.DeepClone().AsObject();
        definition.Remove("threshold");
        return new Question(api.Model.Prepare(values[0], preparedOptions), Text(request["family"]), definition, values[0], preparedOptions);

        void Resolve(JsonNode? node, int position)
        {
            if (node is JsonObject obj && obj.ContainsKey("text"))
            {
                if (obj["revision"] is not null && Text(obj["revision"]) != VectorTag.Venn1Revision)
                    throw Error("embedder_revision", "Use the pinned reader revision");
                node = obj["text"];
            }
            string? text = Text(node);
            if (text is not null)
            {
                if (text.Length == 0) throw Error("invalid_vector", "Text cannot be empty");
                texts.Add(text);
                pending.Add((position, text));
            }
            else values[position] = Vector(node);
        }
    }

    private static void ValidateQuestionType(JsonObject request)
    {
        string? kind = Text(request["type"]);
        if (kind != "index_apply" && !(kind is null && !request.ContainsKey("type") && request.ContainsKey("question_ref")))
            throw Error("question_type", "Streaming routes take index_apply questions");
    }

    internal static float[] Vector(JsonNode? node)
    {
        if (node is JsonObject obj)
        {
            if (obj["revision"] is not null && Text(obj["revision"]) != VectorTag.Venn1Revision)
                throw Error("embedder_revision", "Use the pinned reader revision");
            node = obj["vector"];
        }
        if (node is not JsonArray) throw Error("invalid_vector", "Provide a finite vector");
        try { return ValidateVector(node.Deserialize<float[]>()); }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException)
        { throw Error("invalid_vector", "Provide a finite vector"); }
    }

    private static float[] ValidateVector(float[]? vector)
    {
        if (vector is null || vector.Length != VennModel.Dimensions || vector.Any(value => !float.IsFinite(value)) ||
            vector.Sum(value => (double)value * value) <= 1e-24)
            throw Error("invalid_vector", "Provide a finite nonzero 768-dimensional vector");
        return (float[])vector.Clone();
    }

    private static void Normalize(float[] vector)
    {
        double norm = Math.Sqrt(vector.Sum(value => (double)value * value));
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    private static int Limit(JsonNode? node, bool supplied, int fallback, int min, int max)
    {
        if (!supplied) return fallback;
        if (node is JsonValue json && json.TryGetValue<int>(out int value) && value >= min && value <= max) return value;
        throw Error("stream_limit", "Invalid row cap or batch size");
    }

    private static double Number(JsonNode? node, string code)
    {
        if (node is JsonValue json && VennDecisionsApi.TryNumber(json, out double value) && double.IsFinite(value)) return value;
        throw Error(code, "Threshold must be in [0,1]");
    }

    private static string IdKey(JsonValue value) => Text(value) ?? value.ToJsonString();
    internal static JsonObject Row(DecisionResult decision, JsonNode id)
    {
        var probabilities = new JsonObject();
        foreach ((string label, double probability) in decision.Probabilities) probabilities[label] = probability;
        return new JsonObject
        {
            ["id"] = id.DeepClone(),
            ["answer"] = decision.Answer,
            ["probabilities"] = probabilities,
            ["confidence"] = decision.Confidence,
            ["calibrated"] = decision.Calibrated,
        };
    }
    private static string? Text(JsonNode? node) => node is JsonValue json && json.TryGetValue<string>(out string? text) ? text : null;
    private static VennDecisionApiException Error(string code, string message, int status = 422) => new(code, message, status);
    private static JsonNode Canonical(JsonNode node) => node switch
    {
        JsonObject obj => new JsonObject(obj.OrderBy(pair => pair.Key, StringComparer.Ordinal)
            .Select(pair => KeyValuePair.Create(pair.Key, pair.Value is null ? null : Canonical(pair.Value)))),
        JsonArray array => new JsonArray(array.Select(item => item is null ? null : Canonical(item)).ToArray()),
        _ => node.DeepClone(),
    };

    internal sealed record Index(JsonNode[] Ids, float[][] Vectors, JsonNode?[]? Outcomes);
    private sealed record Question(PreparedQuestion Prepared, string? Family, JsonObject Definition, float[] Instructions, VennOption[] Options);
    internal sealed record StreamRequest(JsonNode[] Ids, float[][] Vectors, PreparedQuestion? Question, RegressionFamily? Regression,
        Func<float[][], double?, DecisionResult[]>? Choice,
        int Count, int BatchSize, double? Threshold, double? Temperature)
    {
        internal string EncodeBatch(int offset, int count)
        {
            float[][] vectors = Vectors.AsSpan(offset, count).ToArray();
            var rows = new JsonArray();
            if (Regression is { } regression)
            {
                RegressionAnswer[] predictions = regression.Predict(vectors);
                for (int i = 0; i < count; i++)
                {
                    JsonObject row = VennDecisionsApi.RegressionRow(predictions[i]);
                    row["id"] = Ids[offset + i].DeepClone();
                    rows.Add(row);
                }
            }
            else
            {
                DecisionResult[] decisions = Choice is { } choice ? choice(vectors, Threshold) :
                    Question!.Choice(vectors, Threshold, Temperature);
                for (int i = 0; i < count; i++) rows.Add(Row(decisions[i], Ids[offset + i]));
            }
            return new JsonObject { ["offset"] = offset, ["rows"] = rows }.ToJsonString() + "\n";
        }
    }
}
