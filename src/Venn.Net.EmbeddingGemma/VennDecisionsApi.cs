using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Translates text-based Decisions API requests into native Venn questions.</summary>
/// <remarks>Supports standard questions and geometric extensions over vectors or text.</remarks>
public sealed class VennDecisionsApi
{
    private static readonly JsonSerializerOptions TextOptions = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private readonly VennModel _model;
    private readonly Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> _embed;
    private readonly Func<IReadOnlyList<string>, EmbeddingPrompt, CancellationToken, Task<float[][]>>? _embedWithPrompt;
    private readonly Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? _embedImages;
    private readonly Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? _embedAudios;

    /// <summary>Create an API translator with a batch text embedder.</summary>
    public VennDecisionsApi(VennModel model,
        Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> embed)
        : this(model, embed, null, null, null)
    {
    }

    /// <summary>Create an API translator with an optional persistent calibration registry.</summary>
    public VennDecisionsApi(VennModel model,
        Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> embed, CalibrationRegistry? calibrations)
        : this(model, embed, null, calibrations, null)
    {
    }

    /// <summary>Create an API translator with task-specific text embeddings, optional calibrations and image embedder.</summary>
    public VennDecisionsApi(VennModel model,
        Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> embed,
        Func<IReadOnlyList<string>, EmbeddingPrompt, CancellationToken, Task<float[][]>>? embedWithPrompt,
        CalibrationRegistry? calibrations)
        : this(model, embed, embedWithPrompt, calibrations, null)
    {
    }

    /// <summary>Create an API translator with optional task-specific text and encoded-image embedders.</summary>
    public VennDecisionsApi(VennModel model,
        Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> embed,
        Func<IReadOnlyList<string>, EmbeddingPrompt, CancellationToken, Task<float[][]>>? embedWithPrompt,
        CalibrationRegistry? calibrations,
        Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? embedImages)
        : this(model, embed, embedWithPrompt, calibrations, embedImages, null)
    {
    }

    /// <summary>Create an API translator with optional task-specific text, image and audio embedders.</summary>
    public VennDecisionsApi(VennModel model,
        Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> embed,
        Func<IReadOnlyList<string>, EmbeddingPrompt, CancellationToken, Task<float[][]>>? embedWithPrompt,
        CalibrationRegistry? calibrations,
        Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? embedImages,
        Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? embedAudios)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _embed = embed ?? throw new ArgumentNullException(nameof(embed));
        _embedWithPrompt = embedWithPrompt;
        _embedImages = embedImages;
        _embedAudios = embedAudios;
        Calibrations = calibrations;
    }

    /// <summary>Create an API translator using a text service's model and batch embedder.</summary>
    public VennDecisionsApi(VennTextService textService)
        : this(textService, null)
    {
    }

    /// <summary>Create an API translator using a text service and an optional calibration registry.</summary>
    public VennDecisionsApi(VennTextService textService, CalibrationRegistry? calibrations)
        : this(textService, calibrations, null)
    {
    }

    /// <summary>Create an API translator using a text service, calibrations and optional encoded-image embedder.</summary>
    public VennDecisionsApi(VennTextService textService, CalibrationRegistry? calibrations,
        Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? embedImages)
        : this(textService, calibrations, embedImages, null)
    {
    }

    /// <summary>Create an API translator using a text service, calibrations and optional encoded-media embedders.</summary>
    public VennDecisionsApi(VennTextService textService, CalibrationRegistry? calibrations,
        Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? embedImages,
        Func<IReadOnlyList<ReadOnlyMemory<byte>>, CancellationToken, Task<float[][]>>? embedAudios)
    {
        ArgumentNullException.ThrowIfNull(textService);
        _model = textService.Model;
        _embed = textService.EmbedBatchAsync;
        _embedWithPrompt = textService.SupportsPromptEmbeddings ? textService.EmbedBatchAsync : null;
        _embedImages = embedImages;
        _embedAudios = embedAudios;
        Calibrations = calibrations;
    }

    /// <summary>The registry used to resolve family-specific temperatures, if configured.</summary>
    public CalibrationRegistry? Calibrations { get; }

    internal VennModel Model => _model;
    internal Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, CancellationToken cancellationToken)
        => _embed(texts, cancellationToken);

    internal Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, EmbeddingPrompt prompt, CancellationToken cancellationToken)
        => prompt == EmbeddingPrompt.Classification ? _embed(texts, cancellationToken) :
            _embedWithPrompt is null ? throw Error("family_state", "This family needs a non-default text embedding prompt", 422) :
            _embedWithPrompt(texts, prompt, cancellationToken);

    /// <summary>Translate and answer a standard Decisions API request.</summary>
    public Task<JsonObject> DecideAsync(JsonObject request, bool returnVector = false,
        CancellationToken cancellationToken = default)
        => DecideWithIndexesAsync(request, returnVector, null, null, null, cancellationToken, allowExperimentalMedia: true);

    internal async Task<JsonObject> DecideWithIndexesAsync(JsonObject request, bool returnVector,
        VennIndexService? indexes, VennOutcomeApi? outcomes, VennFamilyService? families, CancellationToken cancellationToken,
        bool allowExperimentalMedia = false)
    {
        ArgumentNullException.ThrowIfNull(request);
        string? model = ReadString(request["model"]);
        if (model is not ("venn-1" or "venn-latest" or "venn-preview"))
            throw Error("decision_model", "Use venn-1", 400);
        if (HasValue(request["assets"])) throw Error("assets_unsupported", "Referenced image assets are not supported", 400);
        if (request["questions"] is not JsonObject questionObjects || questionObjects.Count is < 1 or > 32)
            throw Error("question_limit", "Provide 1..32 named questions");
        if (questionObjects.Any(pair => string.IsNullOrEmpty(pair.Key)))
            throw Error("question_name", "Question names must be nonempty strings");
        ImageState? imageState = ReadImageState(request["state"], allowExperimentalMedia);
        AudioState? audioState = ReadAudioState(request["state"], allowExperimentalMedia);
        if (imageState is not null && audioState is not null)
            throw Error("state_shape", "Provide one raw media state");
        if (imageState is not null && _embedImages is null)
            throw Error("experimental_media", "No image reader is configured", 400);
        if (audioState is not null && _embedAudios is null)
            throw Error("experimental_media", "No audio reader is configured", 400);
        if (questionObjects.Any(pair => pair.Value is JsonObject question && ReadString(question["type"]) == "nearest_outcome"))
        {
            if (outcomes is null) throw Error("outcome_request", "Unknown app-owned outcome store", 422);
            JsonNode? outcomeState = request["state"]?.DeepClone();
            if (imageState is not null || audioState is not null)
            {
                if (imageState?.IsBatch == true || audioState?.IsBatch == true)
                    throw Error("unsupported_input", "Nearest-outcome questions answer one media state", 422);
                bool isImage = imageState is not null;
                float[] mediaVector = isImage
                    ? (await EmbedImagesAsync(imageState!, cancellationToken).ConfigureAwait(false))[0]
                    : (await EmbedAudiosAsync(audioState!, cancellationToken).ConfigureAwait(false))[0];
                outcomeState = new JsonObject
                {
                    ["vector"] = FloatArray(mediaVector),
                    ["tag"] = isImage ? EmbeddingGemmaImageReader.Tag(ImageRepresentation.Image70).ToJsonObject() :
                        EmbeddingGemmaAudioReader.Tag().ToJsonObject(),
                };
            }
            else if (outcomeState is JsonObject outcomeObject) CheckProfile(outcomeObject);
            cancellationToken.ThrowIfCancellationRequested();
            JsonObject result;
            try
            {
                result = outcomes.DecideBatch(new JsonObject
                {
                    ["states"] = new JsonArray(outcomeState),
                    ["questions"] = questionObjects.DeepClone(),
                });
            }
            catch (VennOutcomeApiException error) { throw Error(error.Code, error.Message, 422); }
            JsonObject row = result["results"]![0]!.AsObject();
            JsonObject outcomeAnswers = row["answers"]!.DeepClone().AsObject();
            foreach ((string _, JsonNode? answer) in outcomeAnswers) answer!["type"] = "nearest_outcome";
            return Response(outcomeAnswers, returnVector ? row["vector"] : null, row["vector_tag"]!,
                imageState is not null || audioState is not null);
        }

        var texts = new List<string>();
        JsonObject? indexedState = request["state"] is JsonObject state && state.ContainsKey("index_ref") ? state : null;
        if (indexedState is not null) CheckProfile(indexedState);
        VennIndexService.Index? registeredIndex = indexedState is null ? null : ResolveIndex(indexes, indexedState["index_ref"]);
        int[]? stateTextIndices = registeredIndex is null ? TryTextRows(request["state"], texts) : null;
        float[]? stateVector = registeredIndex is null ? TryVectorState(request["state"]) : null;
        float[][]? stateVectors = registeredIndex?.Vectors ?? TryVectorStates(request["state"]);
        if (imageState is { IsBatch: true }) stateVectors = new float[imageState.Payloads.Length][];
        if (audioState is { IsBatch: true }) stateVectors = new float[audioState.Payloads.Length][];
        int stateIndex = -1;
        if (stateVector is null && stateVectors is null && stateTextIndices is null && imageState is null && audioState is null)
            stateIndex = AddText(StateText(request["state"]), texts);
        var mapped = new Dictionary<string, MappedQuestion>(StringComparer.Ordinal);
        var extensionTextIndices = new Dictionary<string, int[]>(StringComparer.Ordinal);
        var regressions = new Dictionary<string, RegressionFamily>(StringComparer.Ordinal);
        foreach ((string name, JsonNode? node) in questionObjects)
        {
            if (node is not JsonObject question) throw Error("question_shape", "Each question must be an object");
            string? type = ReadString(question["type"]);
            if (type is "choice" or "score" or "noul" or "index_apply")
            {
                RegressionFamily? family = families?.GetRegression(ReadString(question["family"]));
                if (family is not null)
                {
                    if (question.ContainsKey("question_ref"))
                        throw Error("prewarm_override", "Regression questions do not use option prewarming", 422);
                    if (type is not ("score" or "index_apply") || type == "score" && question["criteria"] is not null)
                        throw Error("family_kind", "A regression family answers Score questions", 422);
                    regressions.Add(name, family);
                    continue;
                }
            }
            if (type is "set_membership" or "population_shift" or "nearest_reference" or "index_apply")
            {
                JsonNode? population = type == "population_shift" ? question["batch_b"] :
                    type == "set_membership" ? question.ContainsKey("set") ? question["set"] : question["members"] : null;
                if (TryTextRows(population, texts) is { } indices) extensionTextIndices.Add(name, indices);
                continue;
            }
            if (stateVectors is not null || stateTextIndices is not null)
            {
                VennFamilyService.ChoiceFamily? family = families?.GetChoice(ReadString(question["family"]), _model);
                if (family is null) throw Error("unsupported_input", "Standard questions answer one state");
                if (!family.Fields) throw Error("family_state", "This family was registered with single-vector states", 422);
            }
            mapped.Add(name, ParseQuestion(name, question, texts, Calibrations is not null || families is not null));
        }

        float[][]? imageVectors = imageState is null ? null : await EmbedImagesAsync(imageState, cancellationToken).ConfigureAwait(false);
        float[][]? audioVectors = audioState is null ? null : await EmbedAudiosAsync(audioState, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        float[][] vectors = texts.Count == 0 ? [] : await _embed(texts, cancellationToken).ConfigureAwait(false);
        if (vectors is null || vectors.Length != texts.Count || vectors.Any(vector => vector is null ||
            vector.Length != VennModel.Dimensions || vector.Any(value => !float.IsFinite(value)) || NormSquared(vector) <= 1e-24))
            throw new InvalidDataException("The embedding generator returned invalid venn-1 vectors.");
        if (imageState is { IsBatch: true }) stateVectors = imageVectors;
        else if (imageState is not null) stateVector = imageVectors![0];
        if (audioState is { IsBatch: true }) stateVectors = audioVectors;
        else if (audioState is not null) stateVector = audioVectors![0];
        if (stateTextIndices is not null) stateVectors = EmbeddedRows(stateTextIndices, vectors);
        if (stateVectors is null)
        {
            stateVector ??= vectors[stateIndex];
            Normalize(stateVector);
        }

        var answers = new JsonObject();
        var promptVectors = new Dictionary<string, float[][]>(StringComparer.Ordinal);
        foreach ((string name, JsonNode? node) in questionObjects)
        {
            if (regressions.TryGetValue(name, out RegressionFamily? regression))
            {
                ReadThreshold((JsonObject)node!);
                string[]? sourceTexts = null;
                if (regression.TextOnly)
                {
                    if (stateTextIndices is not null) sourceTexts = stateTextIndices.Select(i => texts[i]).ToArray();
                    else if (request["state"] is JsonValue || request["state"] is JsonObject obj && obj.ContainsKey("text"))
                        sourceTexts = [StateText(request["state"])];
                    else throw Error("family_state", "This family requires text states", 422);
                }
                if (imageState is not null && regression.Prompt != "Classification")
                    throw Error("family_state", "This family requires text states for its embedding prompt", 422);
                float[][] rows = stateVectors ?? [stateVector!];
                if (stateVectors is not null && rows.Length > 512)
                    throw Error("stream_required", "Use /index-apply for responses above 512 rows", 413);
                if (regression.Prompt != "Classification")
                {
                    if (_embedWithPrompt is null)
                        throw Error("family_state", "This family needs a non-default text embedding prompt", 422);
                    if (!promptVectors.TryGetValue(regression.Prompt, out float[][]? embedded))
                    {
                        embedded = await _embedWithPrompt(sourceTexts!, Enum.Parse<EmbeddingPrompt>(regression.Prompt), cancellationToken).ConfigureAwait(false);
                        if (embedded is null || embedded.Length != sourceTexts!.Length || embedded.Any(vector => vector is null ||
                            vector.Length != VennModel.Dimensions || vector.Any(value => !float.IsFinite(value)) || NormSquared(vector) <= 1e-24))
                            throw new InvalidDataException("The embedding generator returned invalid venn-1 vectors.");
                        promptVectors.Add(regression.Prompt, embedded);
                    }
                    rows = embedded;
                }
                RegressionAnswer[] predictions = regression.Predict(rows, sourceTexts);
                string type = ReadString(node!["type"])!;
                if (stateVectors is null)
                {
                    JsonObject answer = RegressionRow(predictions[0]);
                    answer["type"] = type;
                    answers[name] = answer;
                }
                else
                {
                    var predictionsJson = new JsonArray();
                    for (int i = 0; i < predictions.Length; i++)
                    {
                        JsonObject row = RegressionRow(predictions[i]);
                        row["id"] = registeredIndex is null ? JsonValue.Create(i) : registeredIndex.Ids[i].DeepClone();
                        predictionsJson.Add(row);
                    }
                    answers[name] = new JsonObject { ["type"] = type, ["rows"] = predictionsJson };
                }
                continue;
            }
            if (!mapped.TryGetValue(name, out MappedQuestion? question))
            {
                JsonObject extension = (JsonObject)node!;
                if (ReadString(extension["type"]) == "index_apply")
                {
                    answers[name] = await ApplyIndexAsync(extension, stateVectors, registeredIndex, indexes, cancellationToken).ConfigureAwait(false);
                    continue;
                }
                float[][]? population = extensionTextIndices.TryGetValue(name, out int[]? indices)
                    ? EmbeddedRows(indices, vectors) : null;
                answers[name] = ReadString(extension["type"]) switch
                {
                    "set_membership" => Membership(extension, stateVector, stateVectors, population),
                    "population_shift" => Shift(extension, stateVectors, population),
                    _ => NearestReference(extension, stateVector, indexes),
                };
                continue;
            }

            VennOption[] options = question.Criteria.Select((criterion, index) =>
                new VennOption(question.Family is null ? $"option-{index}" : criterion.Label, vectors[criterion.TextIndex])).ToArray();
            if (options.Any(option => option.Label == "none"))
                throw Error("option_labels", "Option labels must be distinct and cannot be none", 422);
            float[] instructions = vectors[question.InstructionsIndex];
            PreparedQuestion prepared = _model.Prepare(instructions, options);
            VennFamilyService.ChoiceFamily? familyChoice = families?.GetChoice(question.Family, _model);
            double? temperature = question.Family is not null && Calibrations is not null
                ? Calibrations.GetTemperature(question.Family, question.Kind switch
                {
                    "choice" => "Choice",
                    "score" => "Score",
                    _ => "Noul",
                }, prepared.CalibrationTemperature) : null;
            DecisionResult decision;
            if (familyChoice is not null)
            {
                Func<float[][], double?, DecisionResult[]> bound = familyChoice.Bind(instructions, options);
                if (familyChoice.Fields != (stateVectors is not null))
                    throw Error("family_state", familyChoice.Fields ? "This family requires multi-field states" : "This family requires a single-vector state", 422);
                if (familyChoice.UsesFallback(options.Length))
                {
                    temperature = question.Family is not null && Calibrations is not null
                        ? Calibrations.GetTemperature(question.Family, "Choice", prepared.CalibrationTemperature) : null;
                    float[] fallbackState = stateVectors is null ? stateVector! : Mean(stateVectors);
                    decision = prepared.Choice(fallbackState, temperature: temperature);
                }
                else
                {
                    decision = stateVectors is null ? bound([stateVector!], null)[0] :
                        familyChoice.DecideFields(instructions, options, stateVectors);
                }
            }
            else
            {
                if (stateVectors is not null) throw Error("unsupported_input", "Standard questions answer one state");
                decision = question.Kind switch
                {
                    "choice" => prepared.Choice(stateVector!, temperature: temperature),
                    "score" => prepared.Score(stateVector!, temperature: temperature).Decision,
                    _ => prepared.Noul(stateVector!, temperature: temperature),
                };
            }
            answers[question.Name] = Answer(question, decision);
        }

        JsonNode? returnedVector = !returnVector ? null : stateVectors is null ? FloatArray(stateVector!) :
            new JsonArray(stateVectors.Select(vector => (JsonNode?)FloatArray(vector)).ToArray());
        JsonObject vectorTag = imageState is not null ? EmbeddingGemmaImageReader.Tag(ImageRepresentation.Image70).ToJsonObject() :
            audioState is not null ? EmbeddingGemmaAudioReader.Tag().ToJsonObject() : VectorTag.Text.ToJsonObject();
        return Response(answers, returnedVector, vectorTag, imageState is not null || audioState is not null);
    }

    private static JsonObject Response(JsonObject answers, JsonNode? vector, JsonNode vectorTag, bool experimentalMedia = false)
    {
        var venn = new JsonObject
        {
            ["profile"] = "venn-1",
            ["reader"] = "google/embeddinggemma-2",
            ["experimental_media"] = experimentalMedia,
            ["vector_tag"] = vectorTag.DeepClone(),
            ["usage_note"] = "Local inference; token accounting is not instrumented",
        };
        if (vector is not null) venn["vector"] = vector.DeepClone();
        return new JsonObject
        {
            ["id"] = "venn-" + Guid.NewGuid().ToString("N"),
            ["model"] = "venn-1",
            ["provider"] = "Venn",
            ["answers"] = answers,
            ["usage"] = new JsonObject { ["input_tokens"] = 0, ["output_tokens"] = 0, ["cost"] = 0 },
            ["venn"] = venn,
        };
    }

    internal static JsonObject RegressionRow(RegressionAnswer answer) => new()
    {
        ["score"] = answer.Score,
        ["interval"] = new JsonArray(answer.Lower, answer.Upper),
        ["interval_level"] = answer.Level,
        ["calibrated"] = answer.Calibrated,
        ["source"] = "family_head",
    };

    private async Task<JsonObject> ApplyIndexAsync(JsonObject question, float[][]? states, VennIndexService.Index? index,
        VennIndexService? indexes, CancellationToken cancellationToken)
    {
        if (states is null) throw Error("index_input", "IndexApply requires multiple rows", 422);
        index ??= new VennIndexService.Index(Enumerable.Range(0, states.Length)
            .Select(i => (JsonNode)JsonValue.Create(i)!).ToArray(), states, null);
        indexes ??= new VennIndexService(this);
        VennIndexService.StreamRequest stream = await indexes.PrepareStreamAsync(index, question, true, cancellationToken).ConfigureAwait(false);
        var rows = new JsonArray();
        int batches = 0;
        for (int offset = 0; offset < stream.Count;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(stream.BatchSize, stream.Count - offset);
            var batch = new float[count][];
            Array.Copy(stream.Vectors, offset, batch, 0, count);
            DecisionResult[] decisions = stream.Choice is { } choice ? choice(batch, stream.Threshold) :
                stream.Question!.Choice(batch, stream.Threshold, stream.Temperature);
            for (int i = 0; i < count; i++) rows.Add(VennIndexService.Row(decisions[i], stream.Ids[offset + i]));
            offset += count;
            batches++;
        }
        return new JsonObject { ["type"] = "index_apply", ["rows"] = rows, ["batches"] = batches };
    }

    private JsonObject NearestReference(JsonObject question, float[]? state, VennIndexService? indexes)
    {
        double? threshold = ReadThreshold(question);
        VennIndexService.Index index = ResolveIndex(indexes, question.ContainsKey("store") ? question["store"] : question["index_ref"]);
        if (state is null || index.Outcomes is null)
            throw Error("nearest_input", "NearestReference needs one vector and labeled store", 422);
        string[] labels = index.Outcomes.Select(value => "_" + Label(value)).ToArray();
        if (labels.Distinct(StringComparer.Ordinal).Count() < 2)
            throw Error("nearest_labels", "Need at least two reference outcomes", 422);
        int k = 5;
        if (question.ContainsKey("k") && (question["k"] is not JsonValue json || !json.TryGetValue(out k)) || k is < 1 or > 100)
            throw Error("nearest_k", "Reference count must be in 1..100", 422);
        string family = ReadString(question["family"]) ?? "";
        double temperature = _model.Temperature;
        if (Calibrations is not null && Calibrations.Temperatures.TryGetValue(family + "/NearestReference", out double calibrated))
            temperature = calibrated;
        string[] positions = Enumerable.Range(0, labels.Length).Select(i => i.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        NearestReferenceResult result = GeometricDecisions.NearestReference(state, index.Vectors, labels, positions, k, temperature, threshold);
        string label = result.PredictedLabel[1..];
        var probabilities = new JsonObject { [label] = result.Probability, ["none"] = 1 - result.Probability };
        return new JsonObject
        {
            ["type"] = "nearest_reference",
            ["answer"] = result.Answer == "none" ? "none" : label,
            ["probabilities"] = probabilities,
            ["confidence"] = result.Probability,
            ["calibrated"] = false,
            ["evidence_ids"] = new JsonArray(result.EvidenceIds.Select(id =>
                (JsonNode?)index.Ids[int.Parse(id, System.Globalization.CultureInfo.InvariantCulture)].DeepClone()).ToArray()),
            ["margin"] = result.Margin,
            ["none_semantics"] = "cannot affirm nearest outcome; not calibrated corpus-wide OOD",
        };
    }

    private static string Label(JsonNode? value)
    {
        if (value is null) return "None";
        if (value is not JsonValue json) throw Error("nearest_labels", "Reference outcomes must be scalar labels", 422);
        if (json.TryGetValue<string>(out string? text)) return text;
        if (json.TryGetValue<bool>(out bool boolean)) return boolean ? "True" : "False";
        return json.ToJsonString();
    }

    private static VennIndexService.Index ResolveIndex(VennIndexService? indexes, JsonNode? reference)
        => indexes?.GetIndex(ReadString(reference)) ?? throw Error("index_handle", "Missing index handle", 404);

    private static MappedQuestion ParseQuestion(string name, JsonObject question, List<string> texts, bool allowFamily)
    {
        string? kind = ReadString(question["type"]);
        if (kind is not ("choice" or "score" or "noul"))
            throw Error("question_type", "Use choice, score or noul");
        string? family = ReadString(question["family"]);
        if (HasValue(question["family"]) && (string.IsNullOrWhiteSpace(family) || !allowFamily))
            throw Error("family_unsupported", "A calibration registry is required for named families");
        if (string.IsNullOrEmpty(family)) family = null;
        string instructions = ReadQuestionText(question["instructions"], "Instructions are required", "instructions");
        var criteria = new List<MappedCriterion>();
        string[] labels;
        bool hasNull = false;
        if (kind == "score")
        {
            if (question["criteria"] is not JsonArray scoreCriteria || scoreCriteria.Count is < 1 or > 256)
                throw Error("criteria", "Score criteria need 1..256 ordered levels");
            var legend = new JsonObject();
            for (int i = 0; i < scoreCriteria.Count; i++)
            {
                string label = i.ToString(System.Globalization.CultureInfo.InvariantCulture);
                criteria.Add(new MappedCriterion(label,
                    AddText(ReadQuestionText(scoreCriteria[i], "Criteria must be text or JSON", "criteria"), texts)));
                legend[label] = scoreCriteria[i]?.DeepClone();
            }
            labels = criteria.Select(item => item.Label).ToArray();
            return new MappedQuestion(name, kind, AddText(instructions, texts), labels, criteria.ToArray(), false, legend, family);
        }
        else
        {
            JsonObject criteriaObject;
            if (kind == "noul" && question["criteria"] is null)
                criteriaObject = new JsonObject { ["false"] = $"No. {instructions}", ["true"] = $"Yes. {instructions}" };
            else if (question["criteria"] is JsonObject supplied) criteriaObject = supplied;
            else throw Error("criteria", kind == "noul" ? "Noul criteria need true and false" : "Choice criteria need 1..256 named options");

            if (criteriaObject.Count is < 1 or > 256 || criteriaObject.Any(pair => string.IsNullOrEmpty(pair.Key)))
                throw Error("criteria", kind == "noul" ? "Noul criteria need true and false" : "Choice criteria need 1..256 named options");
            if (kind == "noul" && (criteriaObject.Count != 2 || !criteriaObject.ContainsKey("true") || !criteriaObject.ContainsKey("false")))
                throw Error("criteria", "Noul criteria need true and false");
            string[] nullLabels = criteriaObject.Where(pair => pair.Value is null).Select(pair => pair.Key).ToArray();
            if (nullLabels.Length > 0 && (kind != "choice" || nullLabels.Length != 1))
                throw Error("criteria", "Only Choice accepts one null abstention criterion");
            hasNull = nullLabels.Length == 1;
            foreach ((string label, JsonNode? criterion) in criteriaObject)
            {
                if (criterion is null) continue;
                string text = ReadQuestionText(criterion, "Criteria must be text or JSON", "criteria");
                criteria.Add(new MappedCriterion(label, AddText(text, texts)));
            }
            if (criteria.Count == 0) throw Error("criteria", "Provide at least one described option");
            labels = criteria.Select(item => item.Label).ToArray();
        }
        return new MappedQuestion(name, kind, AddText(instructions, texts), labels, criteria.ToArray(), hasNull,
            question["criteria"]?.DeepClone(), family);
    }

    private static JsonObject Answer(MappedQuestion question, DecisionResult decision)
    {
        var probabilities = new double[question.Criteria.Length];
        for (int i = 0; i < probabilities.Length; i++)
            probabilities[i] = decision.Probabilities[question.Family is null ? $"option-{i}" : question.Criteria[i].Label];
        double noneProbability = decision.Probabilities["none"];
        if (question.HasNull) probabilities = [.. probabilities, noneProbability];
        double mass = probabilities.Sum();
        if (!(mass > 0) || !double.IsFinite(mass))
            throw Error("decision_distribution", "No finite option probability mass", 500);
        for (int i = 0; i < probabilities.Length; i++) probabilities[i] /= mass;
        string[] labels = question.HasNull ? [.. question.Labels, question.NullLabel!] : question.Labels;
        var distribution = new JsonObject();
        for (int i = 0; i < labels.Length; i++) distribution[labels[i]] = probabilities[i];
        var metadata = new JsonObject
        {
            ["calibrated"] = decision.Calibrated,
            ["none_probability"] = noneProbability,
            ["abstained"] = decision.Answer == "none",
            ["probabilities_conditioned_on_not_none"] = !question.HasNull,
        };
        if (question.Kind == "noul")
            return new JsonObject { ["type"] = "noul", ["noul"] = distribution["true"]!.DeepClone(), ["venn"] = metadata };
        double confidence = probabilities.Max();
        if (question.Kind == "score")
        {
            double score = 0;
            for (int i = 0; i < probabilities.Length; i++) score += probabilities[i] * i;
            metadata["experimental"] = question.Family is null;
            var result = new JsonObject
            {
                ["type"] = "score",
                ["score"] = score,
                ["confidence"] = confidence,
                ["probabilities"] = distribution,
                ["legend"] = question.CriteriaJson?.DeepClone(),
                ["venn"] = metadata,
            };
            return result;
        }
        int best = 0;
        for (int i = 1; i < probabilities.Length; i++) if (probabilities[i] > probabilities[best]) best = i;
        return new JsonObject
        {
            ["type"] = "choice",
            ["choice"] = labels[best],
            ["confidence"] = confidence,
            ["probabilities"] = distribution,
            ["venn"] = metadata,
        };
    }

    private async Task<float[][]> EmbedImagesAsync(ImageState state, CancellationToken cancellationToken)
    {
        float[][] vectors;
        try { vectors = await _embedImages!(state.Payloads, cancellationToken).ConfigureAwait(false); }
        catch (InvalidDataException error) { throw Error("invalid_media", error.Message, 400); }
        if (vectors is null || vectors.Length != state.Payloads.Length || vectors.Any(vector => vector is null ||
            vector.Length != VennModel.Dimensions || vector.Any(value => !float.IsFinite(value)) || NormSquared(vector) <= 1e-24))
            throw new InvalidDataException("The image embedder returned invalid venn-1 vectors.");
        foreach (float[] vector in vectors) Normalize(vector);
        return vectors;
    }

    private async Task<float[][]> EmbedAudiosAsync(AudioState state, CancellationToken cancellationToken)
    {
        float[][] vectors;
        try { vectors = await _embedAudios!(state.Payloads, cancellationToken).ConfigureAwait(false); }
        catch (InvalidDataException error) { throw Error("invalid_media", error.Message, 400); }
        if (vectors is null || vectors.Length != state.Payloads.Length || vectors.Any(vector => vector is null ||
            vector.Length != VennModel.Dimensions || vector.Any(value => !float.IsFinite(value)) || NormSquared(vector) <= 1e-24))
            throw new InvalidDataException("The audio embedder returned invalid venn-1 vectors.");
        foreach (float[] vector in vectors) Normalize(vector);
        return vectors;
    }

    private static ImageState? ReadImageState(JsonNode? node, bool allowExperimentalMedia)
    {
        if (node is not JsonObject obj) return null;
        bool single = obj.ContainsKey("image"), batch = obj.ContainsKey("images");
        if (!single && !batch) return null;
        if (!allowExperimentalMedia)
            throw Error("experimental_media", "Set X-Venn-Experimental: media to send raw media states", 400);
        if (single && batch || obj.Any(pair => pair.Key is not ("image" or "images")))
            throw Error("state_shape", "Provide one raw image state", 400);

        string[] encoded;
        if (single)
        {
            string? value = ReadString(obj["image"]);
            if (string.IsNullOrEmpty(value)) throw Error("invalid_media", "Image must be a nonempty base64 string", 400);
            encoded = [value];
        }
        else
        {
            if (obj["images"] is not JsonArray array || array.Count is < 1 or > 512)
                throw Error("state_limit", "Provide 1..512 images", 400);
            encoded = new string[array.Count];
            for (int i = 0; i < array.Count; i++)
            {
                encoded[i] = ReadString(array[i]) ?? "";
                if (encoded[i].Length == 0) throw Error("invalid_media", "Images must be nonempty base64 strings", 400);
            }
        }

        var payloads = new ReadOnlyMemory<byte>[encoded.Length];
        long totalBytes = 0;
        try
        {
            for (int i = 0; i < encoded.Length; i++)
            {
                if (encoded[i].Length > 8_000_000) throw Error("invalid_media", "Encoded media exceeds 6 MB", 400);
                byte[] bytes = Convert.FromBase64String(encoded[i]);
                totalBytes += bytes.Length;
                if (bytes.Length == 0 || totalBytes > 6_000_000)
                    throw Error("invalid_media", "Encoded media must total at most 6 MB", 400);
                payloads[i] = bytes;
            }
        }
        catch (FormatException) { throw Error("invalid_media", "Images must be base64-encoded", 400); }
        return new ImageState(payloads, batch);
    }

    private static AudioState? ReadAudioState(JsonNode? node, bool allowExperimentalMedia)
    {
        if (node is not JsonObject obj) return null;
        bool single = obj.ContainsKey("audio"), batch = obj.ContainsKey("audios");
        if (!single && !batch) return null;
        if (!allowExperimentalMedia)
            throw Error("experimental_media", "Set X-Venn-Experimental: media to send raw media states", 400);
        if (single && batch || obj.Any(pair => pair.Key is not ("audio" or "audios")))
            throw Error("state_shape", "Provide one raw audio state", 400);

        string[] encoded;
        if (single)
        {
            string? value = ReadString(obj["audio"]);
            if (string.IsNullOrEmpty(value)) throw Error("invalid_media", "Audio must be a nonempty base64 string", 400);
            encoded = [value];
        }
        else
        {
            if (obj["audios"] is not JsonArray array || array.Count is < 1 or > 512)
                throw Error("state_limit", "Provide 1..512 audio payloads", 400);
            encoded = new string[array.Count];
            for (int i = 0; i < array.Count; i++)
            {
                encoded[i] = ReadString(array[i]) ?? "";
                if (encoded[i].Length == 0) throw Error("invalid_media", "Audio payloads must be nonempty base64 strings", 400);
            }
        }

        var payloads = new ReadOnlyMemory<byte>[encoded.Length];
        long totalBytes = 0;
        try
        {
            for (int i = 0; i < encoded.Length; i++)
            {
                if (encoded[i].Length > 8_000_000) throw Error("invalid_media", "Encoded media exceeds 6 MB", 400);
                byte[] bytes = DecodeStrictBase64(encoded[i]);
                totalBytes += bytes.Length;
                if (bytes.Length == 0 || totalBytes > 6_000_000)
                    throw Error("invalid_media", "Encoded media must total at most 6 MB", 400);
                payloads[i] = bytes;
            }
        }
        catch (FormatException) { throw Error("invalid_media", "Audio payloads must be base64-encoded", 400); }
        return new AudioState(payloads, batch);
    }

    private static byte[] DecodeStrictBase64(string encoded)
    {
        if (encoded.Any(character => !(character is >= 'A' and <= 'Z' or >= 'a' and <= 'z' or >= '0' and <= '9' or '+' or '/' or '=')))
            throw new FormatException("The input is not valid base64.");
        return Convert.FromBase64String(encoded);
    }

    private static float[]? TryVectorState(JsonNode? state)
    {
        if (state is not JsonObject obj || !obj.ContainsKey("vector")) return null;
        if (obj.ContainsKey("vectors")) throw Error("decision_state", "Provide one kind of state");
        CheckProfile(obj);
        return ReadVector(obj["vector"], "decision_state");
    }

    private static float[][]? TryVectorStates(JsonNode? state)
    {
        if (state is not JsonObject obj || !obj.ContainsKey("vectors")) return null;
        CheckProfile(obj);
        return ReadVectors(obj["vectors"], "decision_state");
    }

    private static int[]? TryTextRows(JsonNode? node, List<string> texts)
    {
        if (node is not JsonObject obj || !obj.ContainsKey("texts")) return null;
        if (new[] { "text", "vector", "vectors", "image", "images", "audio", "audios" }.Any(obj.ContainsKey))
            throw Error("state_shape", "Provide one kind of state");
        CheckProfile(obj);
        if (obj["texts"] is not JsonArray rows || rows.Count is < 1 or > 512)
            throw Error("state_limit", "Provide 1..512 texts");
        var indices = new int[rows.Count];
        for (int i = 0; i < rows.Count; i++)
        {
            string? value = ReadString(rows[i]);
            if (string.IsNullOrEmpty(value) || value.Length > 32768)
                throw Error("invalid_text", "Text must contain 1..32768 characters");
            indices[i] = AddText(value, texts);
        }
        return indices;
    }

    private static float[][] EmbeddedRows(int[] indices, float[][] vectors)
    {
        var rows = new float[indices.Length][];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = (float[])vectors[indices[i]].Clone();
            Normalize(rows[i]);
        }
        return rows;
    }

    private static float[][] ReadVectors(JsonNode? node, string code)
    {
        if (node is JsonObject obj)
        {
            CheckProfile(obj);
            node = obj["vectors"];
        }
        if (node is not JsonArray array || array.Count is < 1 or > 512)
            throw Error(code, "Provide 1..512 finite vectors");
        return array.Select(value => ReadVector(value, code)).ToArray();
    }

    private static float[] ReadVector(JsonNode? node, string code)
    {
        if (node is not JsonArray values) throw Error(code, "Provide a finite 768-dimensional vector");
        var vector = new float[values.Count];
        for (int i = 0; i < vector.Length; i++)
        {
            if (values[i] is not JsonValue json || !TryNumber(json, out double value) ||
                !double.IsFinite(value) || !float.IsFinite(vector[i] = (float)value))
                throw Error(code, "Provide a finite 768-dimensional vector");
        }
        if (vector.Length != VennModel.Dimensions) throw Error(code, "Provide a finite 768-dimensional vector");
        if (NormSquared(vector) <= 1e-24) throw Error(code, "Vectors must be nonzero");
        return vector;
    }

    private static JsonObject Membership(JsonObject question, float[]? state, float[][]? states, float[][]? textMembers)
    {
        double? threshold = ReadThreshold(question);
        if (question.ContainsKey("set") || question.ContainsKey("members"))
        {
            if (state is null || states is not null) throw Error("set_input", "Provide candidate and members");
            if (threshold is not null) throw Error("threshold", "Geometric membership has no probability threshold");
            float[][] members = textMembers ?? ReadVectors(question.ContainsKey("set") ? question["set"] : question["members"], "set_input");
            if (members.Length < 2) throw Error("set_input", "Membership needs at least two members");
            SetMembershipResult result = GeometricDecisions.SetMembership(state, members);
            return new JsonObject
            {
                ["type"] = "set_membership",
                ["answer"] = result.IsMember,
                ["distance"] = result.Distance,
                ["reference_cutoff"] = result.ReferenceCutoff,
                ["probabilities"] = null,
                ["confidence"] = null,
                ["calibrated"] = false,
                ["experimental"] = true,
                ["scope"] = "geometric k-NN density; not a posterior",
            };
        }

        if (states is null || states.Length < 2) throw Error("set_input", "Odd-one-out requires multiple vectors");
        string? method = question.ContainsKey("method") ? ReadString(question["method"]) : "centroid";
        if (method == "knn5")
        {
            if (threshold is not null) throw Error("threshold", "Density ranking has no probability threshold");
            int count = 1;
            if (question.ContainsKey("outliers") && (question["outliers"] is not JsonValue json || !json.TryGetValue(out count)))
                throw Error("set_input", "Outlier count must be in 1..row_count-1");
            if (count < 1 || count >= states.Length || states.Length <= 5)
                throw Error("set_input", "Outlier count and population size are invalid");
            KnnOutlierResult result = GeometricDecisions.KnnOutliers(states, count);
            return new JsonObject
            {
                ["type"] = "set_membership",
                ["answer"] = count == 1 ? JsonValue.Create(result.Indices[0]) :
                    new JsonArray(result.Indices.Select(index => (JsonNode?)JsonValue.Create(index)).ToArray()),
                ["distances"] = new JsonArray(result.Distances.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()),
                ["probabilities"] = null,
                ["confidence"] = null,
                ["calibrated"] = false,
                ["scope"] = "k-NN density ranking; not a posterior",
            };
        }
        if (method != "centroid") throw Error("set_input", "Use centroid or knn5");
        OddOneOutResult centroid = GeometricDecisions.CentroidOutliers(states);
        var probabilities = new JsonObject();
        for (int i = 0; i < centroid.Probabilities.Count; i++) probabilities[i.ToString(System.Globalization.CultureInfo.InvariantCulture)] = centroid.Probabilities[i];
        return new JsonObject
        {
            ["type"] = "set_membership",
            ["answer"] = centroid.Indices[0],
            ["probabilities"] = probabilities,
            ["confidence"] = centroid.Probabilities.Max(),
            ["calibrated"] = false,
            ["distances"] = new JsonArray(centroid.Distances.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()),
        };
    }

    private static JsonObject Shift(JsonObject question, float[][]? states, float[][]? textOther)
    {
        ReadThreshold(question);
        if (states is null || states.Length < 2 || !question.ContainsKey("batch_b"))
            throw Error("population_input", "Provide two populations");
        float[][] other = textOther ?? ReadVectors(question["batch_b"], "population_input");
        if (other.Length < 2) throw Error("population_input", "Provide two populations");
        double bandwidth = 1;
        if (question.ContainsKey("bandwidth") && (question["bandwidth"] is not JsonValue json ||
            !TryNumber(json, out bandwidth) || !double.IsFinite(bandwidth) || bandwidth <= 0))
            throw Error("population_input", "Bandwidth must be positive and finite");
        PopulationShiftResult result;
        try { result = PopulationShift.Test(states, other, bandwidth, permutations: 200); }
        catch (ArgumentException) { throw Error("population_input", "Invalid population-shift inputs"); }
        return new JsonObject
        {
            ["type"] = "population_shift",
            ["answer"] = result.Shifted,
            ["shifted"] = result.Shifted,
            ["p_value"] = result.PValue,
            ["effect_size"] = result.EffectSize,
            ["test"] = result.Test,
            ["probabilities"] = null,
            ["confidence"] = null,
            ["calibrated"] = false,
            ["p_value_is_posterior"] = false,
        };
    }

    private static double? ReadThreshold(JsonObject question)
    {
        if (question["threshold"] is not JsonNode node) return null;
        if (node is not JsonValue json || !TryNumber(json, out double number) ||
            !double.IsFinite(number) || number < 0 || number > 1)
            throw Error("threshold", "Threshold must be in [0,1]");
        return number;
    }

    private static double NormSquared(ReadOnlySpan<float> vector)
    {
        double result = 0;
        foreach (float value in vector) result += (double)value * value;
        return result;
    }

    private static float[] Mean(float[][] rows)
    {
        var result = new float[VennModel.Dimensions];
        foreach (float[] row in rows)
            for (int i = 0; i < result.Length; i++) result[i] += row[i] / rows.Length;
        return result;
    }

    private static void Normalize(Span<float> vector)
    {
        double norm = Math.Sqrt(NormSquared(vector));
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    private static string StateText(JsonNode? state)
    {
        if (state is JsonValue value && value.TryGetValue<string>(out string? text))
            return string.IsNullOrEmpty(text) ? throw Error("decision_text", "Text must not be empty") : text;
        if (state is not (JsonObject or JsonArray)) throw Error("decision_text", "Use text or a JSON object or array");
        if (state is JsonObject media && (media.ContainsKey("image") || media.ContainsKey("audio")))
            throw Error("experimental_media", "Raw media states are not implemented by this API", 400);
        if (HasTypedMedia(state)) throw Error("media_parts_unsupported", "Use text or a single raw media state", 400);
        if (state is JsonObject stateObject && stateObject.ContainsKey("text"))
        {
            CheckProfile(stateObject);
            if (stateObject["text"] is not JsonValue stateText || !stateText.TryGetValue<string>(out string? textValue))
                throw Error("decision_text", "Text must not be empty");
            return string.IsNullOrEmpty(textValue) ? throw Error("decision_text", "Text must not be empty") : textValue;
        }
        return Sort(state).ToJsonString(TextOptions);
    }

    private static void CheckProfile(JsonObject state)
    {
        string? profile = state.ContainsKey("profile") ? ReadString(state["profile"]) : "venn-1";
        string? revision = state.ContainsKey("revision") ? ReadString(state["revision"]) : VectorTag.Venn1Revision;
        if (profile != EmbedderProfile.Venn1.Id || revision != EmbedderProfile.Venn1.Revision)
            throw Error("decision_profile", "Re-embed and re-register to migrate profiles", 400);
    }

    private static string ReadQuestionText(JsonNode? value, string error, string code)
    {
        if (value is JsonValue json && json.TryGetValue<string>(out string? text))
            return string.IsNullOrEmpty(text) ? throw Error("decision_text", "Text must not be empty") : text;
        if (value is JsonObject or JsonArray)
        {
            if (HasTypedMedia(value)) throw Error("media_parts_unsupported", "Typed media parts cannot be serialized as text", 400);
            return Sort(value).ToJsonString(TextOptions);
        }
        throw Error(code, error);
    }

    private static bool HasTypedMedia(JsonNode? node)
    {
        if (node is JsonArray array) return array.Any(HasTypedMedia);
        if (node is not JsonObject obj) return false;
        string? type = ReadString(obj["type"]);
        return type is not null && new[] { "image", "image_url", "audio", "input_audio", "image_ref" }
            .Any(key => type == key && obj.ContainsKey(key)) || obj.Any(pair => HasTypedMedia(pair.Value));
    }

    private static JsonNode Sort(JsonNode node)
    {
        if (node is JsonArray array) return new JsonArray(array.Select(child => child is null ? null : Sort(child)).ToArray());
        if (node is JsonObject obj)
        {
            var sorted = new JsonObject();
            foreach ((string key, JsonNode? value) in obj.OrderBy(pair => pair.Key, StringComparer.Ordinal))
                sorted[key] = value is null ? null : Sort(value);
            return sorted;
        }
        return node.DeepClone();
    }

    private static JsonArray FloatArray(IEnumerable<float> values)
        => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());

    private static string? ReadString(JsonNode? value)
        => value is JsonValue json && json.TryGetValue<string>(out string? text) ? text : null;

    internal static bool TryNumber(JsonValue value, out double result)
    {
        if (value.TryGetValue<double>(out result)) return true;
        if (value.TryGetValue<float>(out float single)) { result = single; return true; }
        if (value.TryGetValue<decimal>(out decimal decimalValue)) { result = (double)decimalValue; return true; }
        if (value.TryGetValue<int>(out int integer)) { result = integer; return true; }
        if (value.TryGetValue<uint>(out uint unsignedInteger)) { result = unsignedInteger; return true; }
        if (value.TryGetValue<long>(out long longValue)) { result = longValue; return true; }
        if (value.TryGetValue<ulong>(out ulong unsignedValue)) { result = unsignedValue; return true; }
        result = 0;
        return false;
    }

    private static bool HasValue(JsonNode? value)
        => value switch
        {
            null => false,
            JsonArray array => array.Count > 0,
            JsonObject obj => obj.Count > 0,
            JsonValue json when json.TryGetValue<bool>(out bool boolean) => boolean,
            JsonValue json when json.TryGetValue<string>(out string? text) => !string.IsNullOrEmpty(text),
            _ => true,
        };

    private static int AddText(string value, List<string> texts)
    {
        int index = texts.Count;
        texts.Add(value);
        return index;
    }

    private static VennDecisionApiException Error(string code, string message, int status = 400)
        => new(code, message, status);

    private sealed record ImageState(ReadOnlyMemory<byte>[] Payloads, bool IsBatch);
    private sealed record AudioState(ReadOnlyMemory<byte>[] Payloads, bool IsBatch);
    private sealed record MappedCriterion(string Label, int TextIndex);
    private sealed record MappedQuestion(string Name, string Kind, int InstructionsIndex, string[] Labels,
        MappedCriterion[] Criteria, bool HasNull, JsonNode? CriteriaJson, string? Family)
    {
        public string? NullLabel => CriteriaJson is JsonObject criteria
            ? criteria.FirstOrDefault(pair => pair.Value is null).Key : null;
    }
}

/// <summary>A Decisions API contract error with an HTTP-compatible code and status.</summary>
public sealed class VennDecisionApiException(string code, string message, int status) : Exception(message)
{
    /// <summary>Stable error code for the client response.</summary>
    public string Code { get; } = code;
    /// <summary>HTTP status code associated with the error.</summary>
    public int Status { get; } = status;
}
