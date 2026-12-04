using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Searches Azure AI Search using its configured vector metric.</summary>
/// <remarks>The caller owns the authenticated client and configures the index's fields and metric.</remarks>
public sealed class AzureSearchOutcomeAdapter : IOutcomeAdapter
{
    private readonly HttpClient _client;
    private readonly string _url, _id, _vector, _option, _outcome;
    private readonly bool _exhaustive;

    /// <summary>Create an outcome adapter for an existing index.</summary>
    public AzureSearchOutcomeAdapter(HttpClient client, string endpoint, string index, VectorTag tag,
        string idField = "id", string vectorField = "embedding", string optionField = "option",
        string outcomeField = "outcome", bool exhaustive = false)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _url = AzureSearchCommon.Url(endpoint, index);
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        _id = AzureSearchCommon.Field(idField);
        _vector = AzureSearchCommon.Field(vectorField);
        _option = AzureSearchCommon.Field(optionField);
        _outcome = AzureSearchCommon.Field(outcomeField);
        _exhaustive = exhaustive;
    }

    /// <inheritdoc />
    public VectorTag Tag { get; }
    /// <inheritdoc />
    public string ReadAfterWrite => "eventual indexing visibility; app must poll search after writes";
    /// <inheritdoc />
    public string Distance => "backend_distance";

    /// <inheritdoc />
    public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(options);
        if (exactMatch) throw new NotSupportedException("Azure AI Search does not implement exact-key utility overrides.");
        if (queries.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(queries));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1000) throw new ArgumentOutOfRangeException(nameof(k));
        if (filters is not null) OutcomeStore.ValidateFilters(filters);
        string[] conditions = filters?.Select(pair => AzureSearchCommon.Field(pair.Key) + " eq " + AzureSearchCommon.Literal(pair.Value)).ToArray() ?? [];
        float[][] vectors = queries.Select(query => VectorMath.ValidateAndCopy(query, Tag.Dimensions, nameof(queries))).ToArray();
        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(StringComparer.Ordinal);
        foreach (string option in options)
        {
            string filter = string.Join(" and ", new[] { _option + " eq " + AzureSearchCommon.Literal(option) }.Concat(conditions));
            var rows = new IReadOnlyList<OutcomeEvidence>[vectors.Length];
            for (int i = 0; i < vectors.Length; i++)
            {
                JsonObject request = new()
                {
                    ["vectorQueries"] = new JsonArray(new JsonObject
                    {
                        ["kind"] = "vector",
                        ["vector"] = JsonSerializer.SerializeToNode(vectors[i]),
                        ["fields"] = _vector,
                        ["k"] = k,
                        ["exhaustive"] = _exhaustive,
                    }),
                    ["vectorFilterMode"] = "preFilter",
                    ["filter"] = filter,
                    ["top"] = k,
                    ["select"] = _id + "," + _outcome,
                };
                var evidence = new List<OutcomeEvidence>();
                while (true)
                {
                    using JsonDocument response = QdrantOutcomeAdapter.Send(_client, HttpMethod.Post, _url, request);
                    JsonElement documents = AzureSearchCommon.Documents(response.RootElement, k - evidence.Count);
                    foreach (JsonElement row in documents.EnumerateArray())
                    {
                        if (!QdrantOutcomeAdapter.TryProperty(row, _id, out JsonElement id) || id.ValueKind != JsonValueKind.String ||
                            !QdrantOutcomeAdapter.TryProperty(row, _outcome, out JsonElement outcome) || outcome.ValueKind != JsonValueKind.Number ||
                            !outcome.TryGetDouble(out double value) || !double.IsFinite(value) ||
                            !QdrantOutcomeAdapter.TryProperty(row, "@search.score", out JsonElement scoreElement) || scoreElement.ValueKind != JsonValueKind.Number ||
                            !scoreElement.TryGetDouble(out double score) || !double.IsFinite(score) || score <= 0 || score > 1)
                            throw new InvalidDataException("Azure AI Search returned invalid outcome evidence.");
                        double distance = (1 - score) / score;
                        if (!double.IsFinite(distance)) throw new InvalidDataException("Azure AI Search returned an invalid distance.");
                        evidence.Add(new OutcomeEvidence(id.GetString()!, value, distance));
                    }
                    if (!QdrantOutcomeAdapter.TryProperty(response.RootElement, "@odata.nextLink", out _)) break;
                    if (documents.GetArrayLength() == 0 || evidence.Count >= k ||
                        !QdrantOutcomeAdapter.TryProperty(response.RootElement, "@search.nextPageParameters", out JsonElement next) ||
                        next.ValueKind != JsonValueKind.Object)
                        throw new InvalidDataException("Azure AI Search returned an invalid continuation.");
                    request = JsonNode.Parse(next.GetRawText())!.AsObject();
                }
                rows[i] = evidence;
            }
            result.Add(option, rows);
        }
        return result;
    }
}
