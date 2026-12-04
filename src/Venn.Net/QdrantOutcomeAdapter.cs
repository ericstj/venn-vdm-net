using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Searches a Qdrant collection with an unnamed Euclidean vector.</summary>
/// <remarks>The HTTP client and Qdrant collection remain owned by the caller. Searches are synchronous.</remarks>
public sealed class QdrantOutcomeAdapter : IOutcomeAdapter
{
    private readonly HttpClient _client;
    private readonly string _collectionUrl;
    private readonly string _optionKey;
    private readonly string _outcomeKey;
    private readonly bool _exact;

    /// <summary>Create an adapter for an existing Qdrant collection and validate its vector configuration.</summary>
    public QdrantOutcomeAdapter(HttpClient client, string endpoint, string collection, VectorTag tag,
        string optionKey = "option", string outcomeKey = "outcome", bool exact = false)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        ArgumentException.ThrowIfNullOrEmpty(optionKey);
        ArgumentException.ThrowIfNullOrEmpty(outcomeKey);
        _collectionUrl = CollectionUrl(endpoint, collection);
        _optionKey = optionKey;
        _outcomeKey = outcomeKey;
        _exact = exact;

        using JsonDocument metadata = Send(_client, HttpMethod.Get, _collectionUrl, null);
        if (!TryProperty(metadata.RootElement, "result", out JsonElement result) ||
            !TryProperty(result, "config", out JsonElement config) ||
            !TryProperty(config, "params", out JsonElement parameters) ||
            !TryProperty(parameters, "vectors", out JsonElement vectors) ||
            !TryProperty(vectors, "size", out JsonElement size) || size.ValueKind != JsonValueKind.Number ||
            !size.TryGetInt32(out int dimensions) || dimensions != tag.Dimensions ||
            !TryProperty(vectors, "distance", out JsonElement distance) || distance.ValueKind != JsonValueKind.String || distance.GetString() != "Euclid")
            throw new ArgumentException("The collection must use an unnamed tag-sized Euclidean vector.", nameof(collection));
    }

    /// <inheritdoc />
    public VectorTag Tag { get; }
    /// <inheritdoc />
    public string ReadAfterWrite => "visible after the app's completed wait=true upsert";
    /// <inheritdoc />
    public string Distance => "squared_l2";

    /// <inheritdoc />
    public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(options);
        if (exactMatch) throw new NotSupportedException("Qdrant does not implement exact-key utility overrides.");
        if (queries.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(queries));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        if (filters is not null) OutcomeStore.ValidateFilters(filters);
        float[][] vectors = queries.Select(query => VectorMath.ValidateAndCopy(query, Tag.Dimensions, nameof(queries))).ToArray();
        var filterConditions = new JsonArray();
        if (filters is not null)
            foreach ((string key, object? value) in filters) filterConditions.Add(Filter(key, value));

        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(options.Count, StringComparer.Ordinal);
        foreach (string option in options)
        {
            var conditions = new JsonArray(Filter(_optionKey, option));
            foreach (JsonNode? condition in filterConditions) conditions.Add(condition!.DeepClone());
            var rows = new IReadOnlyList<OutcomeEvidence>[vectors.Length];
            for (int i = 0; i < vectors.Length; i++)
            {
                var request = new JsonObject
                {
                    ["query"] = JsonSerializer.SerializeToNode(vectors[i]),
                    ["filter"] = new JsonObject { ["must"] = conditions.DeepClone() },
                    ["limit"] = k,
                    ["with_payload"] = new JsonArray(_outcomeKey),
                    ["params"] = new JsonObject { ["exact"] = _exact },
                };
                using JsonDocument response = Send(_client, HttpMethod.Post, _collectionUrl + "/points/query", request);
                if (!TryProperty(response.RootElement, "result", out JsonElement queryResult) ||
                    !TryProperty(queryResult, "points", out JsonElement points) || points.ValueKind != JsonValueKind.Array || points.GetArrayLength() > k)
                    throw new InvalidDataException("Qdrant returned an invalid point list.");
                var evidence = new List<OutcomeEvidence>();
                foreach (JsonElement point in points.EnumerateArray())
                {
                    if (!TryProperty(point, "id", out JsonElement id) || id.ValueKind is not (JsonValueKind.String or JsonValueKind.Number) ||
                        !TryProperty(point, "score", out JsonElement score) || score.ValueKind != JsonValueKind.Number ||
                        !score.TryGetDouble(out double distance) || !double.IsFinite(distance) || distance < 0 ||
                        !TryProperty(point, "payload", out JsonElement payload) ||
                        !TryProperty(payload, _outcomeKey, out JsonElement value) || value.ValueKind != JsonValueKind.Number ||
                        !value.TryGetDouble(out double outcome) || !double.IsFinite(outcome))
                        throw new InvalidDataException("Qdrant returned invalid outcome evidence.");
                    double squared = distance * distance;
                    if (!double.IsFinite(squared)) throw new InvalidDataException("Qdrant returned an invalid distance.");
                    evidence.Add(new OutcomeEvidence(id.ValueKind == JsonValueKind.String ? id.GetString()! : id.GetRawText(), outcome, squared));
                }
                rows[i] = evidence;
            }
            result.Add(option, rows);
        }
        return result;
    }

    private static JsonObject Filter(string key, object? value)
    {
        if (value is null) return new JsonObject { ["is_null"] = new JsonObject { ["key"] = key } };
        if (value is float or double)
            return new JsonObject
            {
                ["key"] = key,
                ["range"] = new JsonObject
                { ["gte"] = JsonSerializer.SerializeToNode(value), ["lte"] = JsonSerializer.SerializeToNode(value) }
            };
        if (value is ulong unsigned && unsigned > long.MaxValue)
            throw new ArgumentException("Qdrant integer filters must fit in a signed 64-bit integer.", nameof(value));
        return new JsonObject { ["key"] = key, ["match"] = new JsonObject { ["value"] = JsonSerializer.SerializeToNode(value) } };
    }

    internal static bool TryProperty(JsonElement element, string name, out JsonElement value)
    {
        if (element.ValueKind == JsonValueKind.Object) return element.TryGetProperty(name, out value);
        value = default;
        return false;
    }

    internal static string CollectionUrl(string endpoint, string collection)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(endpoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(collection);
        if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0)
            throw new ArgumentException("Use an HTTP(S) Qdrant endpoint without credentials, query or fragment.", nameof(endpoint));
        if (collection is "." or ".." || collection.Any(character =>
            !char.IsAsciiLetterOrDigit(character) && character is not ('_' or '-' or '.')))
            throw new ArgumentException("Use a simple Qdrant collection name.", nameof(collection));
        return endpoint.TrimEnd('/') + "/collections/" + Uri.EscapeDataString(collection);
    }

    internal static JsonDocument Send(HttpClient client, HttpMethod method, string url, JsonNode? body)
    {
        using var request = new HttpRequestMessage(method, url);
        if (body is not null) request.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        using HttpResponseMessage response = client.Send(request);
        response.EnsureSuccessStatusCode();
        using Stream stream = response.Content.ReadAsStream();
        return JsonDocument.Parse(stream);
    }
}
