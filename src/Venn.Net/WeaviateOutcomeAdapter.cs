using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Searches a caller-owned Weaviate collection using its configured distance metric.</summary>
public sealed class WeaviateOutcomeAdapter : IOutcomeAdapter
{
    private readonly HttpClient _client;
    private readonly string _url;
    private readonly string _collection;
    private readonly string _optionKey;
    private readonly string _outcomeKey;

    /// <summary>Create an adapter for an existing collection with an unnamed vector.</summary>
    public WeaviateOutcomeAdapter(HttpClient client, string endpoint, string collection, VectorTag tag,
        string optionKey = "option", string outcomeKey = "outcome")
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _url = WeaviateAdapter.ValidateEndpoint(endpoint) + "/v1/graphql";
        _collection = WeaviateAdapter.ValidateName(collection, nameof(collection), collection: true);
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        _optionKey = WeaviateAdapter.ValidateName(optionKey, nameof(optionKey));
        _outcomeKey = WeaviateAdapter.ValidateName(outcomeKey, nameof(outcomeKey));
    }

    /// <inheritdoc />
    public VectorTag Tag { get; }
    /// <inheritdoc />
    public string ReadAfterWrite => "backend replication consistency; no immediate external-write guarantee";
    /// <inheritdoc />
    public string Distance => "backend_distance";

    /// <inheritdoc />
    public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(options);
        if (exactMatch) throw new NotSupportedException("Weaviate does not implement exact-key utility overrides.");
        if (queries.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(queries));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        if (filters is not null) OutcomeStore.ValidateFilters(filters);
        float[][] vectors = queries.Select(query => VectorMath.ValidateAndCopy(query, Tag.Dimensions, nameof(queries))).ToArray();
        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(options.Count, StringComparer.Ordinal);
        foreach (string option in options)
        {
            var clauses = new List<string> { Filter(_optionKey, option) };
            if (filters is not null)
                foreach ((string key, object? value) in filters) clauses.Add(Filter(key, value));
            string where = "{operator:And,operands:[" + string.Join(',', clauses) + "]}";
            var rows = new IReadOnlyList<OutcomeEvidence>[vectors.Length];
            for (int i = 0; i < vectors.Length; i++)
            {
                string vector = JsonSerializer.Serialize(vectors[i]);
                string query = $"{{Get{{{_collection}(nearVector:{{vector:{vector}}},where:{where},limit:{k}){{{_outcomeKey} _additional{{id distance}}}}}}}}";
                using JsonDocument response = WeaviateAdapter.Send(_client, HttpMethod.Post, _url, new JsonObject { ["query"] = query });
                JsonElement root = response.RootElement;
                if (WeaviateAdapter.TryProperty(root, "errors", out JsonElement errors) && errors.ValueKind == JsonValueKind.Array && errors.GetArrayLength() > 0)
                    throw new InvalidDataException("Weaviate GraphQL error: " + errors.GetRawText());
                if (!WeaviateAdapter.TryProperty(root, "data", out JsonElement data) ||
                    !WeaviateAdapter.TryProperty(data, "Get", out JsonElement get) ||
                    !WeaviateAdapter.TryProperty(get, _collection, out JsonElement objects) ||
                    objects.ValueKind != JsonValueKind.Array || objects.GetArrayLength() > k)
                    throw new InvalidDataException("Weaviate returned an invalid object list.");
                var evidence = new List<OutcomeEvidence>();
                foreach (JsonElement item in objects.EnumerateArray())
                {
                    if (!WeaviateAdapter.TryProperty(item, _outcomeKey, out JsonElement outcomeValue) ||
                        outcomeValue.ValueKind != JsonValueKind.Number || !outcomeValue.TryGetDouble(out double outcome) || !double.IsFinite(outcome) ||
                        !WeaviateAdapter.TryProperty(item, "_additional", out JsonElement additional) ||
                        !WeaviateAdapter.TryProperty(additional, "id", out JsonElement id) || id.ValueKind != JsonValueKind.String ||
                        !Guid.TryParse(id.GetString(), out _) ||
                        !WeaviateAdapter.TryProperty(additional, "distance", out JsonElement distanceValue) ||
                        distanceValue.ValueKind != JsonValueKind.Number || !distanceValue.TryGetDouble(out double distance) || !double.IsFinite(distance))
                        throw new InvalidDataException("Weaviate returned invalid outcome evidence.");
                    evidence.Add(new OutcomeEvidence(id.GetString()!, outcome, distance));
                }
                rows[i] = evidence;
            }
            result.Add(option, rows);
        }
        return result;
    }

    private static string Filter(string key, object? value)
    {
        WeaviateAdapter.ValidateName(key, nameof(key));
        string path = JsonSerializer.Serialize(key);
        if (value is null) return $"{{path:[{path}],operator:IsNull,valueBoolean:true}}";
        string field, literal;
        switch (value)
        {
            case string text: field = "valueText"; literal = JsonSerializer.Serialize(text); break;
            case bool boolean: field = "valueBoolean"; literal = boolean ? "true" : "false"; break;
            case float or double: field = "valueNumber"; literal = Convert.ToDouble(value, CultureInfo.InvariantCulture).ToString("R", CultureInfo.InvariantCulture); break;
            case ulong number when number > long.MaxValue:
                throw new ArgumentException("Weaviate integer filters must fit in a signed 64-bit integer.", nameof(value));
            default: field = "valueInt"; literal = Convert.ToInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture); break;
        }
        return $"{{path:[{path}],operator:Equal,{field}:{literal}}}";
    }
}
