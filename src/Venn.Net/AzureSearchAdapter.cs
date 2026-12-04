using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Streams retrievable pinned text vectors from an Azure AI Search index.</summary>
/// <remarks>The string key must be filterable and sortable; scans are not snapshot isolated.</remarks>
public sealed class AzureSearchAdapter
{
    private readonly HttpClient _client;
    private readonly string _url, _id, _vector;
    private readonly string? _outcome;

    /// <summary>Create a reader using a caller-owned, authenticated HTTP client.</summary>
    public AzureSearchAdapter(HttpClient client, string endpoint, string index, string idField = "id",
        string vectorField = "embedding", string? outcomeField = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _url = AzureSearchCommon.Url(endpoint, index);
        _id = AzureSearchCommon.Field(idField);
        _vector = AzureSearchCommon.Field(vectorField);
        _outcome = outcomeField is null ? null : AzureSearchCommon.Field(outcomeField);
    }

    /// <summary>Scan in key order in batches of at most 1,000 documents.</summary>
    /// <remarks>Non-null outcomes are returned as <see cref="JsonElement"/> values.</remarks>
    public IEnumerable<VectorBatch> Batches(int batchSize = 1024)
    {
        if (batchSize is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return Enumerate();

        IEnumerable<VectorBatch> Enumerate()
        {
            int limit = Math.Min(batchSize, 1000);
            string? after = null;
            while (true)
            {
                var request = new JsonObject
                {
                    ["search"] = "*",
                    ["select"] = string.Join(',', _outcome is null ? [_id, _vector] : new[] { _id, _vector, _outcome }),
                    ["orderby"] = _id + " asc",
                    ["top"] = limit,
                };
                if (after is not null) request["filter"] = _id + " gt " + AzureSearchCommon.Literal(after);
                using JsonDocument response = QdrantOutcomeAdapter.Send(_client, HttpMethod.Post, _url, request);
                JsonElement documents = AzureSearchCommon.Documents(response.RootElement, limit);
                if (documents.GetArrayLength() == 0)
                {
                    if (QdrantOutcomeAdapter.TryProperty(response.RootElement, "@odata.nextLink", out _))
                        throw new InvalidDataException("Azure AI Search returned an empty page with a continuation.");
                    yield break;
                }
                var ids = new List<string>();
                var vectors = new List<float[]>();
                var outcomes = new List<object?>();
                foreach (JsonElement row in documents.EnumerateArray())
                {
                    if (!QdrantOutcomeAdapter.TryProperty(row, _id, out JsonElement id) || id.ValueKind != JsonValueKind.String ||
                        !QdrantOutcomeAdapter.TryProperty(row, _vector, out JsonElement vector) || vector.ValueKind != JsonValueKind.Array)
                        throw new InvalidDataException("Azure AI Search returned a document without a string key or vector.");
                    string key = id.GetString()!;
                    if (after is not null && string.CompareOrdinal(key, after) <= 0)
                        throw new InvalidDataException("Azure AI Search key cursor did not advance.");
                    float[]? values;
                    try { values = JsonSerializer.Deserialize<float[]>(vector.GetRawText()); }
                    catch (JsonException error) { throw new InvalidDataException("Azure AI Search returned an invalid vector.", error); }
                    try { values = VectorMath.ValidateAndCopy(values, VectorTag.Text.Dimensions, "vector"); }
                    catch (ArgumentException error) { throw new InvalidDataException("Azure AI Search returned an invalid vector.", error); }
                    ids.Add(key);
                    vectors.Add(values);
                    outcomes.Add(_outcome is not null && QdrantOutcomeAdapter.TryProperty(row, _outcome, out JsonElement value) &&
                        value.ValueKind != JsonValueKind.Null ? value.Clone() : null);
                    after = key;
                }
                yield return new VectorBatch(ids, vectors, outcomes);
            }
        }
    }
}

internal static class AzureSearchCommon
{
    internal static string Url(string endpoint, string index)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(endpoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(index);
        if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttps && uri.Scheme != Uri.UriSchemeHttp) ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0 || uri.AbsolutePath != "/")
            throw new ArgumentException("Use an HTTP(S) search service endpoint without credentials, path, query or fragment.", nameof(endpoint));
        if (index.Any(c => !char.IsAsciiLetterOrDigit(c) && c != '-'))
            throw new ArgumentException("Use a simple search index name.", nameof(index));
        return endpoint.TrimEnd('/') + "/indexes('" + index + "')/docs/search.post.search?api-version=2024-07-01";
    }

    internal static string Field(string value)
    {
        if (string.IsNullOrEmpty(value) || !char.IsAsciiLetter(value[0]) ||
            value.Any(c => !char.IsAsciiLetterOrDigit(c) && c != '_'))
            throw new ArgumentException("Use simple Azure AI Search field names.", nameof(value));
        return value;
    }

    internal static string Literal(object? value) => value switch
    {
        null => "null",
        string text => "'" + text.Replace("'", "''", StringComparison.Ordinal) + "'",
        bool boolean => boolean ? "true" : "false",
        IFormattable number => number.ToString(null, CultureInfo.InvariantCulture),
        _ => throw new ArgumentException("Azure AI Search filters require finite scalar values.", nameof(value)),
    };

    internal static JsonElement Documents(JsonElement root, int limit)
    {
        if (!QdrantOutcomeAdapter.TryProperty(root, "value", out JsonElement rows) ||
            rows.ValueKind != JsonValueKind.Array || rows.GetArrayLength() > limit)
            throw new InvalidDataException("Azure AI Search returned an invalid document list.");
        return rows;
    }
}
