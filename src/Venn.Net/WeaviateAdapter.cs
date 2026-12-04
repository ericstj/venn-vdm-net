using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Streams pinned text vectors from a caller-owned Weaviate collection.</summary>
public sealed class WeaviateAdapter
{
    private readonly HttpClient _client;
    private readonly string _endpoint;
    private readonly string _collection;
    private readonly string _vectorName;
    private readonly string? _outcomeKey;

    /// <summary>Create a reader for an unnamed or named pinned venn-1 text vector.</summary>
    public WeaviateAdapter(HttpClient client, string endpoint, string collection, string vectorName = "default", string? outcomeKey = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _endpoint = ValidateEndpoint(endpoint);
        _collection = ValidateName(collection, nameof(collection), collection: true);
        ArgumentException.ThrowIfNullOrEmpty(vectorName);
        if (outcomeKey is not null) ValidateName(outcomeKey, nameof(outcomeKey));
        _vectorName = vectorName;
        _outcomeKey = outcomeKey;
    }

    /// <summary>Scroll the collection in batches; non-null outcomes are returned as <see cref="JsonElement"/> values.</summary>
    public IEnumerable<VectorBatch> Batches(int batchSize = 1024)
    {
        if (batchSize is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return Enumerate();

        IEnumerable<VectorBatch> Enumerate()
        {
            string? cursor = null;
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            while (true)
            {
                string url = $"{_endpoint}/v1/objects?class={_collection}&include=vector&limit={batchSize}";
                if (cursor is not null) url += "&after=" + Uri.EscapeDataString(cursor);
                using JsonDocument response = Send(_client, HttpMethod.Get, url, null);
                if (!TryProperty(response.RootElement, "objects", out JsonElement objects) || objects.ValueKind != JsonValueKind.Array ||
                    objects.GetArrayLength() > batchSize)
                    throw new InvalidDataException("Weaviate returned an invalid object list.");
                var ids = new List<string>(objects.GetArrayLength());
                var vectors = new List<float[]>(objects.GetArrayLength());
                var outcomes = new List<object?>(objects.GetArrayLength());
                var pageIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (JsonElement item in objects.EnumerateArray())
                {
                    if (!TryProperty(item, "id", out JsonElement id) || id.ValueKind != JsonValueKind.String ||
                        !Guid.TryParse(id.GetString(), out _) || !pageIds.Add(id.GetString()!))
                        throw new InvalidDataException("Weaviate returned an invalid or repeated object ID.");
                    JsonElement vector;
                    if (TryProperty(item, "vectors", out JsonElement named) && named.ValueKind == JsonValueKind.Object)
                    {
                        if (!TryProperty(named, _vectorName, out vector)) throw new InvalidDataException("Select the pinned named vector.");
                    }
                    else if (!TryProperty(item, "vector", out vector)) throw new InvalidDataException("Weaviate returned an object without a vector.");
                    if (vector.ValueKind != JsonValueKind.Array) throw new InvalidDataException("Weaviate returned an invalid vector.");
                    float[]? values;
                    try { values = JsonSerializer.Deserialize<float[]>(vector.GetRawText()); }
                    catch (JsonException error) { throw new InvalidDataException("Weaviate returned an invalid vector.", error); }
                    try { values = VectorMath.ValidateAndCopy(values, VectorTag.Text.Dimensions, "vector"); }
                    catch (ArgumentException error) { throw new InvalidDataException("Weaviate returned an invalid vector.", error); }
                    ids.Add(id.GetString()!);
                    vectors.Add(values);
                    outcomes.Add(_outcomeKey is not null && TryProperty(item, "properties", out JsonElement properties) &&
                        TryProperty(properties, _outcomeKey, out JsonElement outcome) && outcome.ValueKind != JsonValueKind.Null
                        ? outcome.Clone() : null);
                }
                if (ids.Count == batchSize && !seen.Add(ids[^1]))
                    throw new InvalidDataException("Weaviate scroll cursor did not advance.");
                if (ids.Count > 0) yield return new VectorBatch(ids.ToArray(), vectors.ToArray(), outcomes.ToArray());
                if (ids.Count < batchSize) yield break;
                cursor = ids[^1];
            }
        }
    }

    internal static string ValidateEndpoint(string endpoint)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(endpoint);
        if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0)
            throw new ArgumentException("Use an HTTP(S) Weaviate endpoint without credentials, query or fragment.", nameof(endpoint));
        return endpoint.TrimEnd('/');
    }

    internal static string ValidateName(string name, string parameter, bool collection = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(name, parameter);
        if ((collection ? name[0] is not (>= 'A' and <= 'Z') : !char.IsAsciiLetter(name[0]) && name[0] != '_') ||
            name.Any(character => !char.IsAsciiLetterOrDigit(character) && character != '_'))
            throw new ArgumentException("Use a Weaviate GraphQL identifier.", parameter);
        return name;
    }

    internal static bool TryProperty(JsonElement element, string name, out JsonElement value)
    {
        if (element.ValueKind == JsonValueKind.Object) return element.TryGetProperty(name, out value);
        value = default;
        return false;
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
