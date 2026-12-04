using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Streams pinned text vectors from a caller-owned Qdrant collection.</summary>
/// <remarks>The HTTP client and Qdrant collection remain owned by the caller.</remarks>
public sealed class QdrantAdapter
{
    private readonly HttpClient _client;
    private readonly string _collectionUrl;
    private readonly string? _vectorName;
    private readonly string? _outcomeKey;

    /// <summary>Create a reader for an unnamed or named pinned venn-1 text vector.</summary>
    public QdrantAdapter(HttpClient client, string endpoint, string collection, string? vectorName = null, string? outcomeKey = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _collectionUrl = QdrantOutcomeAdapter.CollectionUrl(endpoint, collection);
        if (vectorName is not null) ArgumentException.ThrowIfNullOrEmpty(vectorName);
        if (outcomeKey is not null) ArgumentException.ThrowIfNullOrEmpty(outcomeKey);
        _vectorName = vectorName;
        _outcomeKey = outcomeKey;
    }

    /// <summary>Scroll the collection in batches of up to 65,536 pinned vectors.</summary>
    /// <remarks>Non-null outcomes are returned as <see cref="JsonElement"/> values.</remarks>
    public IEnumerable<VectorBatch> Batches(int batchSize = 1024)
    {
        if (batchSize is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return Enumerate();

        IEnumerable<VectorBatch> Enumerate()
        {
            JsonNode? offset = null;
            var seenOffsets = new HashSet<string>(StringComparer.Ordinal);
            while (true)
            {
                var request = new JsonObject
                {
                    ["limit"] = batchSize,
                    ["with_payload"] = true,
                    ["with_vector"] = true,
                    ["offset"] = offset?.DeepClone(),
                };
                using JsonDocument response = QdrantOutcomeAdapter.Send(_client, HttpMethod.Post, _collectionUrl + "/points/scroll", request);
                if (!QdrantOutcomeAdapter.TryProperty(response.RootElement, "result", out JsonElement result) ||
                    !QdrantOutcomeAdapter.TryProperty(result, "points", out JsonElement points) || points.ValueKind != JsonValueKind.Array ||
                    points.GetArrayLength() > batchSize || !QdrantOutcomeAdapter.TryProperty(result, "next_page_offset", out JsonElement following))
                    throw new InvalidDataException("Qdrant returned an invalid scroll response.");
                var ids = new List<string>(points.GetArrayLength());
                var vectors = new List<float[]>(points.GetArrayLength());
                var outcomes = new List<object?>(points.GetArrayLength());
                foreach (JsonElement point in points.EnumerateArray())
                {
                    if (!QdrantOutcomeAdapter.TryProperty(point, "id", out JsonElement id) ||
                        id.ValueKind is not (JsonValueKind.String or JsonValueKind.Number) ||
                        !QdrantOutcomeAdapter.TryProperty(point, "vector", out JsonElement vector))
                        throw new InvalidDataException("Qdrant returned a point without an ID or vector.");
                    if (vector.ValueKind == JsonValueKind.Object &&
                        (_vectorName is null || !QdrantOutcomeAdapter.TryProperty(vector, _vectorName, out vector)))
                        throw new InvalidDataException("Select the pinned named vector.");
                    if (vector.ValueKind != JsonValueKind.Array) throw new InvalidDataException("Qdrant returned an invalid vector.");
                    float[]? values;
                    try { values = JsonSerializer.Deserialize<float[]>(vector.GetRawText()); }
                    catch (JsonException error) { throw new InvalidDataException("Qdrant returned an invalid vector.", error); }
                    try { values = VectorMath.ValidateAndCopy(values, VectorTag.Text.Dimensions, "vector"); }
                    catch (ArgumentException error) { throw new InvalidDataException("Qdrant returned an invalid vector.", error); }
                    ids.Add(id.ValueKind == JsonValueKind.String ? id.GetString()! : id.GetRawText());
                    vectors.Add(values);
                    outcomes.Add(_outcomeKey is not null && QdrantOutcomeAdapter.TryProperty(point, "payload", out JsonElement payload) &&
                        QdrantOutcomeAdapter.TryProperty(payload, _outcomeKey, out JsonElement outcome) && outcome.ValueKind != JsonValueKind.Null
                        ? outcome.Clone() : null);
                }
                if (following.ValueKind is not (JsonValueKind.Null or JsonValueKind.Number or JsonValueKind.String))
                    throw new InvalidDataException("Qdrant returned an invalid scroll cursor.");
                string? cursor = following.ValueKind == JsonValueKind.Null ? null : following.GetRawText();
                if (cursor is not null && !seenOffsets.Add(cursor)) throw new InvalidDataException("Qdrant scroll cursor did not advance.");
                if (ids.Count > 0) yield return new VectorBatch(ids.ToArray(), vectors.ToArray(), outcomes.ToArray());
                if (cursor is null) yield break;
                offset = JsonNode.Parse(cursor);
            }
        }
    }
}
