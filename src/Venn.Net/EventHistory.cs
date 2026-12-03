using System.Buffers;
using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>In-memory append-only decision history with single-parent branches and content-addressed event IDs.</summary>
/// <remarks>This records supplied JSON evidence; it is not persistent storage, encryption, or a causal state machine.</remarks>
public sealed class EventHistory
{
    private readonly object _gate = new();
    private readonly Dictionary<string, byte[]> _events = new(StringComparer.Ordinal);

    /// <summary>Create an event store with an encoded-JSON byte limit per event.</summary>
    public EventHistory(int maxEventBytes = 65_536)
    {
        if (maxEventBytes is < 1 or > 1_048_576) throw new ArgumentOutOfRangeException(nameof(maxEventBytes));
        MaxEventBytes = maxEventBytes;
    }

    /// <summary>Maximum UTF-8 bytes allowed in a canonical event.</summary>
    public int MaxEventBytes { get; }

    /// <summary>Number of distinct event records currently stored.</summary>
    public int Count { get { lock (_gate) return _events.Count; } }

    /// <summary>Append a new event (or reuse its identical content) and return its lowercase SHA-256 ID.</summary>
    public string Append(string branch, string kind, JsonNode? payload, JsonObject provenance, bool observed, string? parent = null)
    {
        if (parent is not null) _ = Get(parent);
        if (string.IsNullOrEmpty(branch) || string.IsNullOrEmpty(kind))
            throw new ArgumentException("Branch and event kind must be nonempty strings.");
        ArgumentNullException.ThrowIfNull(provenance);
        if (!provenance.TryGetPropertyValue("source", out JsonNode? source) || source is not JsonValue sourceValue ||
            !sourceValue.TryGetValue<string>(out string? sourceText) || string.IsNullOrEmpty(sourceText) ||
            !provenance.TryGetPropertyValue("revision", out JsonNode? revision) || revision is not JsonValue revisionValue ||
            !revisionValue.TryGetValue<string>(out string? revisionText) || string.IsNullOrEmpty(revisionText))
            throw new ArgumentException("Provenance must provide nonempty source and revision strings.", nameof(provenance));

        var record = new JsonObject
        {
            ["parent"] = parent,
            ["branch"] = branch,
            ["kind"] = kind,
            ["payload"] = payload?.DeepClone(),
            ["provenance"] = provenance.DeepClone(),
            ["observed"] = observed,
        };
        byte[] encoded = CanonicalJsonWriter.Encode(record);
        if (encoded.Length > MaxEventBytes) throw new ArgumentException("History event exceeds the configured byte limit.", nameof(payload));
        string id = Convert.ToHexString(SHA256.HashData(encoded)).ToLowerInvariant();
        lock (_gate)
        {
            if (_events.TryGetValue(id, out byte[]? previous) && !previous.AsSpan().SequenceEqual(encoded))
                throw new InvalidDataException("Digest collision for different event content.");
            _events[id] = encoded;
        }
        return id;
    }

    /// <summary>Return a detached event object containing its ID and original JSON values.</summary>
    public JsonObject Get(string eventId)
    {
        if (string.IsNullOrEmpty(eventId)) throw new ArgumentException("Unknown event ID.", nameof(eventId));
        lock (_gate)
        {
            if (!_events.TryGetValue(eventId, out byte[]? encoded)) throw new ArgumentException("Unknown event ID.", nameof(eventId));
            string actual = Convert.ToHexString(SHA256.HashData(encoded)).ToLowerInvariant();
            if (!string.Equals(actual, eventId, StringComparison.Ordinal))
                throw new InvalidDataException("Stored event content hash mismatch.");
            JsonObject record = JsonNode.Parse(encoded)?.AsObject() ?? throw new InvalidDataException("Stored event is not a JSON object.");
            record["id"] = eventId;
            return record;
        }
    }

    /// <summary>Return detached events from the root to <paramref name="eventId"/>; sibling branches are excluded.</summary>
    public IReadOnlyList<JsonObject> Lineage(string eventId)
    {
        var path = new List<JsonObject>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        string? current = eventId;
        while (current is not null)
        {
            if (!seen.Add(current)) throw new InvalidDataException("Cycle in history store.");
            JsonObject record = Get(current);
            path.Add(record);
            current = record["parent"]?.GetValue<string>();
        }
        path.Reverse();
        return path;
    }

    internal static byte[] CanonicalJson(JsonNode? value) => CanonicalJsonWriter.Encode(value);

    private static class CanonicalJsonWriter
    {
        private static readonly JsonWriterOptions WriterOptions = new()
        {
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            Indented = false,
            SkipValidation = false,
        };

        public static byte[] Encode(JsonNode? value)
        {
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream, WriterOptions)) Write(writer, value);
            return stream.ToArray();
        }

        private static void Write(Utf8JsonWriter writer, JsonNode? value)
        {
            switch (value)
            {
                case null:
                    writer.WriteNullValue();
                    break;
                case JsonObject obj:
                    writer.WriteStartObject();
                    foreach ((string key, JsonNode? child) in obj.OrderBy(pair => pair.Key, UnicodeComparer.Instance))
                    {
                        ValidateUnicode(key);
                        writer.WritePropertyName(key);
                        Write(writer, child);
                    }
                    writer.WriteEndObject();
                    break;
                case JsonArray array:
                    writer.WriteStartArray();
                    foreach (JsonNode? child in array) Write(writer, child);
                    writer.WriteEndArray();
                    break;
                case JsonValue jsonValue:
                    WriteValue(writer, jsonValue);
                    break;
                default:
                    throw new ArgumentException("History requires JSON values.", nameof(value));
            }
        }

        private static void WriteValue(Utf8JsonWriter writer, JsonValue value)
        {
            switch (value.GetValueKind())
            {
                case JsonValueKind.String:
                    string text = value.GetValue<string>();
                    ValidateUnicode(text);
                    writer.WriteStringValue(text);
                    return;
                case JsonValueKind.True:
                    writer.WriteBooleanValue(true);
                    return;
                case JsonValueKind.False:
                    writer.WriteBooleanValue(false);
                    return;
                case JsonValueKind.Number:
                    if (value.TryGetValue<JsonElement>(out JsonElement element))
                    {
                        string raw = element.GetRawText();
                        if (!raw.Contains('.') && !raw.Contains('e') && !raw.Contains('E'))
                        {
                            if (BigInteger.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out BigInteger integer))
                            {
                                writer.WriteRawValue(integer.ToString(CultureInfo.InvariantCulture));
                                return;
                            }
                        }
                        if (double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed) && double.IsFinite(parsed))
                        {
                            writer.WriteRawValue(PythonFormat.Float(parsed));
                            return;
                        }
                    }
                    if (TryInteger(value, out string integerValue))
                    {
                        writer.WriteRawValue(integerValue);
                        return;
                    }
                    if (value.TryGetValue<double>(out double number) && double.IsFinite(number))
                    {
                        writer.WriteRawValue(PythonFormat.Float(number));
                        return;
                    }
                    if (value.TryGetValue<float>(out float single) && float.IsFinite(single))
                    {
                        writer.WriteRawValue(PythonFormat.Float(single));
                        return;
                    }
                    if (value.TryGetValue<decimal>(out decimal decimalNumber))
                    {
                        double converted = (double)decimalNumber;
                        if (double.IsFinite(converted))
                        {
                            writer.WriteRawValue(PythonFormat.Float(converted));
                            return;
                        }
                    }
                    throw new ArgumentException("History requires finite integer or floating-point numbers.");
                default:
                    throw new ArgumentException("History requires native JSON values.");
            }
        }

        private static bool TryInteger(JsonValue value, out string result)
        {
            if (value.TryGetValue<sbyte>(out sbyte sbyteValue)) result = sbyteValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<byte>(out byte byteValue)) result = byteValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<short>(out short shortValue)) result = shortValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<ushort>(out ushort ushortValue)) result = ushortValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<int>(out int intValue)) result = intValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<uint>(out uint uintValue)) result = uintValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<long>(out long longValue)) result = longValue.ToString(CultureInfo.InvariantCulture);
            else if (value.TryGetValue<ulong>(out ulong ulongValue)) result = ulongValue.ToString(CultureInfo.InvariantCulture);
            else { result = string.Empty; return false; }
            return true;
        }

        private static void ValidateUnicode(string value)
        {
            ReadOnlySpan<char> remaining = value;
            while (!remaining.IsEmpty)
            {
                if (Rune.DecodeFromUtf16(remaining, out _, out int consumed) != OperationStatus.Done)
                    throw new ArgumentException("History strings must contain valid Unicode scalar values.");
                remaining = remaining[consumed..];
            }
        }

        private sealed class UnicodeComparer : IComparer<string>
        {
            public static UnicodeComparer Instance { get; } = new();

            public int Compare(string? left, string? right)
            {
                if (ReferenceEquals(left, right)) return 0;
                if (left is null) return -1;
                if (right is null) return 1;
                ReadOnlySpan<char> a = left, b = right;
                while (!a.IsEmpty && !b.IsEmpty)
                {
                    OperationStatus statusA = Rune.DecodeFromUtf16(a, out Rune runeA, out int usedA);
                    OperationStatus statusB = Rune.DecodeFromUtf16(b, out Rune runeB, out int usedB);
                    if (statusA != OperationStatus.Done || statusB != OperationStatus.Done)
                        throw new ArgumentException("History object keys must contain valid Unicode scalar values.");
                    int compare = runeA.Value.CompareTo(runeB.Value);
                    if (compare != 0) return compare;
                    a = a[usedA..];
                    b = b[usedB..];
                }
                return a.IsEmpty ? (b.IsEmpty ? 0 : -1) : 1;
            }
        }
    }
}
