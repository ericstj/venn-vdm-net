using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Python's text forms for values upstream hashes or prints: <c>repr(float)</c> and <c>json.dumps</c>.</summary>
internal static class PythonFormat
{
    /// <summary>Python's <c>repr(float)</c>: shortest round-trip digits, exponent form outside 1e-4 .. 1e16.</summary>
    public static string Float(double value)
    {
        if (double.IsNaN(value)) return "NaN";
        if (double.IsInfinity(value)) return value > 0 ? "Infinity" : "-Infinity";
        string sign = value < 0 || (value == 0 && double.IsNegative(value)) ? "-" : "";
        if (value == 0) return sign + "0.0";
        string text = Math.Abs(value).ToString("R", CultureInfo.InvariantCulture);
        int e = text.IndexOfAny(['E', 'e']);
        int exponent = e < 0 ? 0 : int.Parse(text.AsSpan(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        string mantissa = e < 0 ? text : text[..e];
        int dot = mantissa.IndexOf('.');
        string digits = dot < 0 ? mantissa : mantissa.Remove(dot, 1);
        int point = (dot < 0 ? mantissa.Length : dot) + exponent;
        int leading = digits.Length - digits.TrimStart('0').Length;
        digits = digits.Trim('0');
        point -= leading;
        if (point is > -4 and <= 16)
        {
            if (point <= 0) return sign + "0." + new string('0', -point) + digits;
            if (point >= digits.Length) return sign + digits + new string('0', point - digits.Length) + ".0";
            return sign + digits[..point] + "." + digits[point..];
        }
        int power = point - 1;
        return sign + digits[0] + (digits.Length > 1 ? "." + digits[1..] : "") + "e" + (power < 0 ? "-" : "+") +
            Math.Abs(power).ToString("00", CultureInfo.InvariantCulture);
    }

    /// <summary>Python's <c>json.dumps(value, sort_keys=sortKeys)</c> with its default separators.</summary>
    public static string Dumps(JsonNode? node, bool sortKeys = true)
    {
        var builder = new StringBuilder();
        Dump(builder, node, sortKeys);
        return builder.ToString();
    }

    /// <summary>Write indented JSON whose floats keep Python's text, so upstream re-serializes them identically.</summary>
    public static void Write(Stream stream, JsonNode node)
    {
        using var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true });
        Write(writer, node);
    }

    private static void Write(Utf8JsonWriter writer, JsonNode? node)
    {
        switch (node)
        {
            case null: writer.WriteNullValue(); break;
            case JsonObject value:
                writer.WriteStartObject();
                foreach ((string key, JsonNode? item) in value)
                {
                    writer.WritePropertyName(key);
                    Write(writer, item);
                }
                writer.WriteEndObject();
                break;
            case JsonArray value:
                writer.WriteStartArray();
                foreach (JsonNode? item in value) Write(writer, item);
                writer.WriteEndArray();
                break;
            default:
                if (node.GetValueKind() == JsonValueKind.Number) writer.WriteRawValue(Number(node.AsValue()));
                else node.WriteTo(writer);
                break;
        }
    }

    private static void Dump(StringBuilder builder, JsonNode? node, bool sortKeys)
    {
        switch (node)
        {
            case null: builder.Append("null"); break;
            case JsonObject value:
                builder.Append('{');
                IEnumerable<KeyValuePair<string, JsonNode?>> items = sortKeys ? value.OrderBy(item => item.Key, StringComparer.Ordinal) : value;
                bool first = true;
                foreach ((string key, JsonNode? item) in items)
                {
                    if (!first) builder.Append(", ");
                    first = false;
                    String(builder, key);
                    builder.Append(": ");
                    Dump(builder, item, sortKeys);
                }
                builder.Append('}');
                break;
            case JsonArray value:
                builder.Append('[');
                for (int i = 0; i < value.Count; i++)
                {
                    if (i > 0) builder.Append(", ");
                    Dump(builder, value[i], sortKeys);
                }
                builder.Append(']');
                break;
            default:
                switch (node.GetValueKind())
                {
                    case JsonValueKind.String: String(builder, node.GetValue<string>()); break;
                    case JsonValueKind.True: builder.Append("true"); break;
                    case JsonValueKind.False: builder.Append("false"); break;
                    case JsonValueKind.Number: builder.Append(Number(node.AsValue())); break;
                    default: builder.Append("null"); break;
                }
                break;
        }
    }

    /// <summary>Integers stay integers; anything written or parsed as a float takes Python's float form.</summary>
    private static string Number(JsonValue value)
    {
        string raw = value.ToJsonString();
        bool integral = (value.TryGetValue(out int _) || value.TryGetValue(out long _)) && raw.IndexOfAny(['.', 'e', 'E']) < 0;
        return integral ? raw : Float(value.GetValue<double>());
    }

    private static void String(StringBuilder builder, string value)
    {
        builder.Append('"');
        foreach (char c in value)
        {
            switch (c)
            {
                case '"': builder.Append("\\\""); break;
                case '\\': builder.Append("\\\\"); break;
                case '\n': builder.Append("\\n"); break;
                case '\r': builder.Append("\\r"); break;
                case '\t': builder.Append("\\t"); break;
                case '\b': builder.Append("\\b"); break;
                case '\f': builder.Append("\\f"); break;
                default:
                    if (c < 0x20 || c > 0x7e) builder.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else builder.Append(c);
                    break;
            }
        }
        builder.Append('"');
    }
}
