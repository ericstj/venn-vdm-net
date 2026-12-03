using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Optional experimental §1-shaped external-reference projection of a canonical event-history lineage.</summary>
/// <remarks>The packet contains IDs, not payloads; exact recovery requires the original <see cref="EventHistory"/>.</remarks>
public static class TrasgoHistory
{
    /// <summary>Project the root-to-head event IDs into a deterministic reference packet.</summary>
    public static JsonObject Project(EventHistory history, string head)
    {
        ArgumentNullException.ThrowIfNull(history);
        IReadOnlyList<JsonObject> events = history.Lineage(head);
        if (events.Count == 0) throw new ArgumentException("Cannot project an empty event lineage.", nameof(head));
        string[] ids = events.Select(item => item["id"]!.GetValue<string>()).ToArray();
        return new JsonObject
        {
            ["§"] = 1,
            ["E"] = new JsonObject { ["N"] = Strings([head]) },
            ["S"] = new JsonObject { ["N.count"] = ids.Length, ["N.root"] = ids[0] },
            ["R"] = Strings(["N→Δ:refs"]),
            ["Δ"] = Strings(ids),
            ["μ"] = new JsonObject { ["scope"] = "venn-events", ["res"] = "external-ids", ["cert"] = null },
            ["ρ"] = new JsonObject { ["lineage_sha256"] = Digest(ids), ["ref_format"] = "sha256" },
        };
    }

    /// <summary>Resolve and verify a packet's complete branch against the canonical event store.</summary>
    public static IReadOnlyList<JsonObject> Resolve(JsonObject packet, EventHistory history)
    {
        ArgumentNullException.ThrowIfNull(packet);
        ArgumentNullException.ThrowIfNull(history);
        if (!IsInteger(packet["§"], 1) || packet["Δ"] is not JsonArray delta || delta.Count == 0 ||
            packet["E"] is not JsonObject events || events["N"] is not JsonArray heads || heads.Count != 1 ||
            packet["S"] is not JsonObject summary || !IsInteger(summary["N.count"], delta.Count) ||
            packet["R"] is not JsonArray rule || !JsonNode.DeepEquals(rule, Strings(["N→Δ:refs"])) ||
            packet["μ"] is not JsonObject metadata || !JsonNode.DeepEquals(metadata,
                new JsonObject { ["scope"] = "venn-events", ["res"] = "external-ids", ["cert"] = null }) ||
            packet["ρ"] is not JsonObject digestObject || String(digestObject["ref_format"]) != "sha256")
            throw new ArgumentException("History packet metadata or lineage fingerprint mismatch.", nameof(packet));

        string[] ids = new string[delta.Count];
        for (int i = 0; i < delta.Count; i++)
        {
            string? id = String(delta[i]);
            if (id is null || id.Length != 64) throw new ArgumentException("Malformed external-reference history packet.", nameof(packet));
            ids[i] = id;
        }
        string head = ids[^1];
        if (String(heads[0]) != head || String(summary["N.root"]) != ids[0] || String(digestObject["lineage_sha256"]) != Digest(ids))
            throw new ArgumentException("History packet metadata or lineage fingerprint mismatch.", nameof(packet));

        IReadOnlyList<JsonObject> lineage = history.Lineage(head);
        if (!lineage.Select(item => item["id"]!.GetValue<string>()).SequenceEqual(ids, StringComparer.Ordinal))
            throw new ArgumentException("External event lineage disagrees with packet.", nameof(packet));
        return lineage;
    }

    private static string Digest(string[] ids)
        => Convert.ToHexString(SHA256.HashData(EventHistory.CanonicalJson(Strings(ids)))).ToLowerInvariant();

    private static JsonArray Strings(IEnumerable<string> values) => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());

    private static string? String(JsonNode? value)
        => value is JsonValue json && json.TryGetValue<string>(out string? result) ? result : null;

    private static bool IsInteger(JsonNode? value, int expected)
        => value is JsonValue json && json.GetValueKind() == JsonValueKind.Number &&
           json.TryGetValue<int>(out int actual) && actual == expected;
}
