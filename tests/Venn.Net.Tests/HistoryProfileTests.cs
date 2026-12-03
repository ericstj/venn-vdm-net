using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class HistoryProfileTests
{
    [Fact]
    public void EventIdsMatchPythonCanonicalJsonAndBranchesStayIndependent()
    {
        EventHistory history = Sample(out string root, out string actual, out string hypothetical);
        Assert.Equal("ebc330cefc619894b7c4b819ac7794f7313233b73168053d3f62dfe0e51c61e6", root);
        Assert.Equal("efb0239919ccf7ee50d8c1b671e5abd390bf144cb39ff8ef98c9acb76ef3b214", actual);
        Assert.Equal("b02b99232322fbb3e58de9f306659072811593795990c5311c9d7129d72914ea", hypothetical);
        Assert.Equal(3, history.Count);
        Assert.Equal([root, actual], history.Lineage(actual).Select(item => item["id"]!.GetValue<string>()));
        Assert.Equal([root, hypothetical], history.Lineage(hypothetical).Select(item => item["id"]!.GetValue<string>()));
        Assert.True(history.Get(actual)["observed"]!.GetValue<bool>());
        Assert.False(history.Get(hypothetical)["observed"]!.GetValue<bool>());
    }

    [Fact]
    public void CanonicalHistoryDeduplicatesAndReturnsDetachedRecords()
    {
        var history = new EventHistory();
        JsonObject first = new() { ["a"] = 1, ["b"] = new JsonArray(1, 2) };
        JsonObject second = new() { ["b"] = new JsonArray(1, 2), ["a"] = 1 };
        string id = history.Append("main", "decision", first, Provenance(), true);
        Assert.Equal(id, history.Append("main", "decision", second, Provenance(), true));
        Assert.Single(history.Lineage(id));
        first["b"]!.AsArray().Add(999);
        JsonObject detached = history.Get(id);
        detached["payload"]!["b"]!.AsArray().Add(999);
        Assert.True(JsonNode.DeepEquals(new JsonArray(1, 2), history.Get(id)["payload"]!["b"]));
        Assert.Throws<ArgumentException>(() => history.Get(new string('0', 64)));
        Assert.Throws<ArgumentException>(() => history.Append("branch", "kind", null, Provenance(), false, "bad-parent"));
    }

    [Fact]
    public void HistoryRejectsNonfiniteValuesAndOversizedEvents()
    {
        var history = new EventHistory(maxEventBytes: 180);
        Assert.Throws<ArgumentException>(() => history.Append("main", "event", new JsonObject { ["number"] = double.NaN }, Provenance(), true));
        Assert.Throws<ArgumentException>(() => history.Append("main", "event", new JsonObject { ["text"] = new string('x', 500) }, Provenance(), true));
        Assert.Throws<ArgumentOutOfRangeException>(() => new EventHistory(0));
    }

    [Fact]
    public void TrasgoPacketProjectsOnlyReferencesAndResolvesExactLineage()
    {
        EventHistory history = Sample(out string root, out _, out string hypothetical);
        JsonObject packet = TrasgoHistory.Project(history, hypothetical);
        Assert.Equal(1, packet["§"]!.GetValue<int>());
        Assert.Equal("790c71ef01ff3f3b041ae478d616a4207e37cb3922a0a7803b254f28efb55fe4",
            packet["ρ"]!["lineage_sha256"]!.GetValue<string>());
        JsonObject importedPacket = JsonNode.Parse(packet.ToJsonString())!.AsObject();
        Assert.Equal([root, hypothetical], TrasgoHistory.Resolve(importedPacket, history).Select(item => item["id"]!.GetValue<string>()));
        Assert.DoesNotContain("reward", packet.ToJsonString());

        JsonObject tampered = (JsonObject)packet.DeepClone();
        tampered["μ"]!["cert"] = 1;
        Assert.Throws<ArgumentException>(() => TrasgoHistory.Resolve(tampered, history));
        Assert.Throws<ArgumentException>(() => TrasgoHistory.Resolve(packet, new EventHistory()));
        Assert.Throws<ArgumentException>(() => TrasgoHistory.Project(new EventHistory(), "missing"));
    }

    [Fact]
    public void PinnedProfilesAndVectorTagsRoundTripWithoutRelabeling()
    {
        EmbedderProfile profile = EmbedderProfile.Venn1;
        profile.Check("venn-1", VectorTag.Venn1Revision);
        Assert.Equal("google/embeddinggemma-2", profile.Reader);
        Assert.Equal(768, profile.Dimensions);
        Assert.Throws<ArgumentException>(() => profile.Check("venn-1-text", profile.Revision));

        var tag = new VectorTag("experimental:history-test", new string('a', 40), "image-70", 768, "image");
        VectorTag copy = VectorTag.Parse(JsonNode.Parse(tag.ToJsonObject().ToJsonString())!.AsObject());
        Assert.True(tag.Matches(copy));
        Assert.Equal("image", copy.Fields.Single());
        Assert.Throws<ArgumentException>(() => new VectorTag("venn-1", new string('a', 40), "other", 768));
        Assert.Throws<ArgumentException>(() => VectorTag.Parse(new JsonObject { ["profile"] = "venn-1" }));
    }

    private static EventHistory Sample(out string root, out string actual, out string hypothetical)
    {
        var history = new EventHistory();
        var payload = new JsonObject { ["option"] = "a", ["value"] = 1.0, ["text"] = "café" };
        root = history.Append("main", "decision", payload, Provenance(), true);
        actual = history.Append("actual", "reward", new JsonObject { ["reward"] = 3.0 }, Provenance(), true, root);
        hypothetical = history.Append("candidate", "reward", new JsonObject { ["reward"] = 5.0 }, Provenance(), false, root);
        return history;
    }

    private static JsonObject Provenance() => new() { ["source"] = "test", ["revision"] = "v1" };
}
