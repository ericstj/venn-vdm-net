using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class VennOutcomeApiTests
{
    [Fact]
    public void RejectsMalformedTaggedRequests()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "test", 2);
        var api = new VennOutcomeApi();
        string handle = api.RegisterStore(new OutcomeStore(tag));
        JsonObject Valid() => new()
        {
            ["states"] = new JsonArray(new JsonObject { ["vector"] = new JsonArray(1, 0), ["tag"] = tag.ToJsonObject() }),
            ["questions"] = new JsonObject
            {
                ["q"] = new JsonObject { ["type"] = "nearest_outcome", ["store"] = handle, ["options"] = new JsonArray("a", "b") },
            },
        };
        Action<JsonObject>[] invalid =
        [
            request => request["states"] = new JsonArray(),
            request => request["states"]![0]!["tag"]!["fields"] = new JsonArray("wrong"),
            request => request["states"]![0]!["vector"] = new JsonArray(0, 0),
            request => request["states"]![0]!["vector"] = new JsonArray(double.NaN, 1),
            request => request["questions"]!["q"]!["store"] = "unknown",
            request => request["questions"]!["q"]!["options"] = new JsonArray("a", "a"),
            request => request["questions"]!["q"]!["filters"] = new JsonObject { ["x"] = new JsonArray(1) },
            request => request["questions"]!["q"]!["exact_match"] = 1,
            request => request["epsilon"] = new JsonArray(-0.1),
        ];
        foreach (Action<JsonObject> mutate in invalid)
        {
            JsonObject request = Valid();
            mutate(request);
            Assert.Equal("outcome_request", Assert.Throws<VennOutcomeApiException>(() => api.DecideBatch(request)).Code);
        }
        JsonObject wrongModel = Valid();
        wrongModel["model"] = "other";
        Assert.Equal("decision_model", Assert.Throws<VennOutcomeApiException>(() => api.DecideBatch(wrongModel)).Code);
    }
}
