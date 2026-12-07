using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class VennOutcomeApiTests
{
    [Fact]
    public void FamilyQuestionUsesRegisteredHeadAndReportsExploration()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "test", 2);
        var trainingStates = new List<float[]>();
        var actions = new List<int>();
        for (int label = 0; label < 2; label++)
        {
            for (int row = 0; row < 12; row++)
            {
                trainingStates.Add([label == 0 ? 1f : 0.02f, label == 1 ? 1f : 0.02f]);
                actions.Add(label);
            }
        }
        BilinearOutcomeHead head = BilinearOutcomeHead.Fit(trainingStates, actions, ["a", "b"], rank: 2,
            epochs: 16, batchSize: 8, learningRate: 0.03, weightDecay: 0.001, seed: 3);
        var family = new BilinearOutcomeFamily(head, tag, OutcomeTrainingObjective.BehaviorCloning);
        var api = new VennOutcomeApi();
        api.RegisterFamily("policy", family);
        var request = new JsonObject
        {
            ["states"] = new JsonArray(new JsonObject { ["vector"] = new JsonArray(1, 0), ["tag"] = tag.ToJsonObject() }),
            ["questions"] = new JsonObject { ["move"] = new JsonObject { ["type"] = "nearest_outcome", ["family"] = "policy" } },
        };

        JsonObject answer = (JsonObject)api.DecideBatch(request)["results"]![0]!["answers"]!["move"]!;
        Assert.Equal("a", answer["answer"]!.GetValue<string>());
        Assert.Equal("a", answer["action"]!.GetValue<string>());
        Assert.Equal("bc", answer["objective"]!.GetValue<string>());
        Assert.Equal("policy", answer["family"]!.GetValue<string>());
        Assert.Equal(1, answer["action_probability"]!.GetValue<double>());
        Assert.Null(answer["options"]);

        request["epsilon"] = new JsonArray(1d);
        answer = (JsonObject)api.DecideBatch(request)["results"]![0]!["answers"]!["move"]!;
        Assert.True(answer["exploratory"]!.GetValue<bool>());
        Assert.Equal(0.5, answer["action_probability"]!.GetValue<double>());
    }

    [Fact]
    public void FamilyQuestionRejectsUnknownFamilyAndMismatchedSettings()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "test", 2);
        var head = BilinearOutcomeHead.Fit([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1], ["a", "b"], rank: 2, epochs: 1);
        var api = new VennOutcomeApi();
        api.RegisterFamily("policy", new BilinearOutcomeFamily(head, tag, OutcomeTrainingObjective.BehaviorCloning));
        JsonObject Request(JsonObject question) => new()
        {
            ["states"] = new JsonArray(new JsonObject { ["vector"] = new JsonArray(1, 0), ["tag"] = tag.ToJsonObject() }),
            ["questions"] = new JsonObject { ["move"] = question },
        };

        Assert.Throws<VennOutcomeApiException>(() => api.DecideBatch(Request(new JsonObject
        {
            ["type"] = "nearest_outcome",
            ["family"] = "missing"
        })));
        Assert.Throws<VennOutcomeApiException>(() => api.DecideBatch(Request(new JsonObject
        {
            ["type"] = "nearest_outcome",
            ["family"] = "policy",
            ["options"] = new JsonArray("b", "a")
        })));
        Assert.Throws<VennOutcomeApiException>(() => api.DecideBatch(Request(new JsonObject
        {
            ["type"] = "nearest_outcome",
            ["family"] = "policy",
            ["goal"] = "minimize"
        })));
        JsonObject wrongTag = Request(new JsonObject { ["type"] = "nearest_outcome", ["family"] = "policy" });
        wrongTag["states"]![0]!["tag"]!["representation"] = "other";
        Assert.Throws<VennOutcomeApiException>(() => api.DecideBatch(wrongTag));
        Assert.True(api.DeleteFamily("policy"));
        Assert.False(api.DeleteFamily("policy"));
    }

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
            request => request["questions"]!["q"]!["family"] = "unknown",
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
