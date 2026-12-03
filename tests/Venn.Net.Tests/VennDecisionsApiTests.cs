using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class VennDecisionsApiTests
{
    [Fact]
    public async Task MapsChoiceScoreAndNoulRequestsToDecisionsResponses()
    {
        int embedCalls = 0;
        int embeddedTexts = 0;
        VennDecisionsApi api = CreateApi((texts, _) =>
        {
            embedCalls++;
            embeddedTexts = texts.Count;
            return Task.FromResult(texts.Select(VectorFor).ToArray());
        });
        var request = new JsonObject
        {
            ["model"] = "venn-latest",
            ["state"] = "A customer cannot sign in",
            ["questions"] = new JsonObject
            {
                ["route"] = new JsonObject
                {
                    ["type"] = "choice",
                    ["instructions"] = "Choose a route",
                    ["criteria"] = new JsonObject { ["account"] = "Account access", ["none"] = null },
                },
                ["severity"] = new JsonObject
                {
                    ["type"] = "score",
                    ["instructions"] = "Rate severity",
                    ["criteria"] = new JsonArray("low", "medium", "high"),
                },
                ["scope"] = new JsonObject { ["type"] = "noul", ["instructions"] = "Is this supportable?" },
            },
        };

        JsonObject response = await api.DecideAsync(request, returnVector: true);

        Assert.Equal(1, embedCalls);
        Assert.Equal(10, embeddedTexts);
        Assert.Equal("venn-1", response["model"]!.GetValue<string>());
        JsonObject answers = response["answers"]!.AsObject();
        JsonObject choice = answers["route"]!.AsObject();
        Assert.Equal("choice", choice["type"]!.GetValue<string>());
        Assert.Contains(choice["choice"]!.GetValue<string>(), new[] { "account", "none" });
        Assert.InRange(choice["probabilities"]!["account"]!.GetValue<double>() +
            choice["probabilities"]!["none"]!.GetValue<double>(), 0.999999, 1.000001);
        Assert.Equal("score", answers["severity"]!["type"]!.GetValue<string>());
        Assert.Equal(3, answers["severity"]!["legend"]!.AsObject().Count);
        Assert.InRange(answers["severity"]!["score"]!.GetValue<double>(), 0, 2);
        Assert.Equal("noul", answers["scope"]!["type"]!.GetValue<string>());
        Assert.InRange(answers["scope"]!["noul"]!.GetValue<double>(), 0, 1);
        Assert.Equal(VennModel.Dimensions, response["venn"]!["vector"]!.AsArray().Count);
    }

    [Fact]
    public async Task ReusesProvidedVectorsAndRejectsUnsupportedContracts()
    {
        int calls = 0;
        VennDecisionsApi api = CreateApi((texts, _) =>
        {
            calls++;
            return Task.FromResult(texts.Select(VectorFor).ToArray());
        });
        float[] stateVector = VectorFor("already embedded").Select(value => value * 2).ToArray();
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = new JsonObject
            {
                ["vector"] = new JsonArray(stateVector.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()),
            },
            ["questions"] = new JsonObject
            {
                ["q"] = new JsonObject
                {
                    ["type"] = "choice",
                    ["instructions"] = "Pick one",
                    ["criteria"] = new JsonObject { ["a"] = "first", ["b"] = "second" },
                },
            },
        };

        JsonObject response = await api.DecideAsync(request, returnVector: true);
        Assert.Single(response["answers"]!.AsObject());
        Assert.Equal(1, calls);
        double vectorNorm = Math.Sqrt(response["venn"]!["vector"]!.AsArray()
            .Sum(value => (double)value!.GetValue<float>() * value.GetValue<float>()));
        Assert.InRange(vectorNorm, 0.999999, 1.000001);
        var unsupported = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = "state",
            ["questions"] = new JsonObject { ["q"] = new JsonObject { ["type"] = "index_apply" } },
        };
        VennDecisionApiException error = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(unsupported));
        Assert.Equal("question_type", error.Code);
    }

    [Fact]
    public async Task RejectsMismatchedAndZeroVectorStates()
    {
        VennDecisionsApi api = CreateApi((texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        JsonArray vector = new(Enumerable.Range(0, VennModel.Dimensions).Select(_ => (JsonNode?)JsonValue.Create(0f)).ToArray());
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = new JsonObject { ["vector"] = vector, ["profile"] = "other" },
            ["questions"] = new JsonObject { ["q"] = new JsonObject { ["type"] = "choice" } },
        };

        VennDecisionApiException profileError = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("decision_profile", profileError.Code);
        request["state"] = new JsonObject { ["vector"] = vector.DeepClone() };
        VennDecisionApiException vectorError = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("decision_state", vectorError.Code);
    }

    private static VennDecisionsApi CreateApi(Func<IReadOnlyList<string>, CancellationToken, Task<float[][]>> embed)
        => new(VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1")), embed);

    private static float[] VectorFor(string text)
    {
        var vector = new float[VennModel.Dimensions];
        uint hash = 2166136261;
        foreach (char character in text) hash = (hash ^ character) * 16777619;
        vector[hash % VennModel.Dimensions] = 1;
        return vector;
    }
}
