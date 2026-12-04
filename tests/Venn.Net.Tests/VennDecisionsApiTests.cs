using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class VennDecisionsApiTests
{
    [Fact]
    public async Task AppliesQuestionsToTextRowsWithInlineLimits()
    {
        VennDecisionsApi api = CreateApi((texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = new JsonObject { ["texts"] = new JsonArray("first", "second") },
            ["questions"] = new JsonObject
            {
                ["apply"] = new JsonObject
                {
                    ["type"] = "index_apply",
                    ["instructions"] = "Select a route",
                    ["options"] = new JsonArray("first", "second"),
                    ["batch_size"] = 1,
                    ["threshold"] = 1,
                },
            },
        };
        JsonNode answer = (await api.DecideAsync(request))["answers"]!["apply"]!;
        Assert.Equal(2, answer["batches"]!.GetValue<int>());
        Assert.Equal(0, answer["rows"]![0]!["id"]!.GetValue<int>());
        Assert.Equal("none", answer["rows"]![0]!["answer"]!.GetValue<string>());
        request["questions"]!["apply"]!["row_cap"] = 0;
        answer = (await api.DecideAsync(request))["answers"]!["apply"]!;
        Assert.Empty(answer["rows"]!.AsArray());
        Assert.Equal(0, answer["batches"]!.GetValue<int>());
        request["questions"]!["apply"]!["row_cap"] = 513;
        VennDecisionApiException error = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("stream_required", error.Code);
        Assert.Equal(413, error.Status);
        request["state"] = "first";
        error = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("index_input", error.Code);
    }

    [Fact]
    public async Task EmbedsTextPopulationsInOneBatchForGeometricQuestions()
    {
        var batches = new List<string[]>();
        VennDecisionsApi api = CreateApi((texts, _) =>
        {
            batches.Add(texts.ToArray());
            return Task.FromResult(texts.Select(VectorFor).ToArray());
        });
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = new JsonObject { ["texts"] = new JsonArray("a", "a", "a", "a", "a", "a", "a", "b") },
            ["questions"] = new JsonObject
            {
                ["odd"] = new JsonObject { ["type"] = "set_membership", ["method"] = "knn5" },
                ["shift"] = new JsonObject
                {
                    ["type"] = "population_shift",
                    ["batch_b"] = new JsonObject { ["texts"] = new JsonArray("b", "b", "b", "b", "b", "b", "b", "b") },
                },
            },
        };
        JsonObject result = await api.DecideAsync(request, returnVector: true);
        Assert.Single(batches);
        Assert.Equal(16, batches[0].Length);
        Assert.Equal(7, result["answers"]!["odd"]!["answer"]!.GetValue<int>());
        Assert.True(result["answers"]!["shift"]!["shifted"]!.GetValue<bool>());
        Assert.Equal(8, result["venn"]!["vector"]!.AsArray().Count);

        request["state"] = "a";
        request["questions"] = new JsonObject
        {
            ["inside"] = new JsonObject
            {
                ["type"] = "set_membership",
                ["set"] = new JsonObject { ["texts"] = new JsonArray("a", "a", "a") },
            },
            ["choice"] = new JsonObject { ["type"] = "choice", ["instructions"] = "Pick", ["criteria"] = new JsonObject { ["a"] = "first", ["b"] = "second" } },
        };
        result = await api.DecideAsync(request);
        Assert.Equal(2, batches.Count);
        Assert.Equal(7, batches[1].Length);
        Assert.True(result["answers"]!["inside"]!["answer"]!.GetValue<bool>());
        Assert.Equal("choice", result["answers"]!["choice"]!["type"]!.GetValue<string>());

        request["state"] = new JsonObject { ["texts"] = new JsonArray("a"), ["text"] = "b" };
        VennDecisionApiException invalid = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("state_shape", invalid.Code);
        request["state"] = new JsonObject { ["texts"] = new JsonArray("a", "") };
        invalid = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("invalid_text", invalid.Code);
    }

    [Fact]
    public async Task AnswersVectorSetMembershipAndOddOneOutQuestions()
    {
        int calls = 0;
        VennDecisionsApi api = CreateApi((texts, _) =>
        {
            calls++;
            return Task.FromResult(texts.Select(VectorFor).ToArray());
        });
        float[] center = VectorFor("center");
        float[] other = VectorFor("other");
        float[][] population = Enumerable.Range(0, 7).Select(i =>
        {
            float[] vector = (float[])center.Clone();
            vector[i] += 0.001f * (i + 1);
            return vector;
        }).Append(other).ToArray();
        JsonArray Vector(float[] values) => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());
        JsonArray Matrix(IEnumerable<float[]> values) => new(values.Select(value => (JsonNode?)Vector(value)).ToArray());
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = new JsonObject { ["vectors"] = Matrix(population) },
            ["questions"] = new JsonObject
            {
                ["centroid"] = new JsonObject { ["type"] = "set_membership" },
                ["density"] = new JsonObject { ["type"] = "set_membership", ["method"] = "knn5", ["outliers"] = 2 },
            },
        };
        JsonObject response = await api.DecideAsync(request, returnVector: true);
        Assert.Equal(0, calls);
        Assert.Equal(8, response["venn"]!["vector"]!.AsArray().Count);
        Assert.Equal(7, response["answers"]!["centroid"]!["answer"]!.GetValue<int>());
        Assert.Equal(7, response["answers"]!["density"]!["answer"]![0]!.GetValue<int>());
        Assert.InRange(response["answers"]!["centroid"]!["confidence"]!.GetValue<double>(), 0.503303, 0.503324);
        Assert.InRange(response["answers"]!["density"]!["distances"]![7]!.GetValue<double>(), 2.00002, 2.00003);
        Assert.Null(response["answers"]!["density"]!["confidence"]);

        request["state"] = new JsonObject { ["vector"] = Vector(center) };
        request["questions"] = new JsonObject
        {
            ["inside"] = new JsonObject { ["type"] = "set_membership", ["set"] = Matrix(population[..7]) },
            ["choice"] = new JsonObject { ["type"] = "choice", ["instructions"] = "Pick", ["criteria"] = new JsonObject { ["a"] = "first", ["b"] = "second" } },
        };
        JsonObject mixed = await api.DecideAsync(request);
        Assert.True(mixed["answers"]!["inside"]!["answer"]!.GetValue<bool>());
        Assert.InRange(mixed["answers"]!["inside"]!["reference_cutoff"]!.GetValue<double>(), 0.00004, 0.000045);
        Assert.Equal("choice", mixed["answers"]!["choice"]!["type"]!.GetValue<string>());
        Assert.Equal(1, calls);
        request["questions"]!["inside"]!["threshold"] = 0.5;
        VennDecisionApiException threshold = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("threshold", threshold.Code);

        request["state"] = new JsonObject { ["vectors"] = Matrix(population) };
        request["questions"] = new JsonObject { ["q"] = new JsonObject { ["type"] = "set_membership", ["method"] = "knn5", ["outliers"] = true } };
        VennDecisionApiException invalid = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("set_input", invalid.Code);
    }

    [Fact]
    public async Task AnswersPopulationShiftUsingUpstreamPermutationProtocol()
    {
        VennDecisionsApi api = CreateApi((_, _) => throw new InvalidOperationException("Vector input must not embed."));
        float[][] Population(string label, float scale) => Enumerable.Range(0, 8).Select(i =>
        {
            float[] vector = VectorFor(label);
            vector[i] = scale * (i + 1);
            return vector;
        }).ToArray();
        JsonArray Matrix(IEnumerable<float[]> rows) => new(rows.Select(row =>
            (JsonNode?)new JsonArray(row.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray())).ToArray());
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["state"] = new JsonObject { ["vectors"] = Matrix(Population("center", 0.01f)) },
            ["questions"] = new JsonObject
            {
                ["shift"] = new JsonObject { ["type"] = "population_shift", ["batch_b"] = Matrix(Population("other", 0.015f)) },
            },
        };
        JsonNode answer = (await api.DecideAsync(request))["answers"]!["shift"]!;
        Assert.True(answer["answer"]!.GetValue<bool>());
        Assert.Equal(0.004975124378109453, answer["p_value"]!.GetValue<double>(), 12);
        Assert.Equal(1.1223641869992083, answer["effect_size"]!.GetValue<double>(), 6);
        Assert.False(answer["p_value_is_posterior"]!.GetValue<bool>());
        float[][] OverlappingPopulation(float offset) => Enumerable.Range(0, 8).Select(i =>
        {
            float[] vector = VectorFor("center");
            vector[0] = 0.1f * i + offset;
            return vector;
        }).ToArray();
        request["state"]!["vectors"] = Matrix(OverlappingPopulation(0));
        request["questions"]!["shift"]!["batch_b"] = Matrix(OverlappingPopulation(0.15f));
        answer = (await api.DecideAsync(request))["answers"]!["shift"]!;
        Assert.False(answer["shifted"]!.GetValue<bool>());
        Assert.Equal(0.23383084577114427, answer["p_value"]!.GetValue<double>(), 12);
        Assert.Equal(0.13856806795478913, answer["effect_size"]!.GetValue<double>(), 6);
        request["questions"]!["shift"]!["bandwidth"] = 0;
        VennDecisionApiException invalid = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("population_input", invalid.Code);
        request["questions"]!["shift"]!.AsObject().Remove("bandwidth");
        request["questions"]!["shift"]!["batch_b"] = Matrix(OverlappingPopulation(0).Take(1));
        invalid = await Assert.ThrowsAsync<VennDecisionApiException>(() => api.DecideAsync(request));
        Assert.Equal("population_input", invalid.Code);
    }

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
            ["questions"] = new JsonObject { ["q"] = new JsonObject { ["type"] = "unknown" } },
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
