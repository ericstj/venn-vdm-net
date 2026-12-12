using System.Net;
using System.Net.Http.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using VennNet;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennServerTests
{
    [Fact]
    public async Task DeferredMissingReaderDoesNotBlockVectorRequests()
    {
        using var readers = new VennServerReaders(Path.Combine(Path.GetTempPath(), $"venn-missing-{Guid.NewGuid():N}"));
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model,
            (texts, token) => Task.FromResult(readers.EncodeText(texts, EmbeddingPrompt.Classification, token)));
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, null, null, () => readers.State);
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            JsonObject idle = (await http.GetFromJsonAsync<JsonObject>("/health"))!;
            Assert.Equal("idle", idle["reader"]!.GetValue<string>());
            using HttpResponseMessage vector = await http.PostAsJsonAsync("/indexes", new { vectors = new[] { VectorFor("first") }, ids = new[] { "first" } });
            vector.EnsureSuccessStatusCode();
            Assert.Equal("idle", readers.State);
            using HttpResponseMessage text = await http.PostAsJsonAsync("/questions/routing", new
            {
                type = "index_apply",
                instructions = "a text instruction",
                options = new[] { new { label = "first", vector = VectorFor("first") } },
            });
            Assert.Equal(HttpStatusCode.ServiceUnavailable, text.StatusCode);
            Assert.Contains("reader_missing", await text.Content.ReadAsStringAsync());
            JsonObject absent = (await http.GetFromJsonAsync<JsonObject>("/health"))!;
            Assert.Equal("absent", absent["reader"]!.GetValue<string>());
            Assert.False(absent["reader_loaded"]!.GetValue<bool>());
        }
        finally { await app.StopAsync(); }
    }

    [Fact]
    public async Task ServesBuiltGuideOnlyAtItsMountAndEnforcesHostChecks()
    {
        string directory = Path.Combine(Path.GetTempPath(), $"venn-guide-{Guid.NewGuid():N}");
        string page = Path.Combine(directory, "index.html");
        string asset = Path.Combine(directory, "style.css");
        Directory.CreateDirectory(directory);
        try
        {
            await File.WriteAllTextAsync(page, "<h1>Venn guide</h1>");
            await File.WriteAllTextAsync(asset, "h1 { color: green; }");
            VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
            var api = new VennDecisionsApi(model, (_, _) => throw new InvalidOperationException());
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient { BaseAddress = new Uri(address) };
                Assert.Contains("Venn guide", await http.GetStringAsync("/guide"));
                using HttpResponseMessage css = await http.GetAsync("/guide/style.css");
                css.EnsureSuccessStatusCode();
                Assert.Equal("text/css", css.Content.Headers.ContentType?.MediaType);
                using HttpResponseMessage outside = await http.GetAsync("/style.css");
                Assert.Equal(HttpStatusCode.NotFound, outside.StatusCode);
                using var request = new HttpRequestMessage(HttpMethod.Get, "/guide/");
                request.Headers.Host = "example.com";
                using HttpResponseMessage rejected = await http.SendAsync(request);
                Assert.Equal(HttpStatusCode.BadRequest, rejected.StatusCode);
            }
            finally { await app.StopAsync(); }
        }
        finally
        {
            File.Delete(page);
            File.Delete(asset);
            Directory.Delete(directory);
        }
    }

    [Fact]
    public async Task ServesTheBundledPlaygroundFromTheLoopbackHost()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (_, _) => throw new InvalidOperationException());
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            using HttpResponseMessage response = await http.GetAsync("/playground");
            response.EnsureSuccessStatusCode();
            Assert.Equal("text/html", response.Content.Headers.ContentType?.MediaType);
            Assert.Equal("no-referrer", response.Headers.GetValues("Referrer-Policy").Single());
            string page = await response.Content.ReadAsStringAsync();
            Assert.Contains("/api/alpha/decisions", page);
            Assert.Contains("/index-apply/", page);
        }
        finally { await app.StopAsync(); }
    }

    [Fact]
    public async Task RegistersLinearChoiceFamilyAndRebindsPrewarmedQuestion()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (values, _) => Task.FromResult(values.Select(VectorFor).ToArray()));
        try
        {
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient { BaseAddress = new Uri(address) };
                string[] labels = ["a", "b"];
                var options = labels.Select(label => new { label, vector = "option " + label }).ToArray();
                var examples = Enumerable.Range(0, 16).Select(i => new { state = "sample " + i, label = labels[i % 2] }).ToArray();
                using HttpResponseMessage prewarm = await http.PostAsJsonAsync("/questions/routing", new
                {
                    type = "index_apply",
                    family = "routing",
                    instructions = "question",
                    options = labels.Select(label => new { label, vector = VectorFor("option " + label) }),
                });
                Assert.Equal(HttpStatusCode.OK, prewarm.StatusCode);
                string reference = (await prewarm.Content.ReadFromJsonAsync<JsonObject>())!["question_ref"]!.GetValue<string>();
                using HttpResponseMessage registration = await http.PutAsJsonAsync("/families/routing", new
                {
                    form = "linear",
                    examples,
                    options,
                    instructions_vec = "question",
                    cv = new { folds = 2 },
                    split = new { train = Enumerable.Range(0, 8), selection = Enumerable.Range(8, 4), report = Enumerable.Range(12, 4) },
                    class_weight = new { a = 2.0 },
                });
                Assert.Equal(HttpStatusCode.OK, registration.StatusCode);
                JsonObject report = (await registration.Content.ReadFromJsonAsync<JsonObject>())!;
                Assert.Equal("selection slice", report["temperature_source"]!.GetValue<string>());
                LinearChoiceFamily family = LinearChoiceFamily.Load(Directory.GetFiles(directory, "*.json").Single());
                using HttpResponseMessage index = await http.PostAsJsonAsync("/indexes", new { vectors = new[] { VectorFor("sample 12") }, ids = new[] { "id" } });
                string handle = (await index.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
                using HttpResponseMessage stream = await http.PostAsJsonAsync($"/index-apply/{handle}", new { question_ref = reference });
                Assert.Equal(HttpStatusCode.OK, stream.StatusCode);
                JsonNode streamed = JsonNode.Parse((await stream.Content.ReadAsStringAsync()).Trim())!;
                Assert.Equal(family.Decide(VectorFor("sample 12")).Probabilities["a"],
                    streamed["rows"]![0]!["probabilities"]!["a"]!.GetValue<double>(), 8);
                var invalid = examples.Select(row => new { state = new { texts = new[] { row.state } }, row.label });
                using HttpResponseMessage rejected = await http.PutAsJsonAsync("/families/routing", new
                {
                    form = "linear",
                    examples = invalid,
                    options,
                    instructions_vec = "question",
                    cv = new { folds = 2 },
                });
                Assert.Equal(HttpStatusCode.UnprocessableEntity, rejected.StatusCode);
                Assert.Contains("single-vector", await rejected.Content.ReadAsStringAsync());
            }
            finally { await app.StopAsync(); }
        }
        finally { if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RegistersResidualChoiceFamilies(bool fields)
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        string[] labels = ["a", "b", "c"];
        string[] texts = Enumerable.Range(0, 18).Select(i => "sample " + i).ToArray();
        var api = new VennDecisionsApi(model, (values, _) => Task.FromResult(values.Select(VectorFor).ToArray()));
        try
        {
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient { BaseAddress = new Uri(address) };
                var options = labels.Select(label => new { label, vector = "option " + label }).ToArray();
                var examples = texts.Select((text, i) => new
                {
                    state = fields ? i % 2 == 0 ? (object)new { texts = new[] { text, text + " second" } } :
                        new { vectors = new[] { VectorFor(text), VectorFor(text + " second") } } : text,
                    label = labels[i % labels.Length],
                }).ToArray();
                if (fields)
                {
                    var invalid = examples.Select((row, i) => new
                    {
                        state = i == 0 ? (object)new { texts = new[] { "text" }, vectors = new[] { VectorFor("text") } } : row.state,
                        row.label,
                    });
                    using HttpResponseMessage mixed = await http.PutAsJsonAsync("/families/routing", new
                    {
                        examples = invalid,
                        options,
                        instructions_vec = "question",
                    });
                    Assert.Equal(HttpStatusCode.UnprocessableEntity, mixed.StatusCode);
                    Assert.Contains("state_shape", await mixed.Content.ReadAsStringAsync());
                    using HttpResponseMessage revision = await http.PutAsJsonAsync("/families/routing", new
                    {
                        examples,
                        options,
                        instructions_vec = new { text = "question", revision = "other" },
                    });
                    Assert.Equal(HttpStatusCode.UnprocessableEntity, revision.StatusCode);
                    Assert.Contains("embedder_revision", await revision.Content.ReadAsStringAsync());
                }
                using HttpResponseMessage prewarm = await http.PostAsJsonAsync("/questions/routing", new
                {
                    type = "index_apply",
                    family = "routing",
                    instructions = "question",
                    options = labels.Select(label => new { label, vector = VectorFor("option " + label) }),
                });
                Assert.Equal(HttpStatusCode.OK, prewarm.StatusCode);
                string reference = (await prewarm.Content.ReadFromJsonAsync<JsonObject>())!["question_ref"]!.GetValue<string>();
                using HttpResponseMessage registration = await http.PutAsJsonAsync("/families/routing", new
                {
                    examples,
                    options,
                    instructions_vec = "question",
                    cv = new { folds = 2, max_epochs = 1 },
                    class_weight = "balanced",
                });
                Assert.Equal(HttpStatusCode.OK, registration.StatusCode);
                JsonObject report = (await registration.Content.ReadFromJsonAsync<JsonObject>())!;
                Assert.Equal(18, report["examples"]!.GetValue<int>());
                Assert.Equal("balanced", report["class_weight"]!.GetValue<string>());
                ResidualChoiceFamily family = ResidualChoiceFamily.Load(Directory.GetFiles(directory, "*.json").Single(), model);
                Assert.Equal(fields, family.Fields);
                string[] desired = labels.Reverse().ToArray();
                var criteria = new JsonObject();
                foreach (string label in desired) criteria[label] = "option " + label;
                JsonObject questions = new()
                {
                    ["choice"] = new JsonObject { ["type"] = "choice", ["family"] = "routing", ["instructions"] = "question", ["criteria"] = criteria },
                };
                var client = new VennClient(http, address);
                JsonNode state = fields ? new JsonObject { ["texts"] = new JsonArray(texts[0], texts[0] + " second") } : JsonValue.Create(texts[0])!;
                JsonObject result = await client.DecideAsync(state, questions);
                DecisionResult expected = fields ? family.DecideFields([VectorFor(texts[0]), VectorFor(texts[0] + " second")], desired) :
                    family.Decide(VectorFor(texts[0]), desired);
                Assert.Equal(expected.Probabilities[desired[0]] / (1 - expected.Probabilities["none"]),
                    result["answers"]!["choice"]!["probabilities"]![desired[0]]!.GetValue<double>(), 8);
                if (!fields)
                {
                    using HttpResponseMessage index = await http.PostAsJsonAsync("/indexes", new
                    {
                        vectors = new[] { VectorFor(texts[0]) },
                        ids = new[] { "id" },
                    });
                    string handle = (await index.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
                    using HttpResponseMessage stream = await http.PostAsJsonAsync($"/index-apply/{handle}", new { question_ref = reference });
                    JsonNode streamed = JsonNode.Parse((await stream.Content.ReadAsStringAsync()).Trim())!;
                    Assert.Equal(family.Decide(VectorFor(texts[0])).Probabilities["a"],
                        streamed["rows"]![0]!["probabilities"]!["a"]!.GetValue<double>(), 8);
                    var changed = options.Select((option, i) => new { option.label, vector = i == 0 ? "changed" : option.vector }).ToArray();
                    using HttpResponseMessage rejected = await http.PutAsJsonAsync("/families/routing", new
                    {
                        examples,
                        options = changed,
                        instructions_vec = "question",
                        cv = new { folds = 2, max_epochs = 1 },
                    });
                    Assert.Equal(HttpStatusCode.UnprocessableEntity, rejected.StatusCode);
                    Assert.Contains("family_options", await rejected.Content.ReadAsStringAsync());
                    JsonObject unchanged = await client.DecideAsync(state, questions);
                    Assert.Equal(result["answers"]!["choice"]!["probabilities"]![desired[0]]!.GetValue<double>(),
                        unchanged["answers"]!["choice"]!["probabilities"]![desired[0]]!.GetValue<double>());
                }
            }
            finally { await app.StopAsync(); }
        }
        finally { if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public async Task AnswersScoreAndNoulWithChoiceFamilies()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        VennOption[] scoreOptions = Enumerable.Range(0, 3).Select(i => new VennOption(i.ToString(), VectorFor("score " + i))).ToArray();
        VennOption[] noulOptions = [new("false", VectorFor("no")), new("true", VectorFor("yes"))];
        static LinearChoiceFamily Train(string name, VennOption[] options)
        {
            float[][] states = Enumerable.Range(0, 12).Select(i => VectorFor("training " + i)).ToArray();
            int[] targets = Enumerable.Range(0, states.Length).Select(i => i % options.Length).ToArray();
            return new LinearChoiceFamily(name, LinearChoiceHead.Fit(states, targets, options), VectorFor("question"));
        }
        LinearChoiceFamily scoreFamily = Train("levels", scoreOptions);
        LinearChoiceFamily noulFamily = Train("boolean", noulOptions);
        scoreFamily.Save(directory);
        noulFamily.Save(directory);
        try
        {
            var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient();
                var client = new VennClient(http, address);
                JsonObject questions = new()
                {
                    ["score"] = new JsonObject
                    {
                        ["type"] = "score",
                        ["family"] = "levels",
                        ["instructions"] = "question",
                        ["criteria"] = new JsonArray("score 0", "score 1", "score 2"),
                    },
                    ["noul"] = new JsonObject
                    {
                        ["type"] = "noul",
                        ["family"] = "boolean",
                        ["instructions"] = "question",
                        ["criteria"] = new JsonObject { ["false"] = "no", ["true"] = "yes" },
                    },
                };
                JsonObject result = await client.DecideAsync("test", questions);
                DecisionResult score = scoreFamily.Decide(VectorFor("test"));
                double expected = score.Probabilities["1"] + 2 * score.Probabilities["2"];
                Assert.Equal(expected, result["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
                Assert.False(result["answers"]!["score"]!["venn"]!["experimental"]!.GetValue<bool>());
                DecisionResult noul = noulFamily.Decide(VectorFor("test"));
                Assert.Equal(noul.Probabilities["true"], result["answers"]!["noul"]!["noul"]!.GetValue<double>(), 10);
                questions["score"]!["criteria"]![0] = "different";
                HttpRequestException mismatch = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync("test", questions));
                Assert.Contains("family_options", mismatch.Message);
            }
            finally { await app.StopAsync(); }
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("lowrank")]
    [InlineData("mlp")]
    [InlineData("fields")]
    public async Task AppliesPersistedChoiceFamiliesToIndexes(string form)
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
            LinearChoiceFamily? linear = null;
            ResidualChoiceFamily? residual = null;
            IReadOnlyList<VennOption> options;
            string name;
            if (form == "linear")
            {
                linear = LinearChoiceFamily.Load(Path.Combine(AppContext.BaseDirectory, "linear_family_upstream.json"));
                linear.Save(directory);
                name = linear.Name;
                options = linear.Head.Options;
            }
            else
            {
                string fixture = Path.Combine(directory, "fixture");
                Directory.CreateDirectory(fixture);
                string stem = "residual_family_" + form;
                File.Copy(Path.Combine(AppContext.BaseDirectory, stem + ".json"), Path.Combine(fixture, "family.json"));
                File.Copy(Path.Combine(AppContext.BaseDirectory, stem + ".pt"), Path.Combine(fixture, stem + ".pt"));
                using (var stream = File.Create(Path.Combine(fixture, stem + ".universal.pt")))
                    TorchArchive.Save(stream, model.Universal.StateDictionary());
                residual = ResidualChoiceFamily.Load(Path.Combine(fixture, "family.json"), model);
                residual.Save(directory);
                name = residual.Name;
                options = residual.Options;
            }
            var optionVectors = options.ToDictionary(option => "criterion:" + option.Label, option => option.Vector, StringComparer.Ordinal);
            var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(text =>
                optionVectors.TryGetValue(text, out float[]? vector) ? vector : VectorFor(text)).ToArray()));
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient { BaseAddress = new Uri(address) };
                float[][] states = [VectorFor("first"), VectorFor("second")];
                using HttpResponseMessage registration = await http.PostAsJsonAsync("/indexes", new { vectors = states, ids = new[] { "a", "b" } });
                string index = (await registration.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
                float[] instructions = VectorFor("new instructions");
                string[] labels = options.Select(option => option.Label).Reverse().ToArray();
                var selected = options.Reverse().Select(option => new { label = option.Label, vector = option.Vector }).ToArray();
                var criteria = new JsonObject();
                foreach (string label in labels) criteria[label] = "criterion:" + label;
                var client = new VennClient(http, address);
                var choiceQuestion = new JsonObject
                {
                    ["type"] = "choice",
                    ["family"] = name,
                    ["instructions"] = "new instructions",
                    ["criteria"] = criteria,
                };
                using HttpResponseMessage prewarm = await http.PostAsJsonAsync("/questions/family", new
                {
                    type = "index_apply",
                    family = name,
                    instructions_vec = instructions,
                    options = selected,
                });
                Assert.Equal(HttpStatusCode.OK, prewarm.StatusCode);
                string reference = (await prewarm.Content.ReadFromJsonAsync<JsonObject>())!["question_ref"]!.GetValue<string>();
                using HttpResponseMessage streamed = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference, batch_size = 1 });
                if (form == "fields")
                {
                    Assert.Equal(HttpStatusCode.UnprocessableEntity, streamed.StatusCode);
                    Assert.Contains("family_state", await streamed.Content.ReadAsStringAsync());
                    using HttpResponseMessage fieldsFallback = await http.PostAsJsonAsync($"/index-apply/{index}", new
                    {
                        type = "index_apply",
                        family = name,
                        instructions_vec = instructions,
                        options = selected[..2],
                    });
                    Assert.Equal(HttpStatusCode.OK, fieldsFallback.StatusCode);
                    JsonNode fallbackRow = JsonNode.Parse((await fieldsFallback.Content.ReadAsStringAsync()).Trim())!["rows"]![0]!;
                    DecisionResult fallbackExpected = model.Prepare(instructions, options.Reverse().Take(2).ToArray()).Choice(states[0]);
                    Assert.Equal(fallbackExpected.Probabilities[labels[0]], fallbackRow["probabilities"]![labels[0]]!.GetValue<double>(), 8);
                    using HttpResponseMessage fieldsInline = await http.PostAsJsonAsync("/api/alpha/decisions", new
                    {
                        model = "venn-1",
                        state = new { index_ref = index },
                        questions = new { apply = new { type = "index_apply", family = name, instructions_vec = instructions, options = selected[..2] } },
                    });
                    Assert.Equal(HttpStatusCode.UnprocessableEntity, fieldsInline.StatusCode);
                    HttpRequestException invalidFields = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync("first",
                        new JsonObject { ["choice"] = choiceQuestion.DeepClone() }));
                    Assert.Contains("family_state", invalidFields.Message);
                    float[][] fields = [states[0].Select(value => value * 2).ToArray(), states[1]];
                    JsonObject fieldState = new()
                    {
                        ["vectors"] = new JsonArray(fields.Select(field => (JsonNode?)new JsonArray(field.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray())).ToArray()),
                    };
                    JsonObject fieldAnswer = await client.DecideAsync(fieldState, new JsonObject { ["choice"] = choiceQuestion.DeepClone() });
                    DecisionResult fieldExpected = residual!.WithInstructions(instructions).DecideFields(fields, labels);
                    Assert.Equal(fieldExpected.Probabilities[labels[0]] / (1 - fieldExpected.Probabilities["none"]),
                        fieldAnswer["answers"]!["choice"]!["probabilities"]![labels[0]]!.GetValue<double>(), 8);
                    var twoCriteria = new JsonObject { [labels[0]] = "criterion:" + labels[0], [labels[1]] = "criterion:" + labels[1] };
                    choiceQuestion["criteria"] = twoCriteria;
                    fieldAnswer = await client.DecideAsync(fieldState, new JsonObject { ["choice"] = choiceQuestion.DeepClone() });
                    float[] mean = fields[0].Zip(fields[1], (a, b) => (a + b) / 2).ToArray();
                    DecisionResult fieldFallback = model.Prepare(instructions, options.Reverse().Take(2).ToArray()).Choice(mean);
                    Assert.Equal(fieldFallback.Probabilities[labels[0]] / (1 - fieldFallback.Probabilities["none"]),
                        fieldAnswer["answers"]!["choice"]!["probabilities"]![labels[0]]!.GetValue<double>(), 8);
                    return;
                }
                Assert.Equal(HttpStatusCode.OK, streamed.StatusCode);
                JsonNode first = JsonNode.Parse((await streamed.Content.ReadAsStringAsync()).Split('\n', StringSplitOptions.RemoveEmptyEntries)[0])!;
                DecisionResult expected = linear is not null ? linear.Decide(states[0], labels) : residual!.WithInstructions(instructions).Decide(states[0], labels);
                Assert.Equal(expected.Answer, first["rows"]![0]!["answer"]!.GetValue<string>());
                foreach ((string label, double probability) in expected.Probabilities)
                    Assert.Equal(probability, first["rows"]![0]!["probabilities"]![label]!.GetValue<double>(), 8);
                JsonObject choice = await client.DecideAsync("first", new JsonObject { ["choice"] = choiceQuestion.DeepClone() });
                double mass = 1 - expected.Probabilities["none"];
                foreach (string label in labels)
                    Assert.Equal(expected.Probabilities[label] / mass, choice["answers"]!["choice"]!["probabilities"]![label]!.GetValue<double>(), 8);
                Assert.Equal(expected.Probabilities["none"], choice["answers"]!["choice"]!["venn"]!["none_probability"]!.GetValue<double>(), 8);
                choiceQuestion["criteria"]!["decline"] = null;
                choice = await client.DecideAsync("first", new JsonObject { ["choice"] = choiceQuestion.DeepClone() });
                Assert.Equal(expected.Probabilities["none"], choice["answers"]!["choice"]!["probabilities"]!["decline"]!.GetValue<double>(), 8);
                using HttpResponseMessage inline = await http.PostAsJsonAsync("/api/alpha/decisions", new
                {
                    model = "venn-1",
                    state = new { index_ref = index },
                    questions = new { apply = new { type = "index_apply", question_ref = reference } },
                });
                Assert.Equal(HttpStatusCode.OK, inline.StatusCode);
                JsonNode row = (await inline.Content.ReadFromJsonAsync<JsonObject>())!["answers"]!["apply"]!["rows"]![0]!;
                Assert.Equal(expected.Answer, row["answer"]!.GetValue<string>());
                if (residual?.K2Fallback == true)
                {
                    using HttpResponseMessage fallback = await http.PostAsJsonAsync($"/index-apply/{index}", new
                    {
                        type = "index_apply",
                        family = name,
                        instructions_vec = instructions,
                        options = selected[..2],
                    });
                    Assert.Equal(HttpStatusCode.OK, fallback.StatusCode);
                    JsonNode fallbackRow = JsonNode.Parse((await fallback.Content.ReadAsStringAsync()).Trim())!["rows"]![0]!;
                    DecisionResult fallbackExpected = model.Prepare(instructions, options.Reverse().Take(2).ToArray()).Choice(states[0]);
                    Assert.Equal(fallbackExpected.Probabilities[labels[0]], fallbackRow["probabilities"]![labels[0]]!.GetValue<double>(), 8);
                }
                using HttpResponseMessage mismatch = await http.PostAsJsonAsync("/questions/invalid", new
                {
                    type = "index_apply",
                    family = name,
                    instructions_vec = instructions,
                    options = new[] { new { label = labels[0], vector = VectorFor("wrong") } },
                });
                Assert.Equal(HttpStatusCode.UnprocessableEntity, mismatch.StatusCode);
                Assert.Contains("family_options", await mismatch.Content.ReadAsStringAsync());
                using HttpResponseMessage deletion = await http.DeleteAsync($"/families/{name}");
                Assert.Equal(HttpStatusCode.OK, deletion.StatusCode);
                using HttpResponseMessage afterDelete = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference });
                Assert.Equal(HttpStatusCode.OK, afterDelete.StatusCode);
                JsonNode genericRow = JsonNode.Parse((await afterDelete.Content.ReadAsStringAsync()).Split('\n', StringSplitOptions.RemoveEmptyEntries)[0])!["rows"]![0]!;
                DecisionResult generic = model.Prepare(instructions, options.Reverse().ToArray()).Choice(states[0]);
                Assert.Equal(generic.Probabilities[labels[0]], genericRow["probabilities"]![labels[0]]!.GetValue<double>(), 8);
            }
            finally { await app.StopAsync(); }
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public async Task RegistersReplacesAndDeletesRegressionFamilies()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        string[] texts = Enumerable.Range(0, 20).Select(i => "example " + i).ToArray();
        float[][] vectors = texts.Select(VectorFor).ToArray();
        double[] targets = Enumerable.Range(0, texts.Length).Select(i => (double)i).ToArray();
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (values, _) => Task.FromResult(values.Select(VectorFor).ToArray()));
        try
        {
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient { BaseAddress = new Uri(address) };
                var client = new VennClient(http, address);
                var examples = texts.Select((text, i) => new { state = text, amount = targets[i] }).ToArray();
                using HttpResponseMessage registration = await http.PutAsJsonAsync("/families/numbers", new
                {
                    objective = "regress",
                    target = "amount",
                    examples,
                    cv = new { folds = 2, repeats = 1 },
                    alphas = new[] { 1.0 },
                });
                Assert.Equal(HttpStatusCode.OK, registration.StatusCode);
                JsonObject report = (await registration.Content.ReadFromJsonAsync<JsonObject>())!;
                Assert.Equal("examples", report["source"]!["kind"]!.GetValue<string>());
                RegressionFamily expected = RegressionFamily.Fit("numbers", vectors, targets,
                    new RegressionFamilyOptions { Target = "amount", Folds = 2, Repeats = 1, Alphas = [1] });
                JsonObject question = new() { ["score"] = new JsonObject { ["type"] = "score", ["family"] = "numbers" } };
                JsonObject answer = await client.DecideAsync(texts[0], question);
                Assert.Equal(expected.Predict(vectors[0]).Score, answer["answers"]!["score"]!["score"]!.GetValue<double>(), 10);

                using HttpResponseMessage indexResponse = await http.PostAsJsonAsync("/indexes", new
                {
                    vectors,
                    ids = Enumerable.Range(0, texts.Length).ToArray(),
                    outcomes = targets.Select(value => value * 2).ToArray(),
                });
                string index = (await indexResponse.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
                using HttpResponseMessage replacement = await http.PutAsJsonAsync("/families/numbers", new
                {
                    objective = "regress",
                    from_store = index,
                    cv = new { folds = 2, repeats = 1 },
                    alphas = new[] { 1.0 },
                });
                Assert.Equal(HttpStatusCode.OK, replacement.StatusCode);
                report = (await replacement.Content.ReadFromJsonAsync<JsonObject>())!;
                Assert.Equal("index", report["source"]!["kind"]!.GetValue<string>());
                Assert.Equal(index, report["source"]!["handle"]!.GetValue<string>());
                RegressionFamily replacementFamily = RegressionFamily.Load(Directory.GetFiles(directory, "*.json").Single());
                Assert.Equal(replacementFamily.Predict(vectors[0]).Score,
                    new VennFamilyService(directory).GetRegression("numbers")!.Predict(vectors[0]).Score, 10);
                answer = await client.DecideAsync(texts[0], question);
                Assert.Equal(replacementFamily.Predict(vectors[0]).Score, answer["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
                Assert.NotEqual(expected.Predict(vectors[0]).Score, replacementFamily.Predict(vectors[0]).Score);

                using HttpResponseMessage deleted = await http.DeleteAsync("/families/numbers");
                Assert.Equal(HttpStatusCode.OK, deleted.StatusCode);
                Assert.Empty(Directory.GetFiles(directory));
                using HttpResponseMessage missing = await http.DeleteAsync("/families/numbers");
                Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
                using HttpResponseMessage invalid = await http.PutAsJsonAsync("/families/bad", new
                {
                    objective = "regress",
                    target = "amount",
                    examples = examples[..9],
                });
                Assert.Equal(HttpStatusCode.UnprocessableEntity, invalid.StatusCode);
                using HttpResponseMessage textRegistration = await http.PutAsJsonAsync("/families/textual", new
                {
                    objective = "regress",
                    target = "amount",
                    examples,
                    inputs = new[] { "log_chars" },
                    cv = new { folds = 2, repeats = 1 },
                    alphas = new[] { 1.0 },
                });
                Assert.Equal(HttpStatusCode.OK, textRegistration.StatusCode);
                RegressionFamily textual = RegressionFamily.Load(Directory.GetFiles(directory, "*.json").Single());
                answer = await client.DecideAsync(texts[0], new JsonObject
                {
                    ["score"] = new JsonObject { ["type"] = "score", ["family"] = "textual" },
                });
                Assert.Equal(textual.Predict(vectors[0], texts[0]).Score, answer["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
                using HttpResponseMessage prewarm = await http.PostAsJsonAsync("/questions/reserved", new
                {
                    type = "index_apply",
                    family = "reserved",
                    instructions = "question",
                    options = new[] { "yes", "no" },
                });
                Assert.Equal(HttpStatusCode.OK, prewarm.StatusCode);
                using HttpResponseMessage conflict = await http.PutAsJsonAsync("/families/reserved", new
                {
                    objective = "regress",
                    target = "amount",
                    examples,
                    cv = new { folds = 2, repeats = 1 },
                    alphas = new[] { 1.0 },
                });
                Assert.Equal(HttpStatusCode.UnprocessableEntity, conflict.StatusCode);
                Assert.Contains("family_questions", await conflict.Content.ReadAsStringAsync());
                using HttpResponseMessage invalidPrompt = await http.PutAsJsonAsync("/families/bad", new
                {
                    objective = "regress",
                    target = "amount",
                    examples,
                    prompt = "1",
                });
                Assert.Contains("embed_prompt", await invalidPrompt.Content.ReadAsStringAsync());
            }
            finally { await app.StopAsync(); }
        }
        finally { if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true); }
    }

    [SkippableFact]
    public async Task UsesConfiguredReaderForRegressionFamilyPrompt()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path), "Set VENN_READER_MODEL_DIR to the ONNX model directory to run the reader test.");
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        RegressionFamily family = RegressionFamily.Load(Path.Combine(AppContext.BaseDirectory, "regression_family_inputs.json"));
        family.Save(directory);
        try
        {
            VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
            using var reader = EmbeddingGemmaReader.Load(path!);
            var api = new VennDecisionsApi(new VennTextService(model, reader));
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient();
                var client = new VennClient(http, address);
                const string text = "A sentence for similarity";
                RegressionAnswer expected = family.Predict(reader.EncodeBatch([text], EmbeddingPrompt.SentenceSimilarity)[0], text);
                JsonObject result = await client.DecideAsync(text,
                    new JsonObject { ["score"] = new JsonObject { ["type"] = "score", ["family"] = family.Name } });
                Assert.Equal(expected.Score, result["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
            }
            finally { await app.StopAsync(); }
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public async Task UsesEachRegressionFamilyPromptForTextStates()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        RegressionFamily family = RegressionFamily.Load(Path.Combine(AppContext.BaseDirectory, "regression_family_inputs.json"));
        family.Save(directory);
        try
        {
            VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
            int promptCalls = 0;
            var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()),
                (texts, prompt, _) =>
                {
                    Assert.Equal(EmbeddingPrompt.SentenceSimilarity, prompt);
                    promptCalls++;
                    return Task.FromResult(texts.Select(text => VectorFor("similarity: " + text)).ToArray());
                }, null);
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient();
                var client = new VennClient(http, address);
                JsonObject questions = new()
                {
                    ["score"] = new JsonObject { ["type"] = "score", ["family"] = family.Name },
                    ["apply"] = new JsonObject { ["type"] = "index_apply", ["family"] = family.Name },
                };
                JsonObject result = await client.DecideAsync(new JsonObject { ["texts"] = new JsonArray("first", "second") }, questions);
                RegressionAnswer expected = family.Predict(VectorFor("similarity: first"), "first");
                Assert.Equal(expected.Score, result["answers"]!["score"]!["rows"]![0]!["score"]!.GetValue<double>(), 10);
                Assert.Equal(expected.Score, result["answers"]!["apply"]!["rows"]![0]!["score"]!.GetValue<double>(), 10);
                Assert.Equal(1, promptCalls);
                JsonObject single = await client.DecideAsync("first", questions);
                Assert.Equal(expected.Score, single["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
                HttpRequestException vector = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync(
                    new JsonObject { ["vector"] = new JsonArray(VectorFor("first").Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()) }, questions));
                Assert.Contains("family_state", vector.Message);
                string[] examples = Enumerable.Range(0, 20).Select(i => "sample " + i).ToArray();
                using HttpResponseMessage registration = await http.PutAsJsonAsync(new Uri(new Uri(address), "/families/similarity"), new
                {
                    objective = "regress",
                    target = "value",
                    prompt = "SentenceSimilarity",
                    examples = examples.Select((text, i) => new { state = text, value = i }).ToArray(),
                    cv = new { folds = 2, repeats = 1 },
                    alphas = new[] { 1.0 },
                });
                Assert.Equal(HttpStatusCode.OK, registration.StatusCode);
                JsonObject trained = await client.DecideAsync(examples[0], new JsonObject
                {
                    ["score"] = new JsonObject { ["type"] = "score", ["family"] = "similarity" },
                });
                RegressionFamily expectedFamily = RegressionFamily.Fit("similarity", examples.Select(text => VectorFor("similarity: " + text)).ToArray(),
                    Enumerable.Range(0, examples.Length).Select(i => (double)i).ToArray(),
                    new RegressionFamilyOptions { Target = "value", Prompt = "SentenceSimilarity", Folds = 2, Repeats = 1, Alphas = [1] });
                Assert.Equal(expectedFamily.Predict(VectorFor("similarity: " + examples[0])).Score,
                    trained["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
            }
            finally { await app.StopAsync(); }
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public async Task AnswersWithPersistedRegressionFamilies()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        RegressionFamily family = RegressionFamily.Load(Path.Combine(AppContext.BaseDirectory, "regression_family_ridge.json"));
        family.Save(directory);
        RegressionFamily textOnly = RegressionFamily.Load(Path.Combine(AppContext.BaseDirectory, "regression_family_inputs.json"));
        textOnly.Save(directory);
        string[] trainingTexts = Enumerable.Range(0, 20).Select(i => "sample " + new string('x', i + 1)).ToArray();
        RegressionFamily textInputs = RegressionFamily.Fit("text-inputs", trainingTexts.Select(VectorFor).ToArray(),
            Enumerable.Range(0, trainingTexts.Length).Select(i => (double)i).ToArray(),
            new RegressionFamilyOptions { Folds = 2, Repeats = 1, Alphas = [1], Inputs = ["log_chars"], Texts = trainingTexts });
        textInputs.Save(directory);
        try
        {
            VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
            var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
            await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, null, null, directory);
            await app.StartAsync();
            try
            {
                string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                using var http = new HttpClient();
                var client = new VennClient(http, address);
                JsonObject questions = new() { ["score"] = new JsonObject { ["type"] = "score", ["family"] = family.Name } };
                JsonObject response = await client.DecideAsync("first", questions);
                RegressionAnswer expected = family.Predict(VectorFor("first"));
                Assert.Equal(expected.Score, response["answers"]!["score"]!["score"]!.GetValue<double>(), 10);
                Assert.Equal(expected.Lower, response["answers"]!["score"]!["interval"]![0]!.GetValue<double>(), 10);
                Assert.Equal("family_head", response["answers"]!["score"]!["source"]!.GetValue<string>());
                response = await client.DecideAsync(new JsonObject { ["texts"] = new JsonArray("first", "second") }, questions);
                Assert.Equal(0, response["answers"]!["score"]!["rows"]![0]!["id"]!.GetValue<int>());
                Assert.Equal(expected.Score, response["answers"]!["score"]!["rows"]![0]!["score"]!.GetValue<double>(), 10);
                using HttpResponseMessage registration = await http.PostAsJsonAsync(new Uri(new Uri(address), "/indexes"),
                    new { vectors = new[] { VectorFor("first"), VectorFor("second") }, ids = new[] { "id1", "id2" } });
                string index = (await registration.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
                response = await client.DecideAsync(new JsonObject { ["index_ref"] = index }, questions);
                Assert.Equal("id1", response["answers"]!["score"]!["rows"]![0]!["id"]!.GetValue<string>());
                Assert.Equal(expected.Score, response["answers"]!["score"]!["rows"]![0]!["score"]!.GetValue<double>(), 10);
                response = await client.DecideAsync(new JsonObject { ["index_ref"] = index },
                    new JsonObject { ["apply"] = new JsonObject { ["type"] = "index_apply", ["family"] = family.Name } });
                Assert.Equal(expected.Score, response["answers"]!["apply"]!["rows"]![0]!["score"]!.GetValue<double>(), 10);
                Assert.Equal("id2", response["answers"]!["apply"]!["rows"]![1]!["id"]!.GetValue<string>());
                response = await client.DecideAsync("first", new JsonObject
                {
                    ["apply"] = new JsonObject { ["type"] = "index_apply", ["family"] = family.Name },
                });
                Assert.Equal(expected.Score, response["answers"]!["apply"]!["score"]!.GetValue<double>(), 10);
                using HttpResponseMessage stream = await http.PostAsJsonAsync(new Uri(new Uri(address), $"/index-apply/{index}"),
                    new { type = "index_apply", family = family.Name, batch_size = 1, row_cap = 1 });
                Assert.Equal(HttpStatusCode.OK, stream.StatusCode);
                JsonNode chunk = JsonNode.Parse((await stream.Content.ReadAsStringAsync()).Trim())!;
                Assert.Equal("id1", chunk["rows"]![0]!["id"]!.GetValue<string>());
                Assert.Equal(expected.Score, chunk["rows"]![0]!["score"]!.GetValue<double>(), 10);
                HttpRequestException badThreshold = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync("first",
                    new JsonObject { ["q"] = new JsonObject { ["type"] = "index_apply", ["family"] = family.Name, ["threshold"] = 1.1 } }));
                Assert.Equal(HttpStatusCode.BadRequest, badThreshold.StatusCode);
                Assert.Contains("threshold", badThreshold.Message);
                HttpRequestException prewarmed = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync("first",
                    new JsonObject { ["q"] = new JsonObject { ["type"] = "index_apply", ["family"] = family.Name, ["question_ref"] = "missing" } }));
                Assert.Equal(HttpStatusCode.UnprocessableEntity, prewarmed.StatusCode);
                Assert.Contains("prewarm_override", prewarmed.Message);
                JsonObject textApply = await client.DecideAsync(new JsonObject { ["texts"] = new JsonArray(trainingTexts[0], trainingTexts[1]) },
                    new JsonObject { ["apply"] = new JsonObject { ["type"] = "index_apply", ["family"] = textInputs.Name } });
                RegressionAnswer textExpected = textInputs.Predict(VectorFor(trainingTexts[0]), trainingTexts[0]);
                Assert.Equal(textExpected.Score, textApply["answers"]!["apply"]!["rows"]![0]!["score"]!.GetValue<double>(), 10);
                using HttpResponseMessage cannotStreamText = await http.PostAsJsonAsync(new Uri(new Uri(address), $"/index-apply/{index}"),
                    new { type = "index_apply", family = textInputs.Name });
                Assert.Equal(HttpStatusCode.UnprocessableEntity, cannotStreamText.StatusCode);
                Assert.Contains("family_state", await cannotStreamText.Content.ReadAsStringAsync());
                HttpRequestException wrongKind = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync("first",
                    new JsonObject { ["q"] = new JsonObject { ["type"] = "choice", ["family"] = family.Name } }));
                Assert.Equal(HttpStatusCode.UnprocessableEntity, wrongKind.StatusCode);
                Assert.Contains("family_kind", wrongKind.Message);
                HttpRequestException prompt = await Assert.ThrowsAsync<HttpRequestException>(() => client.DecideAsync("first",
                    new JsonObject { ["q"] = new JsonObject { ["type"] = "score", ["family"] = textOnly.Name } }));
                Assert.Equal(HttpStatusCode.UnprocessableEntity, prompt.StatusCode);
                Assert.Contains("family_state", prompt.Message);
            }
            finally { await app.StopAsync(); }
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public async Task RegistersIndexesAndStreamsPreparedQuestions()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        int embeds = 0;
        var api = new VennDecisionsApi(model, (texts, _) =>
        {
            embeds++;
            return Task.FromResult(texts.Select(VectorFor).ToArray());
        });
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            float[][] vectors = [VectorFor("first"), VectorFor("second"), VectorFor("third")];
            using HttpResponseMessage registration = await http.PostAsJsonAsync("/indexes", new { vectors, ids = new[] { "a", "b", "c" }, outcomes = new[] { 1, 2, 3 } });
            Assert.Equal(HttpStatusCode.OK, registration.StatusCode);
            string index = (await registration.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
            var decisionClient = new VennClient(http, address);
            JsonObject nearest = await decisionClient.DecideAsync(
                new JsonObject { ["vector"] = new JsonArray(vectors[0].Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()) },
                new JsonObject { ["near"] = new JsonObject { ["type"] = "nearest_reference", ["store"] = index, ["k"] = 2 } });
            Assert.Equal("1", nearest["answers"]!["near"]!["answer"]!.GetValue<string>());
            Assert.Equal(0.7219099402427673, nearest["answers"]!["near"]!["confidence"]!.GetValue<double>(), 6);
            Assert.Equal(new[] { "a", "c" }, nearest["answers"]!["near"]!["evidence_ids"]!.AsArray().Select(id => id!.GetValue<string>()));
            using HttpResponseMessage numericRegistration = await http.PostAsJsonAsync("/indexes", new { vectors = vectors[..2], ids = new[] { 11, 22 }, outcomes = new[] { "first", "second" } });
            string numericIndex = (await numericRegistration.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
            JsonObject abstained = await decisionClient.DecideAsync(
                new JsonObject { ["vector"] = new JsonArray(vectors[0].Select(value => (JsonNode?)JsonValue.Create(value)).ToArray()) },
                new JsonObject { ["near"] = new JsonObject { ["type"] = "nearest_reference", ["store"] = numericIndex, ["threshold"] = 1 } });
            Assert.Equal("none", abstained["answers"]!["near"]!["answer"]!.GetValue<string>());
            Assert.Equal(11, abstained["answers"]!["near"]!["evidence_ids"]![0]!.GetValue<int>());
            JsonObject indexed = await decisionClient.DecideAsync(new JsonObject { ["index_ref"] = index },
                new JsonObject { ["odd"] = new JsonObject { ["type"] = "set_membership" } });
            Assert.Equal(3, indexed["answers"]!["odd"]!["distances"]!.AsArray().Count);
            using HttpResponseMessage applied = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { index_ref = index },
                questions = new
                {
                    apply = new
                    {
                        type = "index_apply",
                        instructions_vec = VectorFor("Select a route"),
                        options = new[] { new { label = "first", vector = VectorFor("first") }, new { label = "second", vector = VectorFor("second") } },
                        row_cap = 2,
                        batch_size = 1,
                    },
                },
            });
            Assert.Equal(HttpStatusCode.OK, applied.StatusCode);
            JsonNode appliedAnswer = (await applied.Content.ReadFromJsonAsync<JsonObject>())!["answers"]!["apply"]!;
            Assert.Equal(2, appliedAnswer["batches"]!.GetValue<int>());
            Assert.Equal(new[] { "a", "b" }, appliedAnswer["rows"]!.AsArray().Select(row => row!["id"]!.GetValue<string>()));
            Assert.Equal(0.9999423027038574, appliedAnswer["rows"]![0]!["probabilities"]!["first"]!.GetValue<double>(), 5);

            using HttpResponseMessage invalidK = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { vector = vectors[0] },
                questions = new { near = new { type = "nearest_reference", store = index, k = 0 } },
            });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, invalidK.StatusCode);
            Assert.Contains("nearest_k", await invalidK.Content.ReadAsStringAsync());
            using HttpResponseMessage unlabeledRegistration = await http.PostAsJsonAsync("/indexes", new { vectors = vectors[..2], ids = new[] { "x", "y" } });
            string unlabeled = (await unlabeledRegistration.Content.ReadFromJsonAsync<JsonObject>())!["index_ref"]!.GetValue<string>();
            using HttpResponseMessage invalidLabels = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { vector = vectors[0] },
                questions = new { near = new { type = "nearest_reference", store = unlabeled } },
            });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, invalidLabels.StatusCode);
            Assert.Contains("nearest_input", await invalidLabels.Content.ReadAsStringAsync());
            var question = new JsonObject
            {
                ["type"] = "index_apply",
                ["instructions"] = "Select a route",
                ["options"] = new JsonArray("first", "second"),
                ["row_cap"] = 2,
                ["batch_size"] = 1,
                ["threshold"] = 1,
            };
            using HttpResponseMessage prewarm = await http.PostAsJsonAsync("/questions/routing", question);
            Assert.Equal(HttpStatusCode.OK, prewarm.StatusCode);
            string reference = (await prewarm.Content.ReadFromJsonAsync<JsonObject>())!["question_ref"]!.GetValue<string>();
            Assert.Equal(1, embeds);
            JsonObject prewarmed = await decisionClient.DecideAsync(new JsonObject { ["index_ref"] = index }, new JsonObject
            {
                ["apply"] = new JsonObject { ["type"] = "index_apply", ["question_ref"] = reference, ["row_cap"] = 1 },
            });
            Assert.Equal("a", prewarmed["answers"]!["apply"]!["rows"]![0]!["id"]!.GetValue<string>());
            Assert.Equal(1, embeds);
            using HttpResponseMessage overrideQuestion = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { index_ref = index },
                questions = new { apply = new { type = "index_apply", question_ref = reference, instructions = "Changed" } },
            });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, overrideQuestion.StatusCode);
            Assert.Contains("prewarm_override", await overrideQuestion.Content.ReadAsStringAsync());
            using HttpResponseMessage streamed = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference });
            Assert.Equal(HttpStatusCode.OK, streamed.StatusCode);
            Assert.Equal("application/x-ndjson", streamed.Content.Headers.ContentType!.MediaType);
            JsonNode[] chunks = (await streamed.Content.ReadAsStringAsync()).Split('\n', StringSplitOptions.RemoveEmptyEntries)
                .Select(line => JsonNode.Parse(line)!).ToArray();
            Assert.Equal(new[] { 0, 1 }, chunks.Select(chunk => chunk["offset"]!.GetValue<int>()));
            Assert.Equal(new[] { "a", "b" }, chunks.Select(chunk => chunk["rows"]![0]!["id"]!.GetValue<string>()));
            PreparedQuestion expected = model.Prepare(VectorFor("Select a route"), [new VennOption("first", VectorFor("first")), new VennOption("second", VectorFor("second"))]);
            DecisionResult answer = expected.Choice(vectors[0]);
            Assert.Equal(answer.Answer, chunks[0]["rows"]![0]!["answer"]!.GetValue<string>());
            Assert.Equal(answer.Probabilities["first"], chunks[0]["rows"]![0]!["probabilities"]!["first"]!.GetValue<double>(), 6);
            Assert.Equal(0.9999423027038574, chunks[0]["rows"]![0]!["probabilities"]!["first"]!.GetValue<double>(), 5);
            Assert.Equal(0.9999657869338989, chunks[1]["rows"]![0]!["probabilities"]!["second"]!.GetValue<double>(), 5);
            Assert.Equal(1, embeds);

            using HttpResponseMessage direct = await http.PostAsJsonAsync($"/index-apply/{index}", new
            {
                type = "index_apply",
                instructions_vec = VectorFor("Select a route"),
                options = new[] { new { label = "first", vector = VectorFor("first") }, new { label = "second", vector = VectorFor("second") } },
                row_cap = 1,
            });
            Assert.Equal(HttpStatusCode.OK, direct.StatusCode);
            Assert.Equal(answer.Answer, JsonNode.Parse((await direct.Content.ReadAsStringAsync()).Trim())!["rows"]![0]!["answer"]!.GetValue<string>());
            Assert.Equal(1, embeds);

            using HttpResponseMessage forced = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference, row_cap = 1, threshold = 1 });
            Assert.Equal("none", JsonNode.Parse((await forced.Content.ReadAsStringAsync()).Trim())!["rows"]![0]!["answer"]!.GetValue<string>());
            using HttpResponseMessage empty = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference, row_cap = 0 });
            Assert.Equal("", await empty.Content.ReadAsStringAsync());
            using HttpResponseMessage badLimit = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference, batch_size = 0 });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, badLimit.StatusCode);
            Assert.Contains("stream_limit", await badLimit.Content.ReadAsStringAsync());
            using HttpResponseMessage nullLimit = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference, row_cap = (int?)null });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, nullLimit.StatusCode);
            using HttpResponseMessage badType = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference, type = 123 });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, badType.StatusCode);
            using HttpResponseMessage duplicate = await http.PostAsJsonAsync("/indexes", new { vectors = vectors[..2], ids = new[] { "a", "a" } });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, duplicate.StatusCode);
            using HttpResponseMessage badVector = await http.PostAsJsonAsync("/indexes", new { vectors = new[] { new float[VennModel.Dimensions] }, ids = new[] { "a" } });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, badVector.StatusCode);
            using HttpResponseMessage deleted = await http.DeleteAsync($"/indexes/{index}");
            Assert.Equal(HttpStatusCode.OK, deleted.StatusCode);
            using HttpResponseMessage missing = await http.PostAsJsonAsync($"/index-apply/{index}", new { question_ref = reference });
            Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
            using HttpResponseMessage missingDecision = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { index_ref = index },
                questions = new { odd = new { type = "set_membership" } },
            });
            Assert.Equal(HttpStatusCode.NotFound, missingDecision.StatusCode);
        }
        finally { await app.StopAsync(); }
    }

    [Fact]
    public async Task HostsHealthAndDecisionsRoutesOverLoopback()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features
                .Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient();
            using HttpResponseMessage health = await http.GetAsync(new Uri(new Uri(address), "/health"));
            Assert.Equal(HttpStatusCode.OK, health.StatusCode);
            JsonObject healthJson = (await JsonNode.ParseAsync(await health.Content.ReadAsStreamAsync()))!.AsObject();
            Assert.Equal("ok", healthJson["status"]!.GetValue<string>());

            var client = new VennClient(http, address);
            JsonObject result = await client.DecideAsync("A sample request", new JsonObject
            {
                ["route"] = new JsonObject
                {
                    ["type"] = "choice",
                    ["instructions"] = "Choose a route",
                    ["criteria"] = new JsonObject { ["account"] = "Account access", ["billing"] = "Payment question" },
                },
            });
            Assert.Equal("Venn", result["provider"]!.GetValue<string>());
            Assert.Equal("choice", result["answers"]!["route"]!["type"]!.GetValue<string>());

            float[][] points = Enumerable.Repeat(VectorFor("cluster"), 7).Append(VectorFor("outlier")).ToArray();
            var state = new JsonObject
            {
                ["vectors"] = new JsonArray(points.Select(point => (JsonNode?)new JsonArray(point.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray())).ToArray()),
            };
            JsonObject geometric = await client.DecideAsync(state, new JsonObject
            {
                ["odd"] = new JsonObject { ["type"] = "set_membership", ["method"] = "knn5" },
            });
            Assert.Equal(7, geometric["answers"]!["odd"]!["answer"]!.GetValue<int>());
            JsonObject shift = await client.DecideAsync(state.DeepClone().AsObject(), new JsonObject
            {
                ["shift"] = new JsonObject { ["type"] = "population_shift", ["batch_b"] = state["vectors"]!.DeepClone() },
            });
            Assert.False(shift["answers"]!["shift"]!["shifted"]!.GetValue<bool>());
            Assert.False(shift["answers"]!["shift"]!["p_value_is_posterior"]!.GetValue<bool>());
            JsonObject textGeometric = await client.DecideAsync(
                new JsonObject { ["texts"] = new JsonArray("cluster", "cluster", "cluster", "cluster", "cluster", "cluster", "cluster", "outlier") },
                new JsonObject { ["odd"] = new JsonObject { ["type"] = "set_membership", ["method"] = "knn5" } });
            Assert.Equal(7, textGeometric["answers"]!["odd"]!["answer"]!.GetValue<int>());
        }
        finally
        {
            await app.StopAsync();
        }
    }

    [Fact]
    public async Task RegistersAppliesAndDeletesCalibrationOverHttp()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-http-calibration-" + Guid.NewGuid().ToString("N"));
        string path = Path.Combine(directory, "calibrations.json");
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var registry = new CalibrationRegistry(path);
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()), registry);
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            var client = new VennClient(http, address);
            JsonObject questions = new()
            {
                ["route"] = new JsonObject
                {
                    ["type"] = "choice",
                    ["family"] = "routing",
                    ["instructions"] = "Choose a route",
                    ["criteria"] = new JsonObject { ["account"] = "Account access", ["billing"] = "Payment question" },
                },
                ["rating"] = new JsonObject
                {
                    ["type"] = "score",
                    ["family"] = "routing",
                    ["instructions"] = "Choose a route",
                    ["criteria"] = new JsonArray("Account access", "Payment question"),
                },
            };
            async Task<JsonNode> Answers() => (await client.DecideAsync("Account access", questions.DeepClone().AsObject()))["answers"]!;

            JsonNode original = await Answers();
            double originalConfidence = original["route"]!["confidence"]!.GetValue<double>();
            double originalScore = original["rating"]!["score"]!.GetValue<double>();
            float[][] logits = Enumerable.Range(0, 240).Select(i => new[] { 4f, -4f, 0f }).ToArray();
            int[] targets = Enumerable.Repeat(1, logits.Length).ToArray();
            using HttpResponseMessage response = await http.PutAsJsonAsync("/calibrations/routing", new { logits, targets });
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            JsonObject body = (await JsonNode.ParseAsync(await response.Content.ReadAsStreamAsync()))!.AsObject();
            double temperature = body["temperature"]!.GetValue<double>();
            Assert.Equal(temperature, new CalibrationRegistry(path).GetTemperature("routing"));
            JsonNode calibrated = await Answers();
            Assert.NotEqual(originalConfidence, calibrated["route"]!["confidence"]!.GetValue<double>());
            Assert.Equal(originalScore, calibrated["rating"]!["score"]!.GetValue<double>());
            using HttpResponseMessage scoreResponse = await http.PutAsJsonAsync("/calibrations/routing", new { logits, targets, type = "Score" });
            Assert.Equal(HttpStatusCode.OK, scoreResponse.StatusCode);
            Assert.NotEqual(originalScore, (await Answers())["rating"]!["score"]!.GetValue<double>());

            using HttpResponseMessage invalid = await http.PutAsJsonAsync("/calibrations/routing", new { logits, targets = Enumerable.Repeat(0.5, 240) });
            Assert.Equal(HttpStatusCode.BadRequest, invalid.StatusCode);
            Assert.Contains("calibration_labels", await invalid.Content.ReadAsStringAsync());
            Assert.Equal(temperature, registry.GetTemperature("routing"));
            using HttpResponseMessage small = await http.PutAsJsonAsync("/calibrations/routing", new { logits = logits[..10], targets = targets[..10] });
            Assert.Contains("calibration_size", await small.Content.ReadAsStringAsync());

            using HttpResponseMessage delete = await http.DeleteAsync("/calibrations/routing");
            Assert.Equal(HttpStatusCode.OK, delete.StatusCode);
            JsonNode choiceDeleted = await Answers();
            Assert.Equal(originalConfidence, choiceDeleted["route"]!["confidence"]!.GetValue<double>());
            Assert.NotEqual(originalScore, choiceDeleted["rating"]!["score"]!.GetValue<double>());
            using HttpResponseMessage deleteScore = await http.DeleteAsync("/calibrations/routing?type=Score");
            Assert.Equal(HttpStatusCode.OK, deleteScore.StatusCode);
            Assert.Empty(new CalibrationRegistry(path).Temperatures);
            Assert.Equal(originalScore, (await Answers())["rating"]!["score"]!.GetValue<double>());
        }
        finally
        {
            await app.StopAsync();
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }
    [Fact]
    public async Task ReturnsStructuredContractErrors()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features
                .Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient();
            using HttpResponseMessage response = await http.PostAsJsonAsync(new Uri(new Uri(address), "/api/alpha/decisions"),
                new { model = "unknown", state = "text", questions = new { q = new { type = "choice" } } });
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            JsonObject body = (await JsonNode.ParseAsync(await response.Content.ReadAsStreamAsync()))!.AsObject();
            Assert.Equal("decision_model", body["error"]!["code"]!.GetValue<string>());

            Uri serverAddress = new(address);
            using var unapprovedHost = new HttpRequestMessage(HttpMethod.Get, new Uri(serverAddress, "/health"));
            unapprovedHost.Headers.Host = $"custom.local:{serverAddress.Port}";
            using HttpResponseMessage hostRejected = await http.SendAsync(unapprovedHost);
            Assert.Equal(HttpStatusCode.BadRequest, hostRejected.StatusCode);

            using var crossOrigin = new HttpRequestMessage(HttpMethod.Post, new Uri(new Uri(address), "/api/alpha/decisions"))
            {
                Content = JsonContent.Create(new { model = "venn-1", state = "text", questions = new { q = new { type = "choice" } } }),
            };
            crossOrigin.Headers.Add("Origin", "https://attacker.example");
            using HttpResponseMessage forbidden = await http.SendAsync(crossOrigin);
            Assert.Equal(HttpStatusCode.Forbidden, forbidden.StatusCode);
            JsonObject originError = (await JsonNode.ParseAsync(await forbidden.Content.ReadAsStreamAsync()))!.AsObject();
            Assert.Equal("request_origin", originError["error"]!["code"]!.GetValue<string>());
        }
        finally
        {
            await app.StopAsync();
        }
    }

    [Fact]
    public async Task AnswersTaggedOutcomeBatchesOverLoopback()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        var tag = new VectorTag("experimental:test", new string('a', 40), "test", 3, "state");
        var store = new OutcomeStore(tag);
        store.Add("a", "a1", [1, 0, 0], 5, new Dictionary<string, object?> { ["group"] = "one", ["rank"] = 2L });
        store.Add("a", "a2", [0, 1, 0], 1, new Dictionary<string, object?> { ["group"] = "one", ["rank"] = 2L });
        store.Add("a", "excluded", [1, 0, 0], -100, new Dictionary<string, object?> { ["group"] = "other" });
        store.Add("b", "b1", [1, 0, 0], 3, new Dictionary<string, object?> { ["group"] = "one", ["rank"] = 2L });
        var outcomes = new VennOutcomeApi();
        string handle = outcomes.RegisterStore(store);
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, outcomes);
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient();
            var client = new VennClient(http, address);
            JsonObject question = new()
            {
                ["type"] = "nearest_outcome",
                ["store"] = handle,
                ["options"] = new JsonArray("a", "b"),
                ["k"] = 1,
                ["filters"] = new JsonObject { ["group"] = "one", ["rank"] = 2 },
            };
            JsonArray states = new()
                {
                    new JsonObject { ["vector"] = new JsonArray(1, 0, 0), ["tag"] = tag.ToJsonObject() },
                    new JsonObject { ["vector"] = new JsonArray(0, 1, 0), ["tag"] = tag.ToJsonObject() },
                };
            JsonObject response = await client.DecideBatchAsync(states, new JsonObject { ["route"] = question }, epsilon: [0, 0]);
            JsonArray results = response["results"]!.AsArray();
            Assert.Equal(2, results.Count);
            Assert.Equal("a", results[0]!["answers"]!["route"]!["answer"]!.GetValue<string>());
            Assert.Equal("b", results[1]!["answers"]!["route"]!["answer"]!.GetValue<string>());
            Assert.Equal(5, results[0]!["answers"]!["route"]!["options"]!["a"]!["mean"]!.GetValue<double>());
            Assert.Equal("a1", results[0]!["answers"]!["route"]!["options"]!["a"]!["evidence_ids"]![0]!.GetValue<string>());
            Assert.Equal(1, results[0]!["answers"]!["route"]!["action_probability"]!.GetValue<double>());
            Assert.True(JsonNode.DeepEquals(tag.ToJsonObject(), response["vector_tag"]));
            Assert.True(JsonNode.DeepEquals(states[0]!["vector"], results[0]!["vector"]));
            JsonObject single = await client.DecideAsync(states[0]!.DeepClone().AsObject(),
                new JsonObject { ["route"] = question.DeepClone() }, returnVector: true);
            Assert.Equal("nearest_outcome", single["answers"]!["route"]!["type"]!.GetValue<string>());
            Assert.Equal("a", single["answers"]!["route"]!["answer"]!.GetValue<string>());
            Assert.Equal("a1", single["answers"]!["route"]!["options"]!["a"]!["evidence_ids"]![0]!.GetValue<string>());
            Assert.True(JsonNode.DeepEquals(tag.ToJsonObject(), single["venn"]!["vector_tag"]));
            Assert.True(JsonNode.DeepEquals(states[0]!["vector"], single["venn"]!["vector"]));
            using HttpResponseMessage mixed = await http.PostAsJsonAsync(new Uri(new Uri(address), "/api/alpha/decisions"), new JsonObject
            {
                ["model"] = "venn-1",
                ["state"] = states[0]!.DeepClone(),
                ["questions"] = new JsonObject
                {
                    ["route"] = question.DeepClone(),
                    ["other"] = new JsonObject { ["type"] = "choice", ["instructions"] = "Pick" },
                },
            });
            Assert.Equal(HttpStatusCode.UnprocessableEntity, mixed.StatusCode);
            Assert.Contains("outcome_request", await mixed.Content.ReadAsStringAsync());
            JsonObject wrongTag = states[0]!.DeepClone().AsObject();
            wrongTag["tag"]!["fields"] = new JsonArray("other");
            HttpRequestException wrongTagError = await Assert.ThrowsAsync<HttpRequestException>(() =>
                client.DecideAsync(wrongTag, new JsonObject { ["route"] = question.DeepClone() }));
            Assert.Equal(HttpStatusCode.UnprocessableEntity, wrongTagError.StatusCode);
            Assert.Contains("outcome_request", wrongTagError.Message);

            JsonArray invalidStates = states.DeepClone().AsArray();
            invalidStates[1]!["tag"]!["fields"] = new JsonArray("other");
            HttpRequestException error = await Assert.ThrowsAsync<HttpRequestException>(() =>
                client.DecideBatchAsync(invalidStates, new JsonObject { ["route"] = question.DeepClone() }));
            Assert.Equal(HttpStatusCode.BadRequest, error.StatusCode);
            Assert.Contains("outcome_request", error.Message);
            error = await Assert.ThrowsAsync<HttpRequestException>(() =>
                client.DecideBatchAsync(states, new JsonObject { ["route"] = question.DeepClone() }, epsilon: [2, 0]));
            Assert.Equal(HttpStatusCode.BadRequest, error.StatusCode);
        }
        finally
        {
            await app.StopAsync();
        }
    }

    [Fact]
    public async Task AcceptsOptedInRawRgbOutcomeBatches()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        VectorTag tag = EmbeddingGemmaImageReader.Tag(ImageRepresentation.Image70);
        var store = new OutcomeStore(tag);
        var first = new float[768]; first[0] = 1;
        var second = new float[768]; second[1] = 1;
        store.Add("a", "a", first, 3);
        store.Add("b", "b", second, 2);
        var outcomes = new VennOutcomeApi();
        string handle = outcomes.RegisterStore(store);
        int calls = 0;
        float[][] Encode(ReadOnlyMemory<byte> rgb, int count, int height, int width, ImageRepresentation representation)
        {
            calls++;
            Assert.Equal(2, count);
            Assert.Equal(3, height);
            Assert.Equal(3, width);
            Assert.Equal(ImageRepresentation.Image70, representation);
            Assert.Equal(1, rgb.Span[0]);
            Assert.Equal(2, rgb.Span[27]);
            return [first, second];
        }
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, outcomes, Encode);
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient();
            var client = new VennClient(http, address);
            var questions = new JsonObject
            {
                ["q"] = new JsonObject { ["type"] = "nearest_outcome", ["store"] = handle, ["options"] = new JsonArray("a", "b") },
            };
            byte[] frames = new byte[54]; frames[0] = 1; frames[27] = 2;
            JsonObject response = await client.DecideImageBatchAsync(frames, 2, 3, 3, questions, "image-70", [0, 0]);
            Assert.Equal(2, response["results"]!.AsArray().Count);
            Assert.True(JsonNode.DeepEquals(tag.ToJsonObject(), response["vector_tag"]));
            Assert.Equal("a", response["results"]![0]!["answers"]!["q"]!["answer"]!.GetValue<string>());
            Assert.Equal(1, calls);

            async Task<(HttpStatusCode Status, string Body)> PostRaw(byte[] content, string? metadata, bool optedIn)
            {
                using var request = new HttpRequestMessage(HttpMethod.Post, new Uri(new Uri(address), "/decide-batch"))
                {
                    Content = new ByteArrayContent(content),
                };
                request.Content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("application/octet-stream");
                if (metadata is not null) request.Headers.Add("X-Venn-Batch", metadata);
                if (optedIn) request.Headers.Add("X-Venn-Experimental", "media");
                using HttpResponseMessage result = await http.SendAsync(request);
                return (result.StatusCode, await result.Content.ReadAsStringAsync());
            }
            string header = new JsonObject { ["shape"] = new JsonArray(2, 3, 3, 3), ["questions"] = questions.DeepClone(), ["representation"] = "image-70" }.ToJsonString();
            var missingOptIn = await PostRaw(frames, header, false);
            Assert.Equal(HttpStatusCode.BadRequest, missingOptIn.Status);
            Assert.Contains("experimental_media", missingOptIn.Body);
            var shortBody = await PostRaw(frames[..^1], header, true);
            Assert.Equal(HttpStatusCode.BadRequest, shortBody.Status);
            Assert.Contains("outcome_request", shortBody.Body);
            var longBody = await PostRaw([.. frames, 0], header, true);
            Assert.Equal(HttpStatusCode.BadRequest, longBody.Status);
            var badMetadata = await PostRaw(frames, "{}", true);
            Assert.Equal(HttpStatusCode.BadRequest, badMetadata.Status);
            Assert.Equal(1, calls);
        }
        finally
        {
            await app.StopAsync();
        }
    }
    [SkippableFact]
    public async Task AnswersRawImagesUsingOnnxReader()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path) || !File.Exists(Path.Combine(path, "onnx", "vision_encoder.onnx_data")),
            "Set VENN_READER_MODEL_DIR to the ONNX model including vision weights.");
        using var imageReader = EmbeddingGemmaImageReader.Load(path!);
        byte[] image = Enumerable.Range(0, 27).Select(i => (byte)(i * 9)).ToArray();
        float[] vector = imageReader.EncodeFrames(image, 1, 3, 3, ImageRepresentation.Image70)[0];
        VectorTag tag = EmbeddingGemmaImageReader.Tag(ImageRepresentation.Image70);
        var store = new OutcomeStore(tag);
        store.Add("a", "image", vector, 1);
        var outcomes = new VennOutcomeApi();
        string handle = outcomes.RegisterStore(store);
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0", null, outcomes, imageReader.EncodeFrames);
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient();
            var client = new VennClient(http, address);
            JsonObject response = await client.DecideImageBatchAsync(image, 1, 3, 3, new JsonObject
            {
                ["q"] = new JsonObject { ["type"] = "nearest_outcome", ["store"] = handle, ["options"] = new JsonArray("a") },
            }, "image-70");
            Assert.Equal("a", response["results"]![0]!["answers"]!["q"]!["answer"]!.GetValue<string>());
            Assert.Equal("image", response["results"]![0]!["answers"]!["q"]!["options"]!["a"]!["evidence_ids"]![0]!.GetValue<string>());
        }
        finally
        {
            await app.StopAsync();
        }
    }

    [Fact]
    public void RefusesNonLoopbackBindings()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        Assert.Throws<ArgumentException>(() => VennServer.CreateApp(api, "http://0.0.0.0:8000"));
    }

    [Fact]
    public async Task AllowsExplicitHostnamesWithoutChangingLoopbackBinding()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        await using WebApplication app = VennServer.CreateAppWithAllowedHosts(api, ["venn.local"], "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            Uri address = new(app.Services.GetRequiredService<IServer>().Features
                .Get<IServerAddressesFeature>()!.Addresses.Single());
            using var http = new HttpClient();
            using var allowed = new HttpRequestMessage(HttpMethod.Get, new Uri(address, "/health"));
            allowed.Headers.Host = $"venn.local:{address.Port}";
            allowed.Headers.Add("Origin", $"http://venn.local:{address.Port}");
            using HttpResponseMessage accepted = await http.SendAsync(allowed);
            Assert.Equal(HttpStatusCode.OK, accepted.StatusCode);

            using var defaultHost = new HttpRequestMessage(HttpMethod.Get, new Uri(address, "/health"));
            using HttpResponseMessage defaultHostRejected = await http.SendAsync(defaultHost);
            Assert.Equal(HttpStatusCode.BadRequest, defaultHostRejected.StatusCode);

            using var denied = new HttpRequestMessage(HttpMethod.Get, new Uri(address, "/health"));
            denied.Headers.Host = $"other.local:{address.Port}";
            using HttpResponseMessage rejected = await http.SendAsync(denied);
            Assert.Equal(HttpStatusCode.BadRequest, rejected.StatusCode);
        }
        finally
        {
            await app.StopAsync();
        }
    }

    private static float[] VectorFor(string text)
    {
        var vector = new float[VennModel.Dimensions];
        uint hash = 2166136261;
        foreach (char character in text) hash = (hash ^ character) * 16777619;
        vector[(int)(hash % VennModel.Dimensions)] = 1;
        return vector;
    }
}
