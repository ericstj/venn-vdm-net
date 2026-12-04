using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class QdrantOutcomeAdapterTests
{
    private static readonly VectorTag Tag = new("experimental:test", new string('a', 40), "test", 2);

    [SkippableFact]
    public async Task ScrollsLiveNamedTextVectorsInBatches()
    {
        string? endpoint = Environment.GetEnvironmentVariable("VENN_QDRANT_ENDPOINT");
        Skip.If(string.IsNullOrEmpty(endpoint), "Set VENN_QDRANT_ENDPOINT to a Qdrant server to run this test.");
        using var http = new HttpClient { BaseAddress = new Uri(endpoint!.TrimEnd('/') + "/") };
        string collection = "venn_test_" + Guid.NewGuid().ToString("N");
        using (HttpResponseMessage create = await http.PutAsJsonAsync($"collections/{collection}",
            new { vectors = new { text = new { size = 768, distance = "Cosine" } } })) create.EnsureSuccessStatusCode();
        try
        {
            using (HttpResponseMessage insert = await http.PutAsJsonAsync($"collections/{collection}/points?wait=true", new
            {
                points = Enumerable.Range(1, 3).Select(id => new
                {
                    id,
                    vector = new { text = Enumerable.Repeat(1f, 768).ToArray() },
                    payload = new { outcome = id },
                }).ToArray(),
            })) insert.EnsureSuccessStatusCode();
            var adapter = new QdrantAdapter(http, endpoint, collection, vectorName: "text", outcomeKey: "outcome");
            VectorBatch[] batches = adapter.Batches(2).ToArray();
            Assert.Equal(new[] { 2, 1 }, batches.Select(batch => batch.Ids.Count));
            Assert.Equal(new[] { "1", "2", "3" }, batches.SelectMany(batch => batch.Ids));
            Assert.Equal(new[] { 1, 2, 3 }, batches.SelectMany(batch => batch.Outcomes).Select(value => Assert.IsType<JsonElement>(value).GetInt32()));
            Assert.Same(VectorTag.Text, batches[0].Tag);
            Assert.Equal(768, batches[0].Vectors[0].Length);
            Assert.Throws<InvalidDataException>(() => new QdrantAdapter(http, endpoint, collection).Batches().ToArray());
        }
        finally
        {
            using HttpResponseMessage delete = await http.DeleteAsync($"collections/{collection}");
            delete.EnsureSuccessStatusCode();
        }
    }

    [Fact]
    public void ScrollReaderRejectsNonAdvancingCursors()
    {
        using var http = new HttpClient(new StubHandler(_ => Json("""{"result":{"points":[],"next_page_offset":1}}""")));
        var adapter = new QdrantAdapter(http, "http://localhost:6333", "cases");
        Assert.Throws<InvalidDataException>(() => adapter.Batches().ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Batches(0));
    }

    [SkippableFact]
    public async Task SearchesLiveQdrantWithPrefiltersAndAnswers()
    {
        string? endpoint = Environment.GetEnvironmentVariable("VENN_QDRANT_ENDPOINT");
        Skip.If(string.IsNullOrEmpty(endpoint), "Set VENN_QDRANT_ENDPOINT to a Qdrant server to run this test.");
        using var http = new HttpClient { BaseAddress = new Uri(endpoint!.TrimEnd('/') + "/") };
        string collection = "venn_test_" + Guid.NewGuid().ToString("N");
        using (HttpResponseMessage create = await http.PutAsJsonAsync($"collections/{collection}",
            new { vectors = new { size = 2, distance = "Euclid" } })) create.EnsureSuccessStatusCode();
        try
        {
            using (HttpResponseMessage insert = await http.PutAsJsonAsync($"collections/{collection}/points?wait=true", new
            {
                points = new[]
                {
                    new { id = 1, vector = new[] { 1f, 0f }, payload = new { option = "a", outcome = 100.0, region = "west", deleted = (bool?)null, level = 0.5 } },
                    new { id = 2, vector = new[] { 1f, 0.1f }, payload = new { option = "a", outcome = 2.0, region = "east", deleted = (bool?)null, level = 0.5 } },
                    new { id = 3, vector = new[] { 1f, 0.2f }, payload = new { option = "a", outcome = 4.0, region = "east", deleted = (bool?)null, level = 0.5 } },
                    new { id = 4, vector = new[] { 1f, 0.05f }, payload = new { option = "b", outcome = 5.0, region = "east", deleted = (bool?)null, level = 0.5 } },
                    new { id = 5, vector = new[] { 1f, 0f }, payload = new { option = "b", outcome = 50.0, region = "east", deleted = (bool?)true, level = 0.5 } },
                },
            })) insert.EnsureSuccessStatusCode();
            var adapter = new QdrantOutcomeAdapter(http, endpoint, collection, Tag, exact: true);
            var filters = new Dictionary<string, object?> { ["region"] = "east", ["deleted"] = null, ["level"] = 0.5 };
            var neighbors = adapter.Search([new float[] { 1, 0 }, new float[] { 1, 0.2f }], ["a", "b"], 2, filters);
            Assert.Equal(new[] { "2", "3" }, neighbors["a"][0].Select(item => item.Id));
            Assert.Equal(new[] { "3", "2" }, neighbors["a"][1].Select(item => item.Id));
            Assert.Equal(0.01, neighbors["a"][0][0].Distance, 6);
            Assert.Equal(new[] { "4" }, neighbors["b"][0].Select(item => item.Id));
            OutcomeResult answer = new OutcomeAdapterService(adapter).Decide([1, 0], Tag, ["a", "b"], k: 2,
                filters: filters, random: new Random(0));
            Assert.Equal("b", answer.Answer);
            Assert.Equal(3, answer.Options["a"].Mean);
            Assert.Equal(1, answer.ActionProbability);
            Assert.Throws<NotSupportedException>(() => adapter.Search([new float[] { 1, 0 }], ["a"], 2, exactMatch: true));
            Assert.Throws<ArgumentException>(() => new QdrantOutcomeAdapter(http, endpoint, collection,
                new VectorTag("experimental:test", new string('a', 40), "test", 3)));
        }
        finally
        {
            using HttpResponseMessage delete = await http.DeleteAsync($"collections/{collection}");
            delete.EnsureSuccessStatusCode();
        }
    }

    [Fact]
    public void RejectsWrongCollectionConfigurationAndMalformedResults()
    {
        using var wrong = new HttpClient(new StubHandler(_ => Json("""
            {"result":{"config":{"params":{"vectors":{"size":2,"distance":"Cosine"}}}}}
            """)));
        Assert.Throws<ArgumentException>(() => new QdrantOutcomeAdapter(wrong, "http://localhost:6333", "cases", Tag));
        Assert.Throws<ArgumentException>(() => new QdrantOutcomeAdapter(wrong, "http://localhost:6333", "..", Tag));

        using var http = new HttpClient(new StubHandler(request => Json(request.Method == HttpMethod.Get
            ? """{"result":{"config":{"params":{"vectors":{"size":2,"distance":"Euclid"}}}}}"""
            : """{"result":{"points":[{"id":1,"score":0.5,"payload":{}}]}}""")));
        var adapter = new QdrantOutcomeAdapter(http, "http://localhost:6333", "cases", Tag);
        Assert.Throws<InvalidDataException>(() => adapter.Search([new float[] { 1, 0 }], ["a"], 1));

        using var malformed = new HttpClient(new StubHandler(_ => Json("""{"result":null}""")));
        Assert.Throws<ArgumentException>(() => new QdrantOutcomeAdapter(malformed, "http://localhost:6333", "cases", Tag));
    }

    [Fact]
    public void QueryUsesOptionAndMetadataPrefiltersWithIndexSearchByDefault()
    {
        JsonObject? sent = null;
        using var http = new HttpClient(new StubHandler(request =>
        {
            if (request.Method == HttpMethod.Get)
                return Json("""{"result":{"config":{"params":{"vectors":{"size":2,"distance":"Euclid"}}}}}""");
            sent = JsonNode.Parse(request.Content!.ReadAsStringAsync().GetAwaiter().GetResult())!.AsObject();
            return Json("""{"result":{"points":[{"id":"case","score":0.5,"payload":{"outcome":4}}]}}""");
        }));
        var adapter = new QdrantOutcomeAdapter(http, "http://localhost:6333", "cases", Tag);
        var result = adapter.Search([new float[] { 1, 0 }], ["a"], 1,
            new Dictionary<string, object?> { ["tenant"] = "east", ["deleted"] = null, ["value"] = 0.5 });
        Assert.Equal(0.25, result["a"][0][0].Distance);
        Assert.False(sent!["params"]!["exact"]!.GetValue<bool>());
        JsonArray conditions = sent["filter"]!["must"]!.AsArray();
        Assert.Equal("a", conditions[0]!["match"]!["value"]!.GetValue<string>());
        Assert.Equal("east", conditions[1]!["match"]!["value"]!.GetValue<string>());
        Assert.Equal("deleted", conditions[2]!["is_null"]!["key"]!.GetValue<string>());
        Assert.Equal(0.5, conditions[3]!["range"]!["gte"]!.GetValue<double>());
        Assert.Equal(0.5, conditions[3]!["range"]!["lte"]!.GetValue<double>());
    }

    private static HttpResponseMessage Json(string content) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(content, Encoding.UTF8, "application/json"),
    };

    private sealed class StubHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        protected override HttpResponseMessage Send(HttpRequestMessage request, CancellationToken cancellationToken) => respond(request);
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(respond(request));
    }
}
