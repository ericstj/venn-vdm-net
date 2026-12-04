using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class WeaviateAdapterTests
{
    private static readonly VectorTag Tag = new("experimental:test", new string('a', 40), "test", 2);

    [SkippableFact]
    public async Task SearchesLiveWeaviateWithPrefilters()
    {
        string? endpoint = Environment.GetEnvironmentVariable("VENN_WEAVIATE_ENDPOINT");
        Skip.If(string.IsNullOrEmpty(endpoint), "Set VENN_WEAVIATE_ENDPOINT to run this test.");
        using var http = new HttpClient { BaseAddress = new Uri(endpoint!.TrimEnd('/') + "/") };
        string collection = "VennTest" + Guid.NewGuid().ToString("N");
        using (HttpResponseMessage create = await http.PostAsJsonAsync("v1/schema", new
        {
            @class = collection,
            vectorizer = "none",
            vectorIndexConfig = new { distance = "l2-squared" },
            invertedIndexConfig = new { indexNullState = true, stopwords = new { preset = "none" } },
            properties = new[]
            {
                new { name = "option", dataType = new[] { "text" }, tokenization = (string?)"field" },
                new { name = "region", dataType = new[] { "text" }, tokenization = (string?)"field" },
                new { name = "outcome", dataType = new[] { "number" }, tokenization = (string?)null },
                new { name = "level", dataType = new[] { "number" }, tokenization = (string?)null },
                new { name = "deleted", dataType = new[] { "boolean" }, tokenization = (string?)null },
            },
        })) create.EnsureSuccessStatusCode();
        try
        {
            var cases = new[]
            {
                new { id = Id(1), vector = new[] { 1f, 0f }, properties = new { option = "route_a", outcome = 100.0, region = "west", deleted = (bool?)null, level = 0.5 } },
                new { id = Id(2), vector = new[] { 1f, 0.1f }, properties = new { option = "route_a", outcome = 2.0, region = "east", deleted = (bool?)null, level = 0.5 } },
                new { id = Id(3), vector = new[] { 1f, 0.2f }, properties = new { option = "route_a", outcome = 4.0, region = "east", deleted = (bool?)null, level = 0.5 } },
                new { id = Id(4), vector = new[] { 1f, 0.05f }, properties = new { option = "route_b", outcome = 5.0, region = "east", deleted = (bool?)null, level = 0.5 } },
                new { id = Id(5), vector = new[] { 1f, 0f }, properties = new { option = "route_b", outcome = 50.0, region = "east", deleted = (bool?)true, level = 0.5 } },
            };
            foreach (var item in cases)
            {
                using HttpResponseMessage inserted = await http.PostAsJsonAsync("v1/objects", new { @class = collection, item.id, item.vector, item.properties });
                inserted.EnsureSuccessStatusCode();
            }
            var adapter = new WeaviateOutcomeAdapter(http, endpoint, collection, Tag);
            var filters = new Dictionary<string, object?> { ["region"] = "east", ["deleted"] = null, ["level"] = 0.5 };
            var result = adapter.Search([[1, 0], [1, 0.2f]], ["route_a", "route_b"], 2, filters);
            Assert.Equal(new[] { Id(2), Id(3) }, result["route_a"][0].Select(item => item.Id));
            Assert.Equal(new[] { Id(3), Id(2) }, result["route_a"][1].Select(item => item.Id));
            Assert.Equal(0.01, result["route_a"][0][0].Distance, 5);
            Assert.Equal(new[] { Id(4) }, result["route_b"][0].Select(item => item.Id));
            Assert.Equal("route_b", new OutcomeAdapterService(adapter).Decide([1, 0], Tag, ["route_a", "route_b"], k: 2, filters: filters).Answer);
            Assert.Throws<NotSupportedException>(() => adapter.Search([[1, 0]], ["route_a"], 1, exactMatch: true));
        }
        finally
        {
            using HttpResponseMessage delete = await http.DeleteAsync($"v1/schema/{collection}");
            delete.EnsureSuccessStatusCode();
        }
    }

    [SkippableFact]
    public async Task ScrollsLiveNamedTextVectors()
    {
        string? endpoint = Environment.GetEnvironmentVariable("VENN_WEAVIATE_ENDPOINT");
        Skip.If(string.IsNullOrEmpty(endpoint), "Set VENN_WEAVIATE_ENDPOINT to run this test.");
        using var http = new HttpClient { BaseAddress = new Uri(endpoint!.TrimEnd('/') + "/") };
        string collection = "VennTest" + Guid.NewGuid().ToString("N");
        using (HttpResponseMessage create = await http.PostAsJsonAsync("v1/schema", new
        {
            @class = collection,
            vectorConfig = new { text = new { vectorizer = new { none = new { } }, vectorIndexType = "hnsw" } },
            properties = new[] { new { name = "outcome", dataType = new[] { "number" } } },
        })) create.EnsureSuccessStatusCode();
        try
        {
            for (int i = 1; i <= 3; i++)
            {
                using HttpResponseMessage inserted = await http.PostAsJsonAsync("v1/objects", new
                {
                    @class = collection,
                    id = Id(i),
                    vectors = new { text = Enumerable.Repeat(1f, 768).ToArray() },
                    properties = new { outcome = i },
                });
                inserted.EnsureSuccessStatusCode();
            }
            var reader = new WeaviateAdapter(http, endpoint, collection, vectorName: "text", outcomeKey: "outcome");
            VectorBatch[] batches = reader.Batches(2).ToArray();
            Assert.Equal(new[] { 2, 1 }, batches.Select(batch => batch.Ids.Count));
            Assert.Equal(new[] { Id(1), Id(2), Id(3) }, batches.SelectMany(batch => batch.Ids));
            Assert.Equal(new[] { 1, 2, 3 }, batches.SelectMany(batch => batch.Outcomes).Select(value => Assert.IsType<JsonElement>(value).GetInt32()));
            Assert.Same(VectorTag.Text, batches[0].Tag);
            Assert.Throws<InvalidDataException>(() => new WeaviateAdapter(http, endpoint, collection).Batches().ToArray());
        }
        finally
        {
            using HttpResponseMessage delete = await http.DeleteAsync($"v1/schema/{collection}");
            delete.EnsureSuccessStatusCode();
        }
    }

    [Fact]
    public void RejectsGraphQlErrorsAndInvalidNames()
    {
        using var http = new HttpClient(new StubHandler(_ => Json("""{"errors":[{"message":"invalid query"}]}""")));
        var adapter = new WeaviateOutcomeAdapter(http, "http://localhost:8080", "VennCases", Tag);
        Assert.Throws<InvalidDataException>(() => adapter.Search([[1, 0]], ["a"], 1));
        Assert.Throws<ArgumentException>(() => new WeaviateOutcomeAdapter(http, "http://localhost:8080", "Venn) {", Tag));
        Assert.Throws<ArgumentException>(() => adapter.Search([[1, 0]], ["a"], 1, new Dictionary<string, object?> { ["x] } query"] = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WeaviateAdapter(http, "http://localhost:8080", "VennCases").Batches(0));
    }

    [Fact]
    public void ScrollReaderRejectsRepeatedIds()
    {
        string vector = JsonSerializer.Serialize(Enumerable.Repeat(1f, 768).ToArray());
        using var http = new HttpClient(new StubHandler(_ => Json($$"""{"objects":[{"id":"{{Id(1)}}","vector":{{vector}}}]}""")));
        var reader = new WeaviateAdapter(http, "http://localhost:8080", "VennCases");
        Assert.Throws<InvalidDataException>(() => reader.Batches(1).ToArray());
    }

    [Fact]
    public void QuotesOptionAndFilterValuesInGraphQl()
    {
        string? query = null;
        using var http = new HttpClient(new StubHandler(request =>
        {
            using JsonDocument body = JsonDocument.Parse(request.Content!.ReadAsStringAsync().GetAwaiter().GetResult());
            query = body.RootElement.GetProperty("query").GetString();
            return Json("""{"data":{"Get":{"VennCases":[]}}}""");
        }));
        string value = "east\"} ) { injected";
        var adapter = new WeaviateOutcomeAdapter(http, "http://localhost:8080", "VennCases", Tag);
        adapter.Search([[1, 0]], [value], 1, new Dictionary<string, object?> { ["region"] = value });
        Assert.Contains(JsonSerializer.Serialize(value), query);
        Assert.DoesNotContain(value, query);
    }

    private static string Id(int n) => $"00000000-0000-0000-0000-{n:D12}";
    private static HttpResponseMessage Json(string content) => new(HttpStatusCode.OK) { Content = new StringContent(content, Encoding.UTF8, "application/json") };
    private sealed class StubHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        protected override HttpResponseMessage Send(HttpRequestMessage request, CancellationToken cancellationToken) => respond(request);
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) => Task.FromResult(respond(request));
    }
}
