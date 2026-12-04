using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class AzureSearchAdapterTests
{
    private static readonly VectorTag Tag = new("experimental:test", new string('a', 40), "test", 2);

    [Fact]
    public void SearchesWithPrefiltersAndContinuesServerPagedResults()
    {
        var requests = new List<JsonObject>();
        using var http = new HttpClient(new StubHandler(request =>
        {
            Assert.Equal("https://example.test/indexes('cases')/docs/search.post.search?api-version=2024-07-01", request.RequestUri!.ToString());
            requests.Add(JsonNode.Parse(request.Content!.ReadAsStringAsync().GetAwaiter().GetResult())!.AsObject());
            return Json(requests.Count == 1
                ? """{"value":[{"id":"a","outcome":4,"@search.score":0.5}],"@odata.nextLink":"ignored","@search.nextPageParameters":{"top":1,"skip":1}}"""
                : """{"value":[{"id":"b","outcome":2,"@search.score":1}]}""");
        }));
        var adapter = new AzureSearchOutcomeAdapter(http, "https://example.test", "cases", Tag, exhaustive: true);
        var evidence = adapter.Search([[1, 0]], ["a'b"], 2,
            new Dictionary<string, object?> { ["tenant"] = "O'Brien' or true", ["active"] = true, ["missing"] = null, ["rating"] = 1.5 });
        Assert.Equal(new[] { "a", "b" }, evidence["a'b"][0].Select(item => item.Id));
        Assert.Equal(new[] { 1.0, 0.0 }, evidence["a'b"][0].Select(item => item.Distance));
        Assert.Equal("option eq 'a''b' and tenant eq 'O''Brien'' or true' and active eq true and missing eq null and rating eq 1.5", requests[0]["filter"]!.GetValue<string>());
        Assert.Equal("preFilter", requests[0]["vectorFilterMode"]!.GetValue<string>());
        Assert.True(requests[0]["vectorQueries"]![0]!["exhaustive"]!.GetValue<bool>());
        Assert.Equal("embedding", requests[0]["vectorQueries"]![0]!["fields"]!.GetValue<string>());
        Assert.Equal(1, requests[1]["skip"]!.GetValue<int>());
        Assert.Throws<NotSupportedException>(() => adapter.Search([[1, 0]], ["a"], 1, exactMatch: true));
        Assert.Throws<ArgumentException>(() => adapter.Search([[1, 0]], ["a"], 1, new Dictionary<string, object?> { ["bad field"] = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Search([[1, 0]], ["a"], 1001));
    }

    [Theory]
    [InlineData("""{"value":[{"id":"a","outcome":1,"@search.score":0}]}""")]
    [InlineData("""{"value":[{"id":"a","outcome":1,"@search.score":2}]}""")]
    [InlineData("""{"value":[],"@odata.nextLink":"x","@search.nextPageParameters":{}}""")]
    public void RejectsInvalidEvidenceAndContinuation(string body)
    {
        using var http = new HttpClient(new StubHandler(_ => Json(body)));
        var adapter = new AzureSearchOutcomeAdapter(http, "https://example.test", "cases", Tag);
        Assert.Throws<InvalidDataException>(() => adapter.Search([[1, 0]], ["a"], 1));
    }

    [Fact]
    public void StreamsKeysetPagesAndRejectsStalledCursor()
    {
        var requests = new List<JsonObject>();
        float[] vector = Enumerable.Repeat(1f, VectorTag.Text.Dimensions).ToArray();
        using var http = new HttpClient(new StubHandler(request =>
        {
            requests.Add(JsonNode.Parse(request.Content!.ReadAsStringAsync().GetAwaiter().GetResult())!.AsObject());
            object[] rows = requests.Count switch
            {
                1 => [new { id = "a", embedding = vector, outcome = 1 }, new { id = "b", embedding = vector, outcome = 2 }],
                2 => [new { id = "c", embedding = vector, outcome = 3 }],
                _ => [],
            };
            return Json(JsonSerializer.Serialize(new { value = rows }));
        }));
        var adapter = new AzureSearchAdapter(http, "https://example.test", "cases", outcomeField: "outcome");
        VectorBatch[] batches = adapter.Batches(2).ToArray();
        Assert.Equal(new[] { 2, 1 }, batches.Select(batch => batch.Ids.Count));
        Assert.Equal(new[] { "a", "b", "c" }, batches.SelectMany(batch => batch.Ids));
        Assert.Equal(new[] { 1, 2, 3 }, batches.SelectMany(batch => batch.Outcomes).Select(value => Assert.IsType<JsonElement>(value).GetInt32()));
        Assert.Equal("id gt 'b'", requests[1]["filter"]!.GetValue<string>());
        Assert.Equal("id gt 'c'", requests[2]["filter"]!.GetValue<string>());
        Assert.Equal("id asc", requests[0]["orderby"]!.GetValue<string>());
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Batches(0));
        Assert.Throws<ArgumentException>(() => new AzureSearchAdapter(http, "https://example.test", "cases", idField: "id desc"));

        using var stalled = new HttpClient(new StubHandler(_ => Json(JsonSerializer.Serialize(new { value = new[] { new { id = "a", embedding = vector } } }))));
        Assert.Throws<InvalidDataException>(() => new AzureSearchAdapter(stalled, "https://example.test", "cases").Batches().ToArray());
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
