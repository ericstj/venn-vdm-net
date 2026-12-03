using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class VennClientTests
{
    [Fact]
    public async Task DecisionsRequestPreservesEndpointPayloadAndOptInHeaders()
    {
        using var handler = new CaptureHandler(request => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent("{\"answers\":{}}", Encoding.UTF8, "application/json"),
        });
        using var httpClient = new HttpClient(handler);
        var client = new VennClient(httpClient, "https://venn.example/prefix/");
        JsonNode state = JsonNode.Parse("{\"text\":\"hello\"}")!;
        JsonObject questions = new() { ["route"] = new JsonObject { ["type"] = "Choice" } };

        JsonObject result = await client.DecideAsync(state, questions,
            experimentalMedia: true, returnVector: true);

        Assert.IsType<JsonObject>(result["answers"]);
        Assert.Equal(HttpMethod.Post, handler.Request!.Method);
        Assert.Equal("https://venn.example/prefix/api/alpha/decisions", handler.Request.RequestUri!.ToString());
        Assert.Equal("media", handler.Request.Headers.GetValues("X-Venn-Experimental").Single());
        Assert.Equal("1", handler.Request.Headers.GetValues("X-Venn-Return-Vector").Single());
        JsonObject sent = JsonNode.Parse(handler.Body!)!.AsObject();
        Assert.True(JsonNode.DeepEquals(state, sent["state"]));
        Assert.True(JsonNode.DeepEquals(questions, sent["questions"]));
        Assert.Equal("venn-1", sent["model"]!.GetValue<string>());
    }

    [Fact]
    public async Task BatchRequestCarriesRepresentationAndPropensities()
    {
        using var handler = new CaptureHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent("{}", Encoding.UTF8, "application/json"),
        });
        using var httpClient = new HttpClient(handler);
        var client = new VennClient(httpClient);
        JsonArray states = JsonNode.Parse("[{\"vector\":[1],\"tag\":{}}]")!.AsArray();
        JsonObject questions = new() { ["q"] = new JsonObject { ["type"] = "nearest_outcome" } };

        await client.DecideBatchAsync(states, questions, "test-image", [0.0]);

        Assert.Equal("http://127.0.0.1:8000/decide-batch", handler.Request!.RequestUri!.ToString());
        JsonObject sent = JsonNode.Parse(handler.Body!)!.AsObject();
        Assert.Equal("test-image", sent["representation"]!.GetValue<string>());
        Assert.Equal(0.0, sent["epsilon"]![0]!.GetValue<double>());
        Assert.True(JsonNode.DeepEquals(states, sent["states"]));
    }

    [Fact]
    public async Task HttpErrorsRetainStatusAndServerBody()
    {
        using var handler = new CaptureHandler(_ => new HttpResponseMessage(HttpStatusCode.BadRequest)
        {
            Content = new StringContent("invalid state"),
        });
        using var httpClient = new HttpClient(handler);
        var client = new VennClient(httpClient);

        HttpRequestException error = await Assert.ThrowsAsync<HttpRequestException>(() =>
            client.DecideAsync(null, new JsonObject()));

        Assert.Equal(HttpStatusCode.BadRequest, error.StatusCode);
        Assert.Contains("Venn HTTP 400: invalid state", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("file:///tmp/venn")]
    [InlineData("https://venn.example/?token=x")]
    [InlineData("https://user@venn.example")]
    public void RejectsNonHttpOrAmbiguousEndpoints(string endpoint)
    {
        using var httpClient = new HttpClient();
        Assert.Throws<ArgumentException>(() => new VennClient(httpClient, endpoint));
    }

    private sealed class CaptureHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        public HttpRequestMessage? Request { get; private set; }
        public string? Body { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Request = request;
            Body = await request.Content!.ReadAsStringAsync(cancellationToken);
            return respond(request);
        }
    }
}
