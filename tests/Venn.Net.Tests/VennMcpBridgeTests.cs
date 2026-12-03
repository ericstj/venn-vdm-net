using System.Net;
using System.Text;
using System.Text.Json;
using VennNet;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennMcpBridgeTests
{
    [Fact]
    public async Task NegotiatesListsToolAndForwardsDecisionCalls()
    {
        using var handler = new StubHandler(request =>
        {
            Assert.Equal("http://127.0.0.1:8000/api/alpha/decisions", request.RequestUri!.ToString());
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("{\"answers\":{\"q\":{\"choice\":\"account\"}}}", Encoding.UTF8, "application/json"),
            };
        });
        using var http = new HttpClient(handler);
        var client = new VennClient(http);
        using var input = new StringReader(string.Join('\n',
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-11-25\"}}",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"decide\",\"arguments\":{\"state\":\"ticket\",\"questions\":{\"q\":{\"type\":\"choice\"}}}}}"));
        using var output = new StringWriter();

        await VennMcpBridge.RunAsync(client, input, output);

        string[] lines = output.ToString().Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(3, lines.Length);
        using JsonDocument initialize = JsonDocument.Parse(lines[0]);
        Assert.Equal("2024-11-05", initialize.RootElement.GetProperty("result").GetProperty("protocolVersion").GetString());
        using JsonDocument list = JsonDocument.Parse(lines[1]);
        Assert.Equal("decide", list.RootElement.GetProperty("result").GetProperty("tools")[0].GetProperty("name").GetString());
        using JsonDocument call = JsonDocument.Parse(lines[2]);
        JsonElement result = call.RootElement.GetProperty("result");
        Assert.False(result.GetProperty("isError").GetBoolean());
        Assert.Contains("account", result.GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task EmitsJsonRpcErrorsForMalformedAndUnknownMessages()
    {
        using var handler = new StubHandler(_ => throw new InvalidOperationException("Unexpected HTTP call"));
        using var http = new HttpClient(handler);
        var client = new VennClient(http);
        using var input = new StringReader(string.Join('\n',
            "not json",
            "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"unknown\"}",
            "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"decide\",\"arguments\":{\"questions\":{}}}}"));
        using var output = new StringWriter();

        await VennMcpBridge.RunAsync(client, input, output);

        string[] lines = output.ToString().Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries);
        using JsonDocument parseError = JsonDocument.Parse(lines[0]);
        Assert.Equal(-32700, parseError.RootElement.GetProperty("error").GetProperty("code").GetInt32());
        using JsonDocument methodError = JsonDocument.Parse(lines[1]);
        Assert.Equal(-32601, methodError.RootElement.GetProperty("error").GetProperty("code").GetInt32());
        using JsonDocument paramsError = JsonDocument.Parse(lines[2]);
        Assert.Equal(-32602, paramsError.RootElement.GetProperty("error").GetProperty("code").GetInt32());
    }

    private sealed class StubHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(respond(request));
    }
}
