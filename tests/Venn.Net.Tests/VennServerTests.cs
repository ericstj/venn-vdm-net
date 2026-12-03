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
        }
        finally
        {
            await app.StopAsync();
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
    public void RefusesNonLoopbackBindings()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var api = new VennDecisionsApi(model, (texts, _) => Task.FromResult(texts.Select(VectorFor).ToArray()));
        Assert.Throws<ArgumentException>(() => VennServer.CreateApp(api, "http://0.0.0.0:8000"));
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
