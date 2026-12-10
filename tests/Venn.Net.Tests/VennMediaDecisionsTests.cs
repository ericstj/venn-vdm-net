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

public class VennMediaDecisionsTests
{
    [Fact]
    public async Task StandardDecisionsAcceptSingleAndBatchImagesOnlyWithExperimentalHeader()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var imageBatches = new List<int>();
        var api = new VennDecisionsApi(model,
            (texts, _) => Task.FromResult(texts.Select(_ => UnitVector()).ToArray()),
            null, null,
            (images, _) =>
            {
                imageBatches.Add(images.Count);
                return Task.FromResult(images.Select(_ => UnitVector()).ToArray());
            });
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            var client = new VennClient(http, address);
            string payload = Convert.ToBase64String([1, 2, 3]);
            var questions = new JsonObject
            {
                ["route"] = new JsonObject
                {
                    ["type"] = "choice",
                    ["instructions"] = "Choose a route",
                    ["criteria"] = new JsonObject { ["a"] = "Route A", ["b"] = "Route B" },
                },
            };
            using HttpResponseMessage denied = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { image = payload },
                questions,
            });
            Assert.Equal(HttpStatusCode.BadRequest, denied.StatusCode);
            Assert.Empty(imageBatches);

            JsonObject single = await client.DecideAsync(new JsonObject { ["image"] = payload }, questions,
                experimentalMedia: true, returnVector: true);
            Assert.True(single["venn"]!["experimental_media"]!.GetValue<bool>());
            Assert.Equal("image-default", single["venn"]!["vector_tag"]!["representation"]!.GetValue<string>());
            Assert.Equal(768, single["venn"]!["vector"]!.AsArray().Count);
            Assert.Equal([1], imageBatches);

            JsonObject batch = await client.DecideAsync(new JsonObject { ["images"] = new JsonArray(payload, payload) },
                new JsonObject { ["outliers"] = new JsonObject { ["type"] = "set_membership" } },
                experimentalMedia: true);
            Assert.Equal("set_membership", batch["answers"]!["outliers"]!["type"]!.GetValue<string>());
            Assert.Equal([1, 2], imageBatches);
        }
        finally { await app.StopAsync(); }
    }

    [Fact]
    public async Task StandardDecisionsAcceptSingleAndBatchAudioOnlyWithExperimentalHeader()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        var audioBatches = new List<int>();
        var api = new VennDecisionsApi(model,
            (texts, _) => Task.FromResult(texts.Select(_ => UnitVector()).ToArray()),
            null, null, null,
            (audios, _) =>
            {
                audioBatches.Add(audios.Count);
                return Task.FromResult(audios.Select(_ => UnitVector()).ToArray());
            });
        await using WebApplication app = VennServer.CreateApp(api, "http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            var client = new VennClient(http, address);
            string payload = Convert.ToBase64String([1, 2, 3]);
            var questions = new JsonObject
            {
                ["route"] = new JsonObject
                {
                    ["type"] = "choice",
                    ["instructions"] = "Choose a route",
                    ["criteria"] = new JsonObject { ["a"] = "Route A", ["b"] = "Route B" },
                },
            };
            using HttpResponseMessage denied = await http.PostAsJsonAsync("/api/alpha/decisions", new
            {
                model = "venn-1",
                state = new { audio = payload },
                questions,
            });
            Assert.Equal(HttpStatusCode.BadRequest, denied.StatusCode);
            Assert.Empty(audioBatches);

            JsonObject single = await client.DecideAsync(new JsonObject { ["audio"] = payload }, questions,
                experimentalMedia: true, returnVector: true);
            Assert.True(single["venn"]!["experimental_media"]!.GetValue<bool>());
            Assert.Equal("audio-default", single["venn"]!["vector_tag"]!["representation"]!.GetValue<string>());
            Assert.Equal(768, single["venn"]!["vector"]!.AsArray().Count);
            Assert.Equal([1], audioBatches);

            JsonObject batch = await client.DecideAsync(new JsonObject { ["audios"] = new JsonArray(payload, payload) },
                new JsonObject { ["outliers"] = new JsonObject { ["type"] = "set_membership" } },
                experimentalMedia: true);
            Assert.Equal("set_membership", batch["answers"]!["outliers"]!["type"]!.GetValue<string>());
            Assert.Equal([1, 2], audioBatches);
        }
        finally { await app.StopAsync(); }
    }

    private static float[] UnitVector()
    {
        var vector = new float[VennModel.Dimensions];
        vector[0] = 1;
        return vector;
    }
}
