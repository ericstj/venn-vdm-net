using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.FileProviders;

namespace VennNet.Server;

/// <summary>Creates an HTTP host bound to loopback for the Decisions API.</summary>
public static class VennServer
{
    private const int MaxRequestBytes = 8_000_000;
    private const int MaxImageBatchBytes = 64_000_000;

    /// <summary>Create an ASP.NET Core app exposing health, text decisions and tagged outcome batches.</summary>
    /// <param name="api">The loaded Decisions API translator.</param>
    /// <param name="urls">Optional bind URLs; absent URLs default to loopback on port 8000.</param>
    /// <param name="args">Host arguments, including ASP.NET Core configuration arguments.</param>
    public static WebApplication CreateApp(VennDecisionsApi api, string? urls = null, string[]? args = null)
        => CreateApp(api, urls, args, null);

    /// <summary>Create an HTTP host with a registry of application-owned outcome stores.</summary>
    public static WebApplication CreateApp(VennDecisionsApi api, string? urls, string[]? args, VennOutcomeApi? outcomeApi)
        => CreateApp(api, urls, args, outcomeApi, null);

    /// <summary>Create an HTTP host with outcome stores and an optional RGB batch encoder.</summary>
    public static WebApplication CreateApp(VennDecisionsApi api, string? urls, string[]? args, VennOutcomeApi? outcomeApi,
        Func<ReadOnlyMemory<byte>, int, int, int, ImageRepresentation, float[][]>? encodeImages)
        => CreateApp(api, urls, args, outcomeApi, encodeImages, null);

    /// <summary>Create an HTTP host with an optional directory of persisted families.</summary>
    public static WebApplication CreateApp(VennDecisionsApi api, string? urls, string[]? args, VennOutcomeApi? outcomeApi,
        Func<ReadOnlyMemory<byte>, int, int, int, ImageRepresentation, float[][]>? encodeImages, string? familyDirectory)
        => CreateApp(api, urls, args, outcomeApi, encodeImages, familyDirectory, null);

    /// <summary>Create an HTTP host that accepts requests only for the supplied exact hostnames.</summary>
    /// <param name="api">The loaded Decisions API translator.</param>
    /// <param name="allowedHosts">Exact hostnames or IP literals; wildcards and empty lists are rejected.</param>
    /// <param name="urls">Optional loopback bind URLs; absent URLs default to loopback on port 8000.</param>
    /// <param name="args">Host arguments, including ASP.NET Core configuration arguments.</param>
    /// <param name="outcomeApi">Optional registry of application-owned outcome stores.</param>
    /// <param name="encodeImages">Optional RGB batch encoder.</param>
    /// <param name="familyDirectory">Optional directory of persisted families.</param>
    public static WebApplication CreateAppWithAllowedHosts(VennDecisionsApi api, IReadOnlyCollection<string> allowedHosts,
        string? urls = null, string[]? args = null, VennOutcomeApi? outcomeApi = null,
        Func<ReadOnlyMemory<byte>, int, int, int, ImageRepresentation, float[][]>? encodeImages = null,
        string? familyDirectory = null)
    {
        ArgumentNullException.ThrowIfNull(allowedHosts);
        return CreateApp(api, urls, args, outcomeApi, encodeImages, familyDirectory, null, null, allowedHosts);
    }

    internal static WebApplication CreateApp(VennDecisionsApi api, string? urls, string[]? args, VennOutcomeApi? outcomeApi,
        Func<ReadOnlyMemory<byte>, int, int, int, ImageRepresentation, float[][]>? encodeImages, string? familyDirectory,
        string? siteDirectory, Func<string>? readerState = null, IEnumerable<string>? allowedHosts = null)
    {
        ArgumentNullException.ThrowIfNull(api);
        HashSet<string>? allowedHostSet = CreateAllowedHostSet(allowedHosts);
        WebApplicationBuilder builder = WebApplication.CreateBuilder(new WebApplicationOptions { Args = args ?? [] });
        string bindUrls = urls ?? builder.Configuration["urls"] ?? "http://127.0.0.1:8000";
        ValidateLoopbackUrls(bindUrls);
        builder.WebHost.UseUrls(bindUrls);
        WebApplication app = builder.Build();
        var families = new VennFamilyService(familyDirectory ?? Path.Combine(
            Environment.GetEnvironmentVariable("VENN_NET_HOME") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Venn.Net"), "families"));
        var indexService = new VennIndexService(api, families);
        outcomeApi ??= new VennOutcomeApi();
        app.Use(async (context, next) =>
        {
            bool hostAllowed = allowedHostSet is null
                ? IsLoopbackHost(context.Request.Host.Host)
                : allowedHostSet.Contains(context.Request.Host.Host);
            if (!hostAllowed)
            {
                await WriteError(context, "request_host", "The request host is not allowed", 400);
                return;
            }
            if (context.Request.Headers.TryGetValue("Origin", out var originHeader) &&
                !IsSameOrigin(context, originHeader.ToString()))
            {
                await WriteError(context, "request_origin", "Cross-origin requests are not accepted", 403);
                return;
            }
            bool imageBatch = context.Request.Path == "/decide-batch" &&
                string.Equals(context.Request.ContentType?.Split(';')[0].Trim(), "application/octet-stream", StringComparison.OrdinalIgnoreCase);
            int limit = imageBatch ? MaxImageBatchBytes : MaxRequestBytes;
            IHttpMaxRequestBodySizeFeature? bodySize = context.Features.Get<IHttpMaxRequestBodySizeFeature>();
            if (bodySize is { IsReadOnly: false }) bodySize.MaxRequestBodySize = limit;
            if (context.Request.ContentLength > limit)
            {
                await WriteError(context, "request_size", imageBatch ? "Batch exceeds 64 MB" : "Request exceeds 8MB", 413);
                return;
            }
            await next(context);
        });
        if (siteDirectory is not null)
        {
            var files = new PhysicalFileProvider(Path.GetFullPath(siteDirectory));
            app.Lifetime.ApplicationStopped.Register(files.Dispose);
            app.UseFileServer(new FileServerOptions { FileProvider = files, RequestPath = "/guide" });
        }
        app.MapGet("/health", () =>
        {
            string? state = readerState?.Invoke();
            return Results.Json(new
            {
                status = "ok",
                revision = VectorTag.Venn1Revision,
                reader_loaded = state is null or "ready",
                reader = state ?? "google/embeddinggemma-2",
            });
        });
        app.MapGet("/playground", (HttpContext context) =>
        {
            context.Response.Headers["Referrer-Policy"] = "no-referrer";
            context.Response.Headers["X-Content-Type-Options"] = "nosniff";
            return Results.Stream(typeof(VennServer).Assembly.GetManifestResourceStream("Venn.Playground.html")!,
                "text/html; charset=utf-8");
        });
        app.MapPut("/families/{family}", async (HttpContext context, string family) =>
        {
            JsonObject? request = await ReadObject(context);
            if (request is null) return;
            try
            {
                JsonObject report = await VennFamilyRegistration.RegisterAsync(family, request, api, indexService, context.RequestAborted);
                await context.Response.WriteAsJsonAsync(report, context.RequestAborted);
            }
            catch (VennDecisionApiException error) { await WriteError(context, error.Code, error.Message, error.Status); }
        });
        app.MapDelete("/families/{family}", async (HttpContext context, string family) =>
        {
            try
            {
                families.Delete(family);
                await context.Response.WriteAsJsonAsync(new { deleted = true }, context.RequestAborted);
            }
            catch (VennDecisionApiException error) { await WriteError(context, error.Code, error.Message, error.Status); }
        });
        app.MapPost("/api/alpha/decisions", async (HttpContext context) =>
        {
            if (!string.Equals(context.Request.ContentType?.Split(';')[0].Trim(), "application/json", StringComparison.OrdinalIgnoreCase))
            {
                await WriteError(context, "request_content_type", "Use application/json", 415);
                return;
            }
            JsonNode? body;
            try
            {
                body = await JsonNode.ParseAsync(context.Request.Body, cancellationToken: context.RequestAborted);
            }
            catch (JsonException)
            {
                await WriteError(context, "request_json", "Invalid JSON", 400);
                return;
            }
            catch (BadHttpRequestException error) when (error.StatusCode == StatusCodes.Status413PayloadTooLarge)
            {
                await WriteError(context, "request_size", "Request exceeds 8MB", 413);
                return;
            }
            if (body is not JsonObject request)
            {
                await WriteError(context, "decision_request", "Provide a JSON object request", 400);
                return;
            }
            bool returnVector = context.Request.Headers.TryGetValue("X-Venn-Return-Vector", out var header) &&
                (header.ToString() == "1" || string.Equals(header.ToString(), "true", StringComparison.OrdinalIgnoreCase));
            bool allowExperimentalMedia = context.Request.Headers.TryGetValue("X-Venn-Experimental", out var mediaHeader) &&
                mediaHeader.ToString().Split(',').Any(value => string.Equals(value.Trim(), "media", StringComparison.OrdinalIgnoreCase));
            try
            {
                JsonObject result = await api.DecideWithIndexesAsync(request, returnVector, indexService, outcomeApi, families,
                    context.RequestAborted, allowExperimentalMedia);
                context.Response.ContentType = "application/json";
                await context.Response.WriteAsync(result.ToJsonString(), context.RequestAborted);
            }
            catch (VennDecisionApiException error)
            {
                await WriteError(context, error.Code, error.Message, error.Status);
            }
        });
        if (api.Calibrations is { } calibrations)
        {
            app.MapPut("/calibrations/{family}", (HttpContext context, string family) => Calibrate(context, calibrations, family));
            app.MapDelete("/calibrations/{family}", async (HttpContext context, string family) =>
            {
                string kind = context.Request.Query.TryGetValue("type", out var value) ? value.ToString() : "Choice";
                if (string.IsNullOrWhiteSpace(family) || string.IsNullOrWhiteSpace(kind))
                {
                    await WriteError(context, "calibration_labels", "Family and type must not be empty", 400);
                    return;
                }
                calibrations.Delete(family, kind);
                await context.Response.WriteAsJsonAsync(new { deleted = true }, context.RequestAborted);
            });
        }
        app.MapPost("/indexes", async (HttpContext context) =>
        {
            JsonObject? request = await ReadObject(context);
            if (request is null) return;
            try { await context.Response.WriteAsJsonAsync(new { index_ref = indexService.RegisterIndex(request) }, context.RequestAborted); }
            catch (VennDecisionApiException error) { await WriteError(context, error.Code, error.Message, error.Status); }
        });
        app.MapDelete("/indexes/{handle}", async (HttpContext context, string handle) =>
        {
            try
            {
                indexService.DeleteIndex(handle);
                await context.Response.WriteAsJsonAsync(new { deleted = true }, context.RequestAborted);
            }
            catch (VennDecisionApiException error) { await WriteError(context, error.Code, error.Message, error.Status); }
        });
        app.MapPost("/questions/{name}", async (HttpContext context, string name) =>
        {
            JsonObject? request = await ReadObject(context);
            if (request is null) return;
            try
            {
                string reference = await indexService.RegisterQuestionAsync(request, context.RequestAborted);
                await context.Response.WriteAsJsonAsync(new { question_ref = reference }, context.RequestAborted);
            }
            catch (VennDecisionApiException error) { await WriteError(context, error.Code, error.Message, error.Status); }
        });
        app.MapPost("/index-apply/{handle}", async (HttpContext context, string handle) =>
        {
            JsonObject? request = await ReadObject(context);
            if (request is null) return;
            VennIndexService.StreamRequest stream;
            try { stream = await indexService.PrepareStreamAsync(handle, request, context.RequestAborted); }
            catch (VennDecisionApiException error)
            {
                await WriteError(context, error.Code, error.Message, error.Status);
                return;
            }
            context.Response.ContentType = "application/x-ndjson";
            for (int offset = 0; offset < stream.Count; offset += Math.Min(stream.BatchSize, stream.Count - offset))
            {
                context.RequestAborted.ThrowIfCancellationRequested();
                int count = Math.Min(stream.BatchSize, stream.Count - offset);
                string line = await Task.Run(() => stream.EncodeBatch(offset, count), context.RequestAborted);
                await context.Response.WriteAsync(line, context.RequestAborted);
                await context.Response.Body.FlushAsync(context.RequestAborted);
            }
        });
        app.MapPost("/decide-batch", async (HttpContext context) =>
        {
            if (string.Equals(context.Request.ContentType?.Split(';')[0].Trim(), "application/octet-stream", StringComparison.OrdinalIgnoreCase))
            {
                try { await DecideImageBatch(context, outcomeApi, encodeImages); }
                catch (VennDecisionApiException error) { await WriteError(context, error.Code, error.Message, error.Status); }
                return;
            }
            if (!string.Equals(context.Request.ContentType?.Split(';')[0].Trim(), "application/json", StringComparison.OrdinalIgnoreCase))
            {
                await WriteError(context, "request_content_type", "Use application/json for tagged vectors", 415);
                return;
            }
            JsonNode? body;
            try
            {
                body = await JsonNode.ParseAsync(context.Request.Body, cancellationToken: context.RequestAborted);
            }
            catch (JsonException)
            {
                await WriteError(context, "request_json", "Invalid JSON", 400);
                return;
            }
            catch (BadHttpRequestException error) when (error.StatusCode == StatusCodes.Status413PayloadTooLarge)
            {
                await WriteError(context, "request_size", "Request exceeds 8MB", 413);
                return;
            }
            if (body is not JsonObject request)
            {
                await WriteError(context, "outcome_request", "Provide states and questions", 400);
                return;
            }
            try
            {
                JsonObject result = outcomeApi.DecideBatch(request);
                context.Response.ContentType = "application/json";
                await context.Response.WriteAsync(result.ToJsonString(), context.RequestAborted);
            }
            catch (VennOutcomeApiException error)
            {
                await WriteError(context, error.Code, error.Message, 400);
            }
        });
        return app;
    }

    private static async Task<JsonObject?> ReadObject(HttpContext context)
    {
        try
        {
            if (await JsonNode.ParseAsync(context.Request.Body, cancellationToken: context.RequestAborted) is JsonObject request)
                return request;
            await WriteError(context, "request_shape", "Provide a JSON object request", 400);
        }
        catch (JsonException) { await WriteError(context, "request_json", "Invalid JSON", 400); }
        catch (BadHttpRequestException error) when (error.StatusCode == StatusCodes.Status413PayloadTooLarge)
        { await WriteError(context, "request_size", "Request exceeds 8MB", 413); }
        return null;
    }

    private static async Task Calibrate(HttpContext context, CalibrationRegistry registry, string family)
    {
        JsonObject? request;
        try
        {
            request = await JsonNode.ParseAsync(context.Request.Body, cancellationToken: context.RequestAborted) as JsonObject;
        }
        catch (JsonException)
        {
            await WriteError(context, "request_json", "Invalid JSON", 400);
            return;
        }
        catch (BadHttpRequestException error) when (error.StatusCode == StatusCodes.Status413PayloadTooLarge)
        {
            await WriteError(context, "request_size", "Request exceeds 8MB", 413);
            return;
        }
        if (request is null || !request.ContainsKey("logits") || !request.ContainsKey("targets"))
        {
            await WriteError(context, "calibration_fields", "Provide logits and targets", 400);
            return;
        }
        if (request["logits"] is not JsonArray logits || request["targets"] is not JsonArray targets ||
            logits.Count is < 200 or > 10000 || targets.Count != logits.Count)
        {
            await WriteError(context, "calibration_size", "Register 200..10000 labeled logits", 400);
            return;
        }
        try
        {
            string kind = request["type"] is null ? "Choice" : request["type"]!.GetValue<string>();
            float[][] values = logits.Deserialize<float[][]>()!;
            double[] labels = targets.Deserialize<double[]>()!;
            if (labels.Any(value => !double.IsFinite(value) || value != Math.Truncate(value) || value < 0 || value > int.MaxValue))
                throw new ArgumentException("Invalid calibration labels or logits");
            double temperature = registry.Fit(family, values, labels.Select(value => (int)value).ToArray(), kind);
            await context.Response.WriteAsJsonAsync(new { temperature }, context.RequestAborted);
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException or ArgumentException)
        {
            await WriteError(context, "calibration_labels", "Invalid calibration labels or logits", 400);
        }
    }

    private static async Task DecideImageBatch(HttpContext context, VennOutcomeApi api,
        Func<ReadOnlyMemory<byte>, int, int, int, ImageRepresentation, float[][]>? encodeImages)
    {
        if (context.Request.Headers["X-Venn-Experimental"].ToString() != "media")
        {
            await WriteError(context, "experimental_media", "Set X-Venn-Experimental: media to opt in", 400);
            return;
        }
        JsonObject metadata;
        try
        {
            metadata = JsonNode.Parse(context.Request.Headers["X-Venn-Batch"].ToString()) as JsonObject
                ?? throw new JsonException();
        }
        catch (JsonException)
        {
            await WriteError(context, "outcome_request", "Invalid batch metadata", 400);
            return;
        }
        if (metadata.ContainsKey("model") && (metadata["model"] is not JsonValue model ||
            !model.TryGetValue(out string? modelName) || modelName != "venn-1"))
        {
            await WriteError(context, "decision_model", "Use venn-1", 400);
            return;
        }
        if (metadata["shape"] is not JsonArray shape || shape.Count != 4 ||
            !TryPositiveInteger(shape[0], out int count) || !TryPositiveInteger(shape[1], out int height) ||
            !TryPositiveInteger(shape[2], out int width) || !TryPositiveInteger(shape[3], out int channels) ||
            count > 128 || height < 3 || width < 3 || channels != 3 || (long)height * width > 4_000_000 ||
            (long)height * width * count * 3 > MaxImageBatchBytes)
        {
            await WriteError(context, "outcome_request", "Invalid uint8 RGB batch shape", 400);
            return;
        }
        string? representation = metadata.ContainsKey("representation") && metadata["representation"] is JsonValue json &&
            json.TryGetValue(out string? value) ? value : metadata.ContainsKey("representation") ? null : "image-thirds-70";
        ImageRepresentation imageRepresentation = representation switch
        {
            "image-70" => ImageRepresentation.Image70,
            "image-280" => ImageRepresentation.Image280,
            "image-thirds-70" => ImageRepresentation.Thirds70,
            _ => (ImageRepresentation)(-1),
        };
        if ((int)imageRepresentation < 0)
        {
            await WriteError(context, "outcome_request", "Unknown image representation", 400);
            return;
        }
        if (encodeImages is null)
        {
            await WriteError(context, "outcome_request", "No image reader is configured", 400);
            return;
        }
        int length = checked(count * height * width * 3);
        var bytes = new byte[length];
        try
        {
            int offset = 0;
            while (offset < bytes.Length)
            {
                int read = await context.Request.Body.ReadAsync(bytes.AsMemory(offset), context.RequestAborted);
                if (read == 0) break;
                offset += read;
            }
            if (offset != length || await context.Request.Body.ReadAsync(new byte[1], context.RequestAborted) != 0)
            {
                await WriteError(context, "outcome_request", "Body length must match the uint8 shape", 400);
                return;
            }
        }
        catch (BadHttpRequestException error) when (error.StatusCode == StatusCodes.Status413PayloadTooLarge)
        {
            await WriteError(context, "request_size", "Batch exceeds 64 MB", 413);
            return;
        }
        float[][] vectors = encodeImages(bytes, count, height, width, imageRepresentation);
        if (vectors is null || vectors.Length != count || vectors.Any(vector => vector is null))
            throw new InvalidDataException("The image encoder returned an invalid batch.");
        VectorTag tag = EmbeddingGemmaImageReader.Tag(imageRepresentation);
        var states = new JsonArray();
        foreach (float[] vector in vectors)
            states.Add(new JsonObject
            {
                ["vector"] = new JsonArray(vector.Select(item => (JsonNode?)JsonValue.Create(item)).ToArray()),
                ["tag"] = tag.ToJsonObject(),
            });
        metadata["states"] = states;
        try
        {
            JsonObject response = api.DecideBatch(metadata);
            context.Response.ContentType = "application/json";
            await context.Response.WriteAsync(response.ToJsonString(), context.RequestAborted);
        }
        catch (VennOutcomeApiException error)
        {
            await WriteError(context, error.Code, error.Message, 400);
        }
    }

    private static bool TryPositiveInteger(JsonNode? node, out int value)
    {
        if (node is JsonValue json && json.TryGetValue(out value) && value > 0) return true;
        value = 0;
        return false;
    }

    private static void ValidateLoopbackUrls(string urls)
    {
        string[] addresses = urls.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (addresses.Length == 0 || addresses.Any(address => !Uri.TryCreate(address, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) || !IsLoopbackHost(uri.DnsSafeHost)))
            throw new ArgumentException("The Venn server can bind only to HTTP(S) loopback addresses.", nameof(urls));
    }

    private static bool IsLoopbackHost(string host)
        => string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase) ||
           IPAddress.TryParse(host, out IPAddress? address) && IPAddress.IsLoopback(address);

    internal static string[]? ValidateAllowedHosts(IEnumerable<string>? allowedHosts)
    {
        if (allowedHosts is null) return null;
        string[] hosts = allowedHosts.ToArray();
        if (hosts.Length == 0 || hosts.Any(host =>
            string.IsNullOrWhiteSpace(host) || host.Any(character => char.IsControl(character) || char.IsWhiteSpace(character)) ||
            host.Contains('*') || Uri.CheckHostName(host) == UriHostNameType.Unknown))
            throw new ArgumentException("Provide explicit valid hostnames without wildcards.", nameof(allowedHosts));
        return hosts;
    }

    private static HashSet<string>? CreateAllowedHostSet(IEnumerable<string>? allowedHosts)
    {
        string[]? hosts = ValidateAllowedHosts(allowedHosts);
        return hosts is null ? null : new HashSet<string>(hosts, StringComparer.OrdinalIgnoreCase);
    }

    private static bool IsSameOrigin(HttpContext context, string value)
    {
        if (!Uri.TryCreate(value, UriKind.Absolute, out Uri? origin)) return false;
        HttpRequest request = context.Request;
        int requestPort = request.Host.Port ?? (request.IsHttps ? 443 : 80);
        int originPort = origin.IsDefaultPort ? (origin.Scheme == Uri.UriSchemeHttps ? 443 : 80) : origin.Port;
        return string.Equals(origin.Scheme, request.Scheme, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(origin.DnsSafeHost, request.Host.Host, StringComparison.OrdinalIgnoreCase) &&
            originPort == requestPort;
    }

    private static async Task WriteError(HttpContext context, string code, string message, int status)
    {
        context.Response.StatusCode = status;
        context.Response.ContentType = "application/json";
        await context.Response.WriteAsync(new JsonObject
        {
            ["error"] = new JsonObject { ["code"] = code, ["message"] = message },
        }.ToJsonString(), context.RequestAborted);
    }
}
