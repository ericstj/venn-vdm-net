using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http.Features;

namespace VennNet.Server;

/// <summary>Creates a loopback-only HTTP host for the text Decisions API.</summary>
public static class VennServer
{
    private const int MaxRequestBytes = 8_000_000;

    /// <summary>Create an ASP.NET Core app exposing health, text decisions and tagged outcome batches.</summary>
    /// <param name="api">The loaded Decisions API translator.</param>
    /// <param name="urls">Optional bind URLs; absent URLs default to loopback on port 8000.</param>
    /// <param name="args">Host arguments, including ASP.NET Core configuration arguments.</param>
    public static WebApplication CreateApp(VennDecisionsApi api, string? urls = null, string[]? args = null)
        => CreateApp(api, urls, args, null);

    /// <summary>Create an HTTP host with a registry of application-owned outcome stores.</summary>
    public static WebApplication CreateApp(VennDecisionsApi api, string? urls, string[]? args, VennOutcomeApi? outcomeApi)
    {
        ArgumentNullException.ThrowIfNull(api);
        WebApplicationBuilder builder = WebApplication.CreateBuilder(new WebApplicationOptions { Args = args ?? [] });
        string bindUrls = urls ?? builder.Configuration["urls"] ?? "http://127.0.0.1:8000";
        ValidateLoopbackUrls(bindUrls);
        builder.WebHost.UseUrls(bindUrls);
        WebApplication app = builder.Build();
        app.Use(async (context, next) =>
        {
            if (!IsLoopbackHost(context.Request.Host.Host))
            {
                await WriteError(context, "request_host", "Only loopback hosts are accepted", 400);
                return;
            }
            if (context.Request.Headers.TryGetValue("Origin", out var originHeader) &&
                !IsSameOrigin(context, originHeader.ToString()))
            {
                await WriteError(context, "request_origin", "Cross-origin requests are not accepted", 403);
                return;
            }
            IHttpMaxRequestBodySizeFeature? bodySize = context.Features.Get<IHttpMaxRequestBodySizeFeature>();
            if (bodySize is { IsReadOnly: false }) bodySize.MaxRequestBodySize = MaxRequestBytes;
            if (context.Request.ContentLength > MaxRequestBytes)
            {
                await WriteError(context, "request_size", "Request exceeds 8MB", 413);
                return;
            }
            await next(context);
        });
        app.MapGet("/health", () => Results.Json(new
        {
            status = "ok",
            revision = VectorTag.Venn1Revision,
            reader_loaded = true,
            reader = "google/embeddinggemma-2",
        }));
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
            try
            {
                JsonObject result = await api.DecideAsync(request, returnVector, context.RequestAborted);
                context.Response.ContentType = "application/json";
                await context.Response.WriteAsync(result.ToJsonString(), context.RequestAborted);
            }
            catch (VennDecisionApiException error)
            {
                await WriteError(context, error.Code, error.Message, error.Status);
            }
        });
        outcomeApi ??= new VennOutcomeApi();
        app.MapPost("/decide-batch", async (HttpContext context) =>
        {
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
