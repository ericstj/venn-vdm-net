using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>HTTP client for the Venn Decisions and outcome batch APIs.</summary>
public sealed class VennClient
{
    private readonly HttpClient _httpClient;
    private readonly string _endpoint;

    /// <summary>Create a client for an HTTP(S) Venn endpoint.</summary>
    /// <remarks>The supplied <see cref="HttpClient"/> remains owned by the caller.</remarks>
    public VennClient(HttpClient httpClient, string endpoint = "http://127.0.0.1:8000")
    {
        ArgumentNullException.ThrowIfNull(httpClient);
        ArgumentException.ThrowIfNullOrWhiteSpace(endpoint);
        if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0)
            throw new ArgumentException("Use an HTTP(S) Venn endpoint without query or fragment.", nameof(endpoint));
        _httpClient = httpClient;
        _endpoint = endpoint.TrimEnd('/');
    }

    /// <summary>Post one state and its named questions to the Decisions API.</summary>
    public Task<JsonObject> DecideAsync(JsonNode? state, JsonObject questions, string model = "venn-1",
        bool experimentalMedia = false, bool returnVector = false, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(questions);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        var request = new JsonObject
        {
            ["model"] = model,
            ["state"] = state?.DeepClone(),
            ["questions"] = questions.DeepClone(),
        };
        var headers = new Dictionary<string, string>(StringComparer.Ordinal);
        if (experimentalMedia) headers.Add("X-Venn-Experimental", "media");
        if (returnVector) headers.Add("X-Venn-Return-Vector", "1");
        return SendAsync("/api/alpha/decisions", request, headers, cancellationToken);
    }

    /// <summary>Post tagged vector states to the outcome batch API.</summary>
    public Task<JsonObject> DecideBatchAsync(JsonArray states, JsonObject questions,
        string representation = "image-thirds-70", IReadOnlyList<double>? epsilon = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(states);
        ArgumentNullException.ThrowIfNull(questions);
        ArgumentException.ThrowIfNullOrWhiteSpace(representation);
        var request = new JsonObject
        {
            ["model"] = "venn-1",
            ["states"] = states.DeepClone(),
            ["questions"] = questions.DeepClone(),
            ["representation"] = representation,
        };
        if (epsilon is not null)
            request["epsilon"] = new JsonArray(epsilon.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());
        return SendAsync("/decide-batch", request, null, cancellationToken);
    }

    /// <summary>Post contiguous uint8 RGB frames to the experimental outcome batch API.</summary>
    public async Task<JsonObject> DecideImageBatchAsync(ReadOnlyMemory<byte> rgb, int count, int height, int width,
        JsonObject questions, string representation = "image-thirds-70", IReadOnlyList<double>? epsilon = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(questions);
        ArgumentException.ThrowIfNullOrWhiteSpace(representation);
        long pixels = (long)height * width;
        if (count is < 1 or > 128 || height < 3 || width < 3 || pixels > 4_000_000 ||
            pixels * count * 3 > 64_000_000 || rgb.Length != pixels * count * 3)
            throw new ArgumentException("Provide 1..128 RGB frames, at most 4M pixels per frame and 64MB per batch.", nameof(rgb));
        var metadata = new JsonObject
        {
            ["model"] = "venn-1",
            ["shape"] = new JsonArray(count, height, width, 3),
            ["questions"] = questions.DeepClone(),
            ["representation"] = representation,
        };
        if (epsilon is not null)
            metadata["epsilon"] = new JsonArray(epsilon.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());
        using var request = new HttpRequestMessage(HttpMethod.Post, _endpoint + "/decide-batch")
        {
            Content = new ByteArrayContent(rgb.ToArray()),
        };
        request.Content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("application/octet-stream");
        request.Headers.Add("X-Venn-Experimental", "media");
        request.Headers.Add("X-Venn-Batch", metadata.ToJsonString());
        return await SendAsync(request, cancellationToken).ConfigureAwait(false);
    }

    private async Task<JsonObject> SendAsync(string path, JsonObject body,
        IReadOnlyDictionary<string, string>? headers, CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, _endpoint + path)
        {
            Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"),
        };
        if (headers is not null)
            foreach ((string name, string value) in headers) request.Headers.Add(name, value);

        return await SendAsync(request, cancellationToken).ConfigureAwait(false);
    }

    private async Task<JsonObject> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        using HttpResponseMessage response = await _httpClient.SendAsync(request, cancellationToken).ConfigureAwait(false);
        string responseBody = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
            throw new HttpRequestException($"Venn HTTP {(int)response.StatusCode}: {responseBody}", null, response.StatusCode);
        try
        {
            return JsonNode.Parse(responseBody)?.AsObject() ?? throw new JsonException("Venn response must be a JSON object.");
        }
        catch (InvalidOperationException error)
        {
            throw new JsonException("Venn response must be a JSON object.", error);
        }
    }
}
