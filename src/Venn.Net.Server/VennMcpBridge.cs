using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet.Server;

/// <summary>Minimal MCP stdio bridge exposing the Venn Decisions endpoint as one tool.</summary>
public static class VennMcpBridge
{
    private const string ProtocolVersion = "2024-11-05";

    /// <summary>Process newline-delimited MCP JSON-RPC messages until EOF or cancellation.</summary>
    public static async Task RunAsync(VennClient client, TextReader input, TextWriter output,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(client);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        while (await input.ReadLineAsync(cancellationToken).ConfigureAwait(false) is { } line)
        {
            JsonDocument document;
            try
            {
                document = JsonDocument.Parse(line);
            }
            catch (JsonException)
            {
                await WriteError(output, null, -32700, "Parse error", cancellationToken).ConfigureAwait(false);
                continue;
            }
            using (document)
            {
                JsonElement root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("jsonrpc", out JsonElement jsonRpc) ||
                    jsonRpc.ValueKind != JsonValueKind.String || jsonRpc.GetString() != "2.0" ||
                    !root.TryGetProperty("method", out JsonElement methodValue) ||
                    methodValue.ValueKind != JsonValueKind.String)
                {
                    await WriteError(output, null, -32600, "Invalid request", cancellationToken).ConfigureAwait(false);
                    continue;
                }
                bool hasId = root.TryGetProperty("id", out JsonElement requestId);
                if (!hasId) continue;
                JsonElement id = requestId.Clone();
                string method = methodValue.GetString()!;
                switch (method)
                {
                    case "initialize":
                        await Write(output, new
                        {
                            jsonrpc = "2.0",
                            id,
                            result = new
                            {
                                protocolVersion = ProtocolVersion,
                                capabilities = new { tools = new { } },
                                serverInfo = new { name = "Venn", version = Version },
                            },
                        }, cancellationToken).ConfigureAwait(false);
                        break;
                    case "ping":
                        await Write(output, new { jsonrpc = "2.0", id, result = new { } }, cancellationToken).ConfigureAwait(false);
                        break;
                    case "tools/list":
                        await Write(output, new
                        {
                            jsonrpc = "2.0",
                            id,
                            result = new { tools = new[] { ToolSchema() } },
                        }, cancellationToken).ConfigureAwait(false);
                        break;
                    case "tools/call":
                        await CallTool(client, root, id, output, cancellationToken).ConfigureAwait(false);
                        break;
                    default:
                        await WriteError(output, id, -32601, "Method not found", cancellationToken).ConfigureAwait(false);
                        break;
                }
            }
        }
    }

    private static async Task CallTool(VennClient client, JsonElement root, JsonElement id,
        TextWriter output, CancellationToken cancellationToken)
    {
        if (!root.TryGetProperty("params", out JsonElement parameters) || parameters.ValueKind != JsonValueKind.Object ||
            !parameters.TryGetProperty("name", out JsonElement toolName) || toolName.ValueKind != JsonValueKind.String || toolName.GetString() != "decide" ||
            !parameters.TryGetProperty("arguments", out JsonElement arguments) || arguments.ValueKind != JsonValueKind.Object)
        {
            await WriteError(output, id, -32602, "Expected the decide tool and an arguments object", cancellationToken).ConfigureAwait(false);
            return;
        }
        if (!arguments.TryGetProperty("state", out JsonElement stateElement) ||
            stateElement.ValueKind is not (JsonValueKind.String or JsonValueKind.Object or JsonValueKind.Array))
        {
            await WriteError(output, id, -32602, "The decide tool requires text, object or array state", cancellationToken).ConfigureAwait(false);
            return;
        }
        if (!arguments.TryGetProperty("questions", out JsonElement questionsElement) || questionsElement.ValueKind != JsonValueKind.Object)
        {
            await WriteError(output, id, -32602, "The decide tool requires a questions object", cancellationToken).ConfigureAwait(false);
            return;
        }
        JsonNode? state = JsonNode.Parse(stateElement.GetRawText());
        JsonObject questions = JsonNode.Parse(questionsElement.GetRawText())!.AsObject();
        string model = "venn-1";
        if (arguments.TryGetProperty("model", out JsonElement modelElement))
        {
            if (modelElement.ValueKind != JsonValueKind.String)
            {
                await WriteError(output, id, -32602, "The model must be a string", cancellationToken).ConfigureAwait(false);
                return;
            }
            model = modelElement.GetString()!;
        }
        try
        {
            JsonObject response = await client.DecideAsync(state, questions, model, cancellationToken: cancellationToken)
                .ConfigureAwait(false);
            await Write(output, new
            {
                jsonrpc = "2.0",
                id,
                result = new
                {
                    content = new[] { new { type = "text", text = response.ToJsonString() } },
                    isError = false,
                },
            }, cancellationToken).ConfigureAwait(false);
        }
        catch (HttpRequestException error)
        {
            await WriteToolError(output, id, error.Message, cancellationToken).ConfigureAwait(false);
        }
        catch (ArgumentException error)
        {
            await WriteToolError(output, id, error.Message, cancellationToken).ConfigureAwait(false);
        }
        catch (JsonException error)
        {
            await WriteToolError(output, id, error.Message, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException error) when (!cancellationToken.IsCancellationRequested)
        {
            await WriteToolError(output, id, error.Message, cancellationToken).ConfigureAwait(false);
        }
    }

    private static object ToolSchema() => new
    {
        name = "decide",
        description = "Ask standard text Choice, Score or Noul questions of a running Venn server.",
        inputSchema = new
        {
            type = "object",
            properties = new
            {
                state = new { type = new[] { "string", "object", "array" }, description = "Text or a tagged Venn vector state." },
                questions = new { type = "object", description = "Named Choice, Score or Noul questions." },
                model = new { type = "string", @default = "venn-1" },
            },
            required = new[] { "state", "questions" },
        },
    };

    private static string Version => typeof(VennMcpBridge).Assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
        .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion ?? "unknown";

    private static async Task WriteToolError(TextWriter output, JsonElement id, string message,
        CancellationToken cancellationToken)
        => await Write(output, new
        {
            jsonrpc = "2.0",
            id,
            result = new { content = new[] { new { type = "text", text = message } }, isError = true },
        }, cancellationToken).ConfigureAwait(false);

    private static async Task WriteError(TextWriter output, JsonElement? id, int code, string message,
        CancellationToken cancellationToken)
        => await Write(output, new { jsonrpc = "2.0", id, error = new { code, message } }, cancellationToken).ConfigureAwait(false);

    private static async Task Write(TextWriter output, object message, CancellationToken cancellationToken)
    {
        await output.WriteLineAsync(JsonSerializer.Serialize(message).AsMemory(), cancellationToken).ConfigureAwait(false);
        await output.FlushAsync(cancellationToken).ConfigureAwait(false);
    }
}
