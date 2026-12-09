using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;

namespace VennNet.Server;

internal static class VennSpaceBenchmark
{
    private const string ProtocolSha256 = "dca2281b5ee4d59303f9c578117606a967335396608f1a2c7ee226c122008fad";
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    internal static async Task RunAsync(IReadOnlyList<string> args)
    {
        var parsed = Parse(args);
        if (parsed.Help)
        {
            Console.WriteLine(Usage);
            return;
        }
        byte[] protocolBytes = CanonicalProtocol(await File.ReadAllBytesAsync(parsed.Protocol).ConfigureAwait(false));
        string protocolHash = Convert.ToHexStringLower(SHA256.HashData(protocolBytes));
        if (!string.Equals(protocolHash, ProtocolSha256, StringComparison.Ordinal))
            throw new InvalidDataException("Protocol bytes do not match the frozen VennSpace-1 protocol.");
        JsonObject protocol = JsonNode.Parse(protocolBytes)?.AsObject() ?? throw new InvalidDataException("Protocol must be a JSON object.");
        if (protocol["reader_revision"]?.GetValue<string>() != VectorTag.Venn1Revision ||
            protocol["reader"]?.GetValue<string>() != "google/embeddinggemma-2" ||
            protocol["prompt"]?.GetValue<string>() != "Classification" || protocol["dimensions"]?.GetValue<int>() != VennModel.Dimensions)
            throw new InvalidDataException("Frozen profile mismatch.");
        Directory.CreateDirectory(parsed.Output);
        string frozenProtocol = Path.Combine(parsed.Output, "protocol.json");
        if (File.Exists(frozenProtocol))
        {
            byte[] previousProtocol = await File.ReadAllBytesAsync(frozenProtocol).ConfigureAwait(false);
            if (!protocolBytes.SequenceEqual(CanonicalProtocol(previousProtocol)))
                throw new InvalidDataException("Protocol changed; use a new version and output directory.");
        }
        await File.WriteAllBytesAsync(frozenProtocol, protocolBytes).ConfigureAwait(false);

        var sourceSpecs = protocol["sources"]?.AsObject() ?? throw new InvalidDataException("Protocol sources are missing.");
        var sources = new List<VennSpaceDatasetLoader.Source>(sourceSpecs.Count);
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
        foreach ((string name, JsonNode? node) in sourceSpecs)
        {
            JsonObject spec = node?.AsObject() ?? throw new InvalidDataException($"Invalid source '{name}'.");
            VennSpaceDatasetLoader.Source source = await VennSpaceDatasetLoader.LoadAsync(http, parsed.Cache, name,
                Required(spec, "repository"), Required(spec, "revision"), Required(spec, "config"), Required(spec, "label"),
                CancellationToken.None).ConfigureAwait(false);
            sources.Add(source);
            await WriteJsonAsync(Path.Combine(parsed.Output, name + "-splits.json"), new JsonObject
            {
                ["source"] = spec.DeepClone(),
                ["excluded"] = new JsonObject { ["duplicates"] = source.Duplicates, ["out_of_scope"] = source.OutOfScope },
                ["rows"] = new JsonObject
                {
                    ["train"] = Rows(source.Train),
                    ["test"] = Rows(source.Test),
                },
            }).ConfigureAwait(false);
        }

        VennSpaceDatasetLoader.Row[] rows = sources.SelectMany(source => source.Train.Concat(source.Test)).ToArray();
        using var sessionOptions = EmbeddingGemmaReader.CreateSessionOptions();
        if (parsed.Cuda)
        {
            using var cudaOptions = new Microsoft.ML.OnnxRuntime.OrtCUDAProviderOptions();
            sessionOptions.AppendExecutionProvider_CUDA(cudaOptions);
        }
        using EmbeddingGemmaReader reader = EmbeddingGemmaReader.Load(parsed.ReaderDirectory, EmbeddingPrompt.Classification, sessionOptions);
        var cache = new VennSpaceEmbeddingCache(parsed.Cuda ? Path.Combine(parsed.Cache, "cuda") : parsed.Cache);
        VennSpaceEmbeddingCache.Result embedded = await cache.EncodeAsync(reader, rows, CancellationToken.None).ConfigureAwait(false);
        var datasetResults = new JsonObject();
        foreach (VennSpaceDatasetLoader.Source source in sources)
        {
            var timer = Stopwatch.StartNew();
            float[][] train = source.Train.Select(row => embedded.Vectors[row.Sha256]).ToArray();
            int[] trainLabels = source.Train.Select(row => row.Label).ToArray();
            int[] trainIds = source.Train.Select(row => row.SourceRow).ToArray();
            float[][] test = source.Test.Select(row => embedded.Vectors[row.Sha256]).ToArray();
            int[] testLabels = source.Test.Select(row => row.Label).ToArray();
            int[] testIds = source.Test.Select(row => row.SourceRow).ToArray();
            int index = sources.IndexOf(source);
            ulong seed = (ulong)protocol["seed"]!.GetValue<long>();
            VennSpaceEvaluator.Result geometric = VennSpaceEvaluator.Evaluate(train, trainLabels, trainIds,
                test, testLabels, testIds, protocol, seed + (ulong)index);
            (JsonObject shift, JsonObject shiftRaw) = VennSpaceEvaluator.Shift(test, testLabels, testIds, protocol, seed + 100 + (ulong)index);
            foreach ((string key, JsonNode? value) in shiftRaw)
                geometric.Predictions[key] = value?.DeepClone();
            await WriteJsonAsync(Path.Combine(parsed.Output, source.Name + "-predictions.json"), geometric.Predictions).ConfigureAwait(false);
            geometric.Metrics["population_shift"] = shift;
            geometric.Metrics["evaluation_seconds"] = timer.Elapsed.TotalSeconds;
            datasetResults[source.Name] = geometric.Metrics;
        }
        var summary = new JsonObject
        {
            ["benchmark"] = protocol["name"]!.GetValue<string>(),
            ["version"] = protocol["version"]!.GetValue<int>(),
            ["protocol_sha256"] = protocolHash,
            ["implementation"] = typeof(VennServer).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown",
            ["environment"] = new JsonObject
            {
                ["runtime"] = RuntimeInformation.FrameworkDescription,
                ["os"] = RuntimeInformation.OSDescription,
                ["architecture"] = RuntimeInformation.ProcessArchitecture.ToString(),
                ["execution_provider"] = parsed.Cuda ? "CUDA" : "CPU",
            },
            ["datasets"] = datasetResults,
            ["scope"] = protocol["scope"]!.GetValue<string>(),
            ["embedding"] = new JsonObject
            {
                ["vectors"] = embedded.Vectors.Count,
                ["cache_hits"] = embedded.Hits,
                ["cache_misses"] = embedded.Misses,
                ["cache_vector_bytes"] = embedded.Bytes,
                ["representation"] = "float16 cached; normalized float32 replay",
            },
        };
        await WriteJsonAsync(Path.Combine(parsed.Output, "summary.json"), summary).ConfigureAwait(false);
        Console.WriteLine(summary.ToJsonString(JsonOptions));
    }

    private static string Required(JsonObject source, string key)
        => source[key]?.GetValue<string>() is { Length: > 0 } value ? value : throw new InvalidDataException($"Protocol source is missing '{key}'.");

    private static byte[] CanonicalProtocol(byte[] bytes)
        => Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(bytes).Replace("\r\n", "\n", StringComparison.Ordinal));

    private static JsonArray Rows(IReadOnlyList<VennSpaceDatasetLoader.Row> rows)
        => new(rows.Select(row => (JsonNode)new JsonObject
        {
            ["label"] = row.Label,
            ["row"] = row.SourceRow,
            ["sha256"] = row.Sha256,
        }).ToArray());

    private static async Task WriteJsonAsync(string path, JsonNode node)
        => await File.WriteAllTextAsync(path, node.ToJsonString(JsonOptions) + Environment.NewLine).ConfigureAwait(false);

    internal const string Usage = "Usage: Venn.Net.Server benchmark --output PATH --cache PATH [--reader-dir PATH] [--protocol PATH] [--cuda] [--help]";

    private sealed record Arguments(string Output, string Cache, string ReaderDirectory, string Protocol, bool Cuda, bool Help);

    private static Arguments Parse(IReadOnlyList<string> args)
    {
        string? output = null, cache = null, protocol = null;
        string? reader = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        bool cuda = false, help = false;
        for (int i = 0; i < args.Count; i++)
        {
            string key = args[i];
            if (key is "--help" or "-h") { help = true; continue; }
            if (key == "--cuda") { cuda = true; continue; }
            if (key is not ("--output" or "--cache" or "--reader-dir" or "--protocol") || ++i >= args.Count || string.IsNullOrWhiteSpace(args[i]))
                throw new ArgumentException($"Invalid or missing benchmark argument '{key}'.");
            switch (key)
            {
                case "--output": output = args[i]; break;
                case "--cache": cache = args[i]; break;
                case "--reader-dir": reader = args[i]; break;
                case "--protocol": protocol = args[i]; break;
            }
        }
        protocol ??= FindProtocol();
        if (help) return new Arguments(output ?? "", cache ?? "", reader ?? "", protocol ?? "", cuda, true);
        if (string.IsNullOrWhiteSpace(output) || string.IsNullOrWhiteSpace(cache) || string.IsNullOrWhiteSpace(reader))
            throw new ArgumentException("Benchmark requires --output, --cache and a reader directory (or VENN_READER_MODEL_DIR).");
        output = ResolvePath(output);
        cache = ResolvePath(cache);
        reader = ResolvePath(reader);
        if (protocol is not null) protocol = ResolvePath(protocol);
        if (protocol is null || !File.Exists(protocol)) throw new FileNotFoundException("VennSpace-1 protocol not found; pass --protocol.", protocol);
        if (!File.Exists(Path.Combine(reader, "tokenizer.model"))) throw new DirectoryNotFoundException("Reader directory must contain tokenizer.model.");
        return new Arguments(output, cache, reader, Path.GetFullPath(protocol), cuda, false);
    }

    private static string? FindProtocol()
    {
        string[] candidates =
        [
            Path.Combine(AppContext.BaseDirectory, "benchmarks", "vennspace-v1.json"),
            Path.Combine(Environment.CurrentDirectory, "benchmarks", "vennspace-v1.json"),
        ];
        return candidates.FirstOrDefault(File.Exists);
    }

    private static string ResolvePath(string path)
    {
        string current = Environment.CurrentDirectory;
        string directory = current;
        while (!File.Exists(Path.Combine(directory, "Venn.Net.sln")) && Directory.GetParent(directory) is { } parent)
            directory = parent.FullName;
        if (!File.Exists(Path.Combine(directory, "Venn.Net.sln"))) directory = current;
        return Path.GetFullPath(path, directory);
    }
}
