using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;

namespace VennNet.Server;

internal static class VennCliCommands
{
    private const int Dimensions = 768;
    private const int MaxDownloadBytes = 32 * 1024 * 1024;
    private const string HeadAssetConfigSha256 = "bc0a852fd28ff2112e32be26e40b7f5ce1b2429feb2a8c992ac81fe8e16024f1";
    private static readonly string[] Teams = ["account", "billing"];

    internal static void Quickstart(TextWriter output)
    {
        ArgumentNullException.ThrowIfNull(output);
        var tag = new VectorTag("experimental:quickstart", new string('0', 40), "authored-vectors", 2);
        var store = new OutcomeStore(tag);
        store.Add("account", "acct-101", [1f, 0.01f], 0.9);
        store.Add("account", "acct-102", [0.99f, 0.02f], 0.8);
        store.Add("account", "acct-103", [1f, -0.01f], 1.0);
        store.Add("billing", "bill-201", [1f, 0.01f], 0.4);
        store.Add("billing", "bill-202", [0.99f, 0.02f], 0.5);
        store.Add("billing", "bill-203", [1f, -0.01f], 0.3);

        var api = new VennOutcomeApi();
        string handle = api.RegisterStore(store);
        JsonObject response = api.DecideBatch(new JsonObject
        {
            ["states"] = new JsonArray(new JsonObject
            {
                ["vector"] = new JsonArray(1, 0),
                ["tag"] = tag.ToJsonObject(),
            }),
            ["questions"] = new JsonObject
            {
                ["team"] = new JsonObject
                {
                    ["type"] = "nearest_outcome",
                    ["store"] = handle,
                    ["options"] = new JsonArray(Teams.Select(team => (JsonNode?)JsonValue.Create(team)).ToArray()),
                    ["k"] = 3,
                },
            },
        });
        JsonObject answer = response["results"]![0]!["answers"]!["team"]!.AsObject();
        var options = new JsonObject();
        foreach (string team in Teams)
        {
            JsonObject stats = answer["options"]![team]!.AsObject();
            options[team] = new JsonObject
            {
                ["mean"] = Math.Round(stats["mean"]!.GetValue<double>(), 2),
                ["count"] = stats["count"]!.DeepClone(),
                ["evidence_ids"] = stats["evidence_ids"]!.DeepClone(),
            };
        }
        output.WriteLine(JsonSerializer.Serialize(new JsonObject
        {
            ["answer"] = answer["answer"]!.DeepClone(),
            ["options"] = options,
            ["note"] = "Authored vectors, not text embeddings; nothing was downloaded.",
        }, new JsonSerializerOptions { WriteIndented = true }));
    }

    internal static string QuickstartUsage => "Venn.Net.Server quickstart [--help]";

    internal static async Task DownloadModelAsync(IReadOnlyList<string> args, HttpClient httpClient,
        TextWriter output, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(httpClient);
        ArgumentNullException.ThrowIfNull(output);
        string? configuredDirectory = Environment.GetEnvironmentVariable("VENN_MODEL_DIR");
        string destination = string.IsNullOrWhiteSpace(configuredDirectory)
            ? Path.Combine(Environment.CurrentDirectory, "models", "venn-1") : configuredDirectory;
        bool outputSpecified = false;
        for (int i = 0; i < args.Count; i++)
        {
            if (args[i] is "--help" or "-h")
            {
                if (args.Count != 1) throw new ArgumentException($"Use {DownloadModelUsage}");
                output.WriteLine(DownloadModelUsage);
                return;
            }
            if (args[i] != "--output" || outputSpecified || ++i >= args.Count || string.IsNullOrWhiteSpace(args[i]))
                throw new ArgumentException($"Invalid model download argument. Use {DownloadModelUsage}");
            destination = args[i];
            outputSpecified = true;
        }

        destination = Path.GetFullPath(destination);
        if (Directory.Exists(destination))
        {
            VennModel.Load(destination);
            output.WriteLine(destination);
            return;
        }
        if (File.Exists(destination)) throw new IOException("The model output path is a file.");

        string parent = Path.GetDirectoryName(destination) ?? throw new ArgumentException("Output path must name a model directory.");
        Directory.CreateDirectory(parent);
        string staging = destination + "." + Guid.NewGuid().ToString("N") + ".tmp";
        if (Directory.Exists(staging) || File.Exists(staging)) throw new IOException("A temporary model download path already exists.");
        Directory.CreateDirectory(staging);
        try
        {
            string manifestPath = "assets/manifest.json";
            byte[] manifest = await DownloadArtifactAsync(httpClient, manifestPath, cancellationToken).ConfigureAwait(false);
            using JsonDocument document = JsonDocument.Parse(manifest);
            if (document.RootElement.ValueKind != JsonValueKind.Object ||
                !document.RootElement.TryGetProperty("sha256", out JsonElement hashes) || hashes.ValueKind != JsonValueKind.Object ||
                hashes.EnumerateObject().Count() != 2 ||
                !FixedHash(hashes, "config.json", HeadAssetConfigSha256) ||
                !FixedHash(hashes, "universal.safetensors", EmbedderProfile.HeadSha256))
                throw new InvalidDataException("The pinned Venn head manifest did not match its expected artifacts.");

            await File.WriteAllBytesAsync(Path.Combine(staging, "manifest.json"), manifest, cancellationToken).ConfigureAwait(false);
            foreach ((string name, string hash) in new[]
            {
                ("config.json", HeadAssetConfigSha256),
                ("universal.safetensors", EmbedderProfile.HeadSha256)
            })
            {
                byte[] artifact = await DownloadArtifactAsync(httpClient, $"assets/{name}", cancellationToken).ConfigureAwait(false);
                string actual = Convert.ToHexString(SHA256.HashData(artifact));
                if (!string.Equals(actual, hash, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Downloaded model artifact '{name}' failed its SHA-256 check.");
                await File.WriteAllBytesAsync(Path.Combine(staging, name), artifact, cancellationToken).ConfigureAwait(false);
            }
            _ = VennModel.Load(staging);
            Directory.Move(staging, destination);
            output.WriteLine(destination);
        }
        finally
        {
            if (Directory.Exists(staging)) Directory.Delete(staging, recursive: true);
        }
    }

    private static bool FixedHash(JsonElement hashes, string name, string expected)
        => hashes.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String &&
           string.Equals(value.GetString(), expected, StringComparison.OrdinalIgnoreCase);

    private static async Task<byte[]> DownloadArtifactAsync(HttpClient httpClient, string path,
        CancellationToken cancellationToken)
    {
        string uri = $"https://huggingface.co/{EmbedderProfile.HeadRepositoryId}/resolve/{EmbedderProfile.HeadRevision}/{path}?download=true";
        using HttpResponseMessage response = await httpClient.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        if (response.Content.Headers.ContentLength > MaxDownloadBytes)
            throw new InvalidDataException("A model artifact exceeded the download size limit.");
        await using Stream input = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        using var buffer = new MemoryStream();
        byte[] chunk = new byte[81920];
        while (true)
        {
            int count = await input.ReadAsync(chunk, cancellationToken).ConfigureAwait(false);
            if (count == 0) break;
            if (buffer.Length + count > MaxDownloadBytes)
                throw new InvalidDataException("A model artifact exceeded the download size limit.");
            buffer.Write(chunk, 0, count);
        }
        return buffer.ToArray();
    }

    internal static string DownloadModelUsage => "Venn.Net.Server download-model [--output PATH] [--help]";

    internal static void Sweep(IReadOnlyList<string> args, TextWriter output)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(output);
        int rows = 1000, batchSize = 8192;
        for (int i = 0; i < args.Count; i++)
        {
            string option = args[i];
            if (option is "--help" or "-h")
            {
                output.WriteLine(SweepUsage);
                return;
            }
            if (option is not ("--rows" or "--batch-size") || ++i >= args.Count ||
                !int.TryParse(args[i], NumberStyles.None, CultureInfo.InvariantCulture, out int value))
                throw new ArgumentException($"Invalid sweep argument '{option}'. Use {SweepUsage}");
            if (option == "--rows") rows = value;
            else batchSize = value;
        }
        if (rows is < 1 or > 1_000_000 || batchSize is < 1 or > 65_536)
            throw new ArgumentOutOfRangeException(nameof(args), "Use 1..1000000 rows and a batch size in 1..65536.");

        var random = new Random(20261102);
        float[][] options = Enumerable.Range(0, 4).Select(_ => UnitNormal(Dimensions, random)).ToArray();
        var centroid = new float[Dimensions];
        for (int i = 0; i < Dimensions; i++)
            for (int option = 0; option < options.Length; option++) centroid[i] += options[option][i] / options.Length;
        for (int option = 0; option < options.Length; option++)
        {
            for (int i = 0; i < Dimensions; i++) options[option][i] -= centroid[i];
            Normalize(options[option]);
        }

        var counts = new int[options.Length];
        var timer = Stopwatch.StartNew();
        int processed = 0;
        var vector = new float[Dimensions];
        while (processed < rows)
        {
            int count = Math.Min(batchSize, rows - processed);
            for (int row = 0; row < count; row++)
            {
                FillUnitNormal(vector, random);
                int best = 0;
                double bestScore = double.NegativeInfinity;
                for (int option = 0; option < options.Length; option++)
                {
                    double score = 0;
                    for (int i = 0; i < Dimensions; i++) score += vector[i] * options[option][i];
                    if (score > bestScore) (best, bestScore) = (option, score);
                }
                counts[best]++;
            }
            processed += count;
        }
        timer.Stop();
        var report = new JsonObject
        {
            ["rows"] = rows,
            ["batch_size"] = batchSize,
            ["seconds"] = timer.Elapsed.TotalSeconds,
            ["counts"] = new JsonObject(Enumerable.Range(0, options.Length)
                .ToDictionary(index => index.ToString(), index => (JsonNode?)JsonValue.Create(counts[index]))),
            ["scope"] = "Synthetic centered-cosine CPU sweep; no model or network access.",
        };
        output.WriteLine(JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static float[] UnitNormal(int dimensions, Random random)
    {
        var result = new float[dimensions];
        FillUnitNormal(result, random);
        return result;
    }

    private static void FillUnitNormal(Span<float> result, Random random)
    {
        int index = 0;
        while (index < result.Length)
        {
            double radius = Math.Sqrt(-2 * Math.Log(Math.Max(random.NextDouble(), double.Epsilon)));
            double angle = 2 * Math.PI * random.NextDouble();
            result[index++] = (float)(radius * Math.Cos(angle));
            if (index < result.Length) result[index++] = (float)(radius * Math.Sin(angle));
        }
        Normalize(result);
    }

    private static void Normalize(Span<float> vector)
    {
        double squaredNorm = 0;
        foreach (float value in vector) squaredNorm += (double)value * value;
        double norm = Math.Sqrt(squaredNorm);
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    internal const string SweepUsage = "Venn.Net.Server sweep [--rows 1..1000000] [--batch-size 1..65536] [--help]";
}
