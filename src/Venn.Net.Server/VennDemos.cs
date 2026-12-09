using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;

namespace VennNet.Server;

internal static class VennDemos
{
    private const int Dimensions = 768;
    private const int Seed = 20261102;
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };
    private static readonly string[] Passages =
    [
        "Reset a forgotten password using the password reset link on the sign-in page.",
        "If you cannot log in, request a password reset email and follow its recovery link.",
        "To unlock an account, verify your identity with the account access team.",
        "A duplicate card charge can be refunded by the billing team.",
        "Track a parcel using its shipping tracking number.",
        "Change the delivery address before the parcel leaves the warehouse.",
        "Refunds are returned to the original payment method.",
        "A garden needs enough water and sunlight for its plants.",
        "Pasta cooks in boiling water.",
        "The office closes at six in the evening.",
        "The basketball game starts on Saturday.",
        "Music lessons take place in the studio.",
    ];
    private const string RagQuery = "I forgot my password and cannot sign in. How can I recover my account?";
    private static readonly string[] RagOptions =
    [
        "Account sign-in, password recovery and account access",
        "Billing, payments and refunds",
        "Parcel delivery and shipping",
        "Other topics",
    ];
    private static readonly string[] DriftA = ["I cannot sign in.", "I forgot my password.", "My account is locked.", "The login fails."];
    private static readonly string[] DriftB = ["Where is my parcel?", "My shipment is late.", "Change the delivery address.", "Track my package."];

    internal const string Usage = "Venn.Net.Server demos --output PATH [--reader-dir PATH] [--rows 1..1000000] [--batch-size 1..65536] [--model-dir PATH] [--help]";

    internal static async Task RunAsync(IReadOnlyList<string> args, TextWriter output, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(output);
        Arguments parsed = Parse(args);
        if (parsed.Help)
        {
            output.WriteLine(Usage);
            return;
        }

        using EmbeddingGemmaReader reader = EmbeddingGemmaReader.Load(parsed.ReaderDirectory, EmbeddingPrompt.Classification);
        string[] texts = Passages.Concat([RagQuery]).Concat(RagOptions).Concat(DriftA).Concat(DriftB).Distinct(StringComparer.Ordinal).ToArray();
        float[][] vectors = reader.EncodeBatch(texts, EmbeddingPrompt.Classification, cancellationToken);
        var embedded = new Dictionary<string, float[]>(texts.Length, StringComparer.Ordinal);
        for (int i = 0; i < texts.Length; i++) embedded.Add(texts[i], vectors[i]);

        VennModel? model = parsed.ModelDirectory is null ? null : VennModel.Load(parsed.ModelDirectory);
        var protocol = new JsonObject
        {
            ["texts"] = Strings(texts),
            ["seed"] = Seed,
            ["rows"] = parsed.Rows,
            ["model_mode"] = model is null ? "headless" : "head",
            ["reader"] = "google/embeddinggemma-2",
            ["revision"] = VectorTag.Venn1Revision,
        };
        await WriteJsonAsync(Path.Combine(parsed.OutputDirectory, "protocol.json"), protocol, cancellationToken).ConfigureAwait(false);

        JsonObject result = new()
        {
            ["rag"] = RetrievalDemo(embedded),
            ["drift"] = DriftDemo(embedded),
            ["sweep"] = await MillionSweepAsync(parsed.Rows, parsed.BatchSize, model, cancellationToken).ConfigureAwait(false),
            ["embedding"] = new JsonObject
            {
                ["vectors"] = vectors.Length,
                ["cache_hits"] = 0,
                ["cache_misses"] = vectors.Length,
                ["cache"] = "in-memory for this run",
                ["reader"] = "google/embeddinggemma-2",
                ["revision"] = VectorTag.Venn1Revision,
            },
        };
        await WriteJsonAsync(Path.Combine(parsed.OutputDirectory, "results.json"), result, cancellationToken).ConfigureAwait(false);
        output.WriteLine(result.ToJsonString(JsonOptions));
    }

    private static JsonObject RetrievalDemo(IReadOnlyDictionary<string, float[]> embedded)
    {
        float[][] options = RagOptions.Select(text => embedded[text]).ToArray();
        float[][] centeredOptions = Center(options);
        int[] labels = Passages.Select(text => ArgMax(centeredOptions, embedded[text])).ToArray();
        int[] ranked = Enumerable.Range(0, Passages.Length)
            .OrderByDescending(index => Dot(embedded[Passages[index]], embedded[RagQuery]))
            .ThenBy(index => index).Take(6).ToArray();
        int[] retained = ranked.Where(index => labels[index] == 0).ToArray();
        int[] relevant = [0, 1, 2];
        return new JsonObject
        {
            ["query"] = RagQuery,
            ["passages"] = Strings(Passages),
            ["before"] = Measure(ranked, relevant),
            ["after"] = Measure(retained, relevant),
            ["policy"] = "Freeze four topic descriptions; retain conditional account-topic argmax, no tuned probability threshold.",
            ["ground_truth_relevant_ids"] = Integers(relevant),
            ["scope"] = "Small authored illustrative retrieval, not a held-out RAG quality benchmark or generated-answer evaluation.",
        };
    }

    private static JsonObject Measure(int[] ids, int[] relevant)
    {
        int hits = ids.Intersect(relevant).Count();
        return new JsonObject
        {
            ["passage_ids"] = Integers(ids),
            ["precision"] = ids.Length == 0 ? null : (double)hits / ids.Length,
            ["recall"] = (double)hits / relevant.Length,
            ["returned"] = ids.Length,
        };
    }

    private static JsonObject DriftDemo(IReadOnlyDictionary<string, float[]> embedded)
    {
        float[][] reference = Enumerable.Range(0, 48).Select(index => embedded[DriftA[index % DriftA.Length]]).ToArray();
        var random = new Random(Seed);
        var windows = new JsonArray();
        for (int window = 0; window < 8; window++)
        {
            string[] pool = window < 4 ? DriftA : DriftB;
            int[] order = Enumerable.Range(0, 48).Select(index => index % pool.Length).ToArray();
            Shuffle(order, random);
            float[][] current = order.Select(index => embedded[pool[index]]).ToArray();
            PopulationShiftResult shift = PopulationShift.Test(reference, current, bandwidth: 1, permutations: 199,
                seed: (ulong)(Seed + window), alpha: 0.05 / 8);
            windows.Add(new JsonObject
            {
                ["window"] = window,
                ["source"] = window < 4 ? "account" : "shipping",
                ["shifted"] = shift.Shifted,
                ["p_value"] = shift.PValue,
                ["effect_size"] = shift.EffectSize,
                ["test"] = shift.Test,
            });
        }
        return new JsonObject
        {
            ["windows"] = windows,
            ["window_size"] = 48,
            ["reference"] = "Fixed 48-row account reference",
            ["alpha_per_window"] = 0.05 / 8,
            ["horizon"] = 8,
            ["familywise_alpha"] = 0.05,
            ["scope"] = "Authored finite-support illustrative stream with repeats; not the distinct-row public benchmark, not an unlimited sequential false-alarm guarantee. No posterior interpretation.",
        };
    }

    internal static async Task<JsonObject> MillionSweepAsync(int rows, int batchSize, VennModel? model,
        CancellationToken cancellationToken)
    {
        var random = new Random(Seed);
        float[][] options = Enumerable.Range(0, 4).Select(_ => UnitNormal(Dimensions, random)).ToArray();
        float[][] centeredOptions = Center(options);

        string directory = Path.Combine(Path.GetTempPath(), "venn-sweep-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, "generated.f16");
        try
        {
            int vectorBytes = Dimensions * sizeof(ushort);
            byte[] buffer = new byte[checked(batchSize * vectorBytes)];
            var generationTimer = Stopwatch.StartNew();
            await using (var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                for (int offset = 0; offset < rows; offset += batchSize)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int count = Math.Min(batchSize, rows - offset);
                    for (int row = 0; row < count; row++)
                    {
                        float[] vector = UnitNormal(Dimensions, random);
                        for (int dimension = 0; dimension < Dimensions; dimension++)
                        {
                            ushort half = unchecked((ushort)BitConverter.HalfToInt16Bits((Half)vector[dimension]));
                            BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan((row * Dimensions + dimension) * 2), half);
                        }
                    }
                    await file.WriteAsync(buffer.AsMemory(0, count * vectorBytes), cancellationToken).ConfigureAwait(false);
                }
                await file.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
            generationTimer.Stop();

            var counts = new Dictionary<string, int>(StringComparer.Ordinal);
            using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            long serializedBytes = 0;
            int consumed = 0;
            var scoringTimer = new Stopwatch();
            double registrationSeconds = 0;
            await using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
                1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                if (model is not null)
                {
                    var index = new VennIndexService(new VennDecisionsApi(model,
                        (_, _) => throw new InvalidOperationException("The sweep uses only vectors.")));
                    var registrationTimer = Stopwatch.StartNew();
                    var vectors = new float[rows][];
                    for (int offset = 0; offset < rows; offset += batchSize)
                    {
                        int count = Math.Min(batchSize, rows - offset);
                        float[][] states = await ReadBatchAsync(file, buffer, count, cancellationToken).ConfigureAwait(false);
                        states.CopyTo(vectors, offset);
                    }
                    string handle = index.RegisterSequentialIndex(vectors);
                    registrationSeconds = registrationTimer.Elapsed.TotalSeconds;

                    scoringTimer.Start();
                    VennIndexService.StreamRequest stream = await index.PrepareStreamAsync(handle, new JsonObject
                    {
                        ["type"] = "index_apply",
                        ["instructions_vec"] = JsonSerializer.SerializeToNode(options[0]),
                        ["options"] = new JsonArray(options.Select((vector, i) => (JsonNode)new JsonObject
                        {
                            ["label"] = i.ToString(CultureInfo.InvariantCulture),
                            ["vector"] = JsonSerializer.SerializeToNode(vector),
                        }).ToArray()),
                        ["batch_size"] = batchSize,
                    }, cancellationToken).ConfigureAwait(false);
                    while (consumed < stream.Count)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        byte[] encoded = Encoding.UTF8.GetBytes(stream.EncodeBatch(consumed, Math.Min(stream.BatchSize, stream.Count - consumed)));
                        using JsonDocument line = JsonDocument.Parse(encoded);
                        foreach (JsonElement row in line.RootElement.GetProperty("rows").EnumerateArray())
                        {
                            if (row.GetProperty("id").GetInt32() != consumed)
                                throw new InvalidDataException("Sweep returned rows out of order.");
                            Count(row.GetProperty("answer").GetString()!);
                            consumed++;
                        }
                        Consume(encoded);
                    }
                }
                else
                {
                    scoringTimer.Start();
                    while (consumed < rows)
                    {
                        int count = Math.Min(batchSize, rows - consumed);
                        float[][] states = await ReadBatchAsync(file, buffer, count, cancellationToken).ConfigureAwait(false);
                        int[] choices = states.Select(state => ArgMax(centeredOptions, state)).ToArray();
                        Consume(JsonSerializer.SerializeToUtf8Bytes(new JsonObject { ["offset"] = consumed, ["choices"] = Integers(choices) }));
                        foreach (int choice in choices) Count(choice.ToString(CultureInfo.InvariantCulture));
                        consumed += count;
                    }
                }
            }
            scoringTimer.Stop();
            if (consumed != rows || counts.Values.Sum() != rows) throw new InvalidDataException("Sweep did not consume every output.");

            string scope = model is null
                ? "Headless CPU conditional centered-cosine sweep, not trained-head abstention or HTTP IndexApply."
                : "In-process CPU index registration and trained-head IndexApply NDJSON, fully consumed; no HTTP transport.";
            return new JsonObject
            {
                ["rows"] = rows,
                ["dimensions"] = Dimensions,
                ["data"] = "Seeded synthetic normalized Gaussian vectors, not Gemma text embeddings",
                ["scope"] = scope,
                ["generation_seconds"] = generationTimer.Elapsed.TotalSeconds,
                ["index_registration_seconds"] = registrationSeconds,
                ["scoring_serialization_consumption_seconds"] = scoringTimer.Elapsed.TotalSeconds,
                ["rows_per_second"] = rows / scoringTimer.Elapsed.TotalSeconds,
                ["end_to_end_seconds"] = generationTimer.Elapsed.TotalSeconds + registrationSeconds + scoringTimer.Elapsed.TotalSeconds,
                ["counts"] = ObjectCounts(counts),
                ["serialized_bytes"] = serializedBytes,
                ["consumed_sha256"] = Convert.ToHexStringLower(digest.GetHashAndReset()),
                ["timing_excludes"] = "Model loading and final report writing; generation and scoring reported separately.",
                ["device"] = "CPU; no GPU kernel or semantic accuracy claim",
            };

            void Count(string choice) => counts[choice] = counts.GetValueOrDefault(choice) + 1;

            void Consume(byte[] encoded)
            {
                digest.AppendData(encoded);
                serializedBytes += encoded.Length;
            }
        }

        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    private static async Task<float[][]> ReadBatchAsync(FileStream file, byte[] buffer, int count, CancellationToken cancellationToken)
    {
        await file.ReadExactlyAsync(buffer.AsMemory(0, count * Dimensions * sizeof(ushort)), cancellationToken).ConfigureAwait(false);
        var states = new float[count][];
        for (int row = 0; row < count; row++)
        {
            var vector = new float[Dimensions];
            for (int dimension = 0; dimension < Dimensions; dimension++)
            {
                ushort half = BinaryPrimitives.ReadUInt16LittleEndian(buffer.AsSpan((row * Dimensions + dimension) * sizeof(ushort)));
                vector[dimension] = (float)BitConverter.UInt16BitsToHalf(half);
            }
            Normalize(vector);
            states[row] = vector;
        }
        return states;
    }

    private static float[][] Center(float[][] vectors)
    {
        var centroid = new float[Dimensions];
        foreach (float[] vector in vectors)
            for (int i = 0; i < Dimensions; i++) centroid[i] += vector[i] / vectors.Length;
        var result = new float[vectors.Length][];
        for (int row = 0; row < vectors.Length; row++)
        {
            result[row] = (float[])vectors[row].Clone();
            for (int i = 0; i < Dimensions; i++) result[row][i] -= centroid[i];
            Normalize(result[row]);
        }
        return result;
    }

    private static int ArgMax(float[][] options, float[] vector)
    {
        int best = 0;
        double bestScore = double.NegativeInfinity;
        for (int i = 0; i < options.Length; i++)
        {
            double score = Dot(options[i], vector);
            if (score > bestScore) (best, bestScore) = (i, score);
        }
        return best;
    }

    private static float[] UnitNormal(int dimensions, Random random)
    {
        var result = new float[dimensions];
        int index = 0;
        while (index < dimensions)
        {
            double radius = Math.Sqrt(-2 * Math.Log(Math.Max(random.NextDouble(), double.Epsilon)));
            double angle = 2 * Math.PI * random.NextDouble();
            result[index++] = (float)(radius * Math.Cos(angle));
            if (index < dimensions) result[index++] = (float)(radius * Math.Sin(angle));
        }
        Normalize(result);
        return result;
    }

    private static void Normalize(Span<float> vector)
    {
        double squared = 0;
        foreach (float value in vector) squared += (double)value * value;
        double norm = Math.Sqrt(squared);
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    private static double Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        double sum = 0;
        for (int i = 0; i < left.Length; i++) sum += left[i] * right[i];
        return sum;
    }

    private static void Shuffle(Span<int> values, Random random)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int other = random.Next(i + 1);
            (values[i], values[other]) = (values[other], values[i]);
        }
    }

    private static JsonObject ObjectCounts(IReadOnlyDictionary<string, int> counts)
        => new(counts.ToDictionary(pair => pair.Key, pair => (JsonNode?)JsonValue.Create(pair.Value), StringComparer.Ordinal));

    private static JsonArray Strings(IEnumerable<string> values)
        => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());

    private static JsonArray Integers(IEnumerable<int> values)
        => new(values.Select(value => (JsonNode?)JsonValue.Create(value)).ToArray());

    private static async Task WriteJsonAsync(string path, JsonNode node, CancellationToken cancellationToken)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await File.WriteAllTextAsync(path, node.ToJsonString(JsonOptions) + Environment.NewLine, cancellationToken).ConfigureAwait(false);
    }

    private sealed record Arguments(string OutputDirectory, string ReaderDirectory, string? ModelDirectory,
        int Rows, int BatchSize, bool Help);

    private static Arguments Parse(IReadOnlyList<string> args)
    {
        string? output = null;
        string reader = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR") ??
            Path.Combine(Environment.CurrentDirectory, "models", "embeddinggemma-2-onnx");
        string? model = Environment.GetEnvironmentVariable("VENN_MODEL_DIR");
        int rows = 1_000_000, batchSize = 8192;
        bool help = false;
        for (int i = 0; i < args.Count; i++)
        {
            string option = args[i];
            if (option is "--help" or "-h") { help = true; continue; }
            if (option is not ("--output" or "--reader-dir" or "--model-dir" or "--rows" or "--batch-size") ||
                ++i >= args.Count || string.IsNullOrWhiteSpace(args[i]))
                throw new ArgumentException($"Invalid or missing demos argument '{option}'. Use {Usage}");
            switch (option)
            {
                case "--output": output = args[i]; break;
                case "--reader-dir": reader = args[i]; break;
                case "--model-dir": model = args[i]; break;
                case "--rows":
                    if (!int.TryParse(args[i], NumberStyles.None, CultureInfo.InvariantCulture, out rows))
                        throw new ArgumentException("--rows must be an integer in 1..1000000.");
                    break;
                case "--batch-size":
                    if (!int.TryParse(args[i], NumberStyles.None, CultureInfo.InvariantCulture, out batchSize))
                        throw new ArgumentException("--batch-size must be an integer in 1..65536.");
                    break;
            }
        }
        if (help) return new Arguments("", "", null, rows, batchSize, true);
        if (string.IsNullOrWhiteSpace(output)) throw new ArgumentException("Demos requires --output PATH.");
        if (rows is < 1 or > 1_000_000 || batchSize is < 1 or > 65_536)
            throw new ArgumentOutOfRangeException(nameof(args), "Use 1..1000000 rows and a batch size in 1..65536.");
        if (!File.Exists(Path.Combine(reader, "tokenizer.model")))
            throw new DirectoryNotFoundException("Reader directory must contain tokenizer.model; run download-embedder first.");
        return new Arguments(Path.GetFullPath(output), Path.GetFullPath(reader),
            string.IsNullOrWhiteSpace(model) ? null : Path.GetFullPath(model), rows, batchSize, false);
    }
}
