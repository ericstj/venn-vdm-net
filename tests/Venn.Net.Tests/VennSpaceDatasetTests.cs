using VennNet.Server;
using VennNet;
using System.Text.Json.Nodes;
using Xunit;

namespace VennNetTests;

public class VennSpaceDatasetTests
{
    [Fact]
    public void TextHashCollapsesWhitespaceAndCase()
    {
        Assert.Equal(VennSpaceDatasetLoader.TextHash("  Change   my PIN\n"),
            VennSpaceDatasetLoader.TextHash("change my pin"));
    }

    [Fact]
    public void NumpySamplerMatchesVennSpaceSelectionSequence()
    {
        var random = new NumpyRandom(20261102);
        Assert.Equal(new[] { 20, 41, 3, 70, 64, 69, 81 }, random.Choice(100, 7));
        Assert.Equal(new[] { 7, 6, 0, 2, 5, 4, 3, 1 }, random.Permutation(8));
        Assert.Equal(new[] { 1, 6, 3, 5, 7, 2, 0, 2 }, Enumerable.Range(0, 8).Select(_ => random.NextInt32(10)));
    }

    [Fact]
    public void EvaluatorProducesReproducibleNumericArtifactsWithSourceRows()
    {
        const int labels = 10;
        float[][] train = Enumerable.Range(0, labels * 50).Select(index => new[] { (float)(index / 50), 1f }).ToArray();
        int[] trainLabels = Enumerable.Range(0, labels * 50).Select(index => index / 50).ToArray();
        int[] trainRows = Enumerable.Range(0, train.Length).Select(index => index + 10_000).ToArray();
        float[][] test = Enumerable.Range(0, labels * 25).Select(index => new[] { (float)(index / 25), 1f }).ToArray();
        int[] testLabels = Enumerable.Range(0, test.Length).Select(index => index / 25).ToArray();
        int[] testRows = Enumerable.Range(0, test.Length).Select(index => index + 20_000).ToArray();
        JsonObject protocol = JsonNode.Parse("""
            {
              "nearest_reference": { "train_references_per_label": 2, "test_queries_per_label": 2, "bootstrap_repeats": 20 },
              "membership_small": { "trials": 3, "inliers": 7, "outliers": 1 },
              "membership_large": { "trials": 2, "inliers": 190, "outliers": 10, "inlier_labels": 5, "bootstrap_repeats": 20 },
              "population_shift": { "trials_per_condition": 2, "population_size": 8, "labels": 8, "null_counts": [1,1,1,1,1,1,1,1], "shift_counts": [1,1,1,1,1,1,1,1], "permutations": 19, "alpha": 0.05, "bandwidth": 1 }
            }
            """)!.AsObject();

        VennSpaceEvaluator.Result first = VennSpaceEvaluator.Evaluate(train, trainLabels, trainRows, test, testLabels, testRows, protocol, 42);
        VennSpaceEvaluator.Result second = VennSpaceEvaluator.Evaluate(train, trainLabels, trainRows, test, testLabels, testRows, protocol, 42);
        Assert.Equal(first.Metrics.ToJsonString(), second.Metrics.ToJsonString());
        Assert.Equal(first.Predictions.ToJsonString(), second.Predictions.ToJsonString());
        Assert.Contains(first.Predictions["query_rows"]!.AsArray(), row => row!.GetValue<int>() >= 20_000);

        (JsonObject shift, JsonObject shiftRows) = VennSpaceEvaluator.Shift(test, testLabels, testRows, protocol, 99);
        Assert.Equal(2, shift["null"]!["trials"]!.GetValue<int>());
        Assert.Contains(shiftRows["shift_null_rows"]!.AsArray()[0]!.AsArray()[0]!.AsArray(), row => row!.GetValue<int>() >= 20_000);
    }

    [SkippableFact]
    public async Task EmbeddingCacheReusesFloat16Vectors()
    {
        string? readerDirectory = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrWhiteSpace(readerDirectory), "Set VENN_READER_MODEL_DIR to exercise the ONNX embedding cache.");
        string cacheDirectory = Path.Combine(Path.GetTempPath(), "venn-embedding-cache-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            using EmbeddingGemmaReader reader = EmbeddingGemmaReader.Load(readerDirectory);
            var row = new VennSpaceDatasetLoader.Row("move my appointment", 0, 7,
                VennSpaceDatasetLoader.TextHash("move my appointment"));
            var cache = new VennSpaceEmbeddingCache(cacheDirectory);
            VennSpaceEmbeddingCache.Result first = await cache.EncodeAsync(reader, [row], CancellationToken.None);
            VennSpaceEmbeddingCache.Result second = await cache.EncodeAsync(reader, [row], CancellationToken.None);
            Assert.Equal((0, 1), (first.Hits, first.Misses));
            Assert.Equal((1, 0), (second.Hits, second.Misses));
            Assert.Equal(first.Vectors[row.Sha256], second.Vectors[row.Sha256]);
            Assert.InRange(Math.Abs(VectorMath.Dot(second.Vectors[row.Sha256], second.Vectors[row.Sha256]) - 1), 0, 1e-5);
        }
        finally
        {
            if (Directory.Exists(cacheDirectory)) Directory.Delete(cacheDirectory, recursive: true);
        }
    }

    [SkippableFact]
    public async Task LoadsPinnedBanking77ParquetFromSource()
    {
        Skip.If(Environment.GetEnvironmentVariable("VENN_RUN_DATASET_TESTS") != "1",
            "Set VENN_RUN_DATASET_TESTS=1 to fetch the pinned public Parquet source.");
        string cache = Path.Combine(Path.GetTempPath(), "venn-parquet-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var client = new HttpClient();
            VennSpaceDatasetLoader.Source source = await VennSpaceDatasetLoader.LoadAsync(client, cache,
                "banking77", "PolyAI/banking77", "5724874eb34f7571b611868e14cba91202b9b2a9", "default", "label", CancellationToken.None);
            Assert.True(source.Train.Count > 9_000);
            Assert.True(source.Test.Count > 3_000);
            Assert.Equal(13_083, source.Train.Count + source.Test.Count + source.Duplicates);
            Assert.Equal(0, source.OutOfScope);
            Assert.All(source.Train.Concat(source.Test), row => Assert.Equal(row.Sha256, VennSpaceDatasetLoader.TextHash(row.Text)));
            Assert.Equal(source.Train.Count + source.Test.Count,
                source.Train.Concat(source.Test).Select(row => row.Sha256).Distinct(StringComparer.Ordinal).Count());
        }
        finally
        {
            if (Directory.Exists(cache)) Directory.Delete(cache, recursive: true);
        }
    }

    [SkippableFact]
    public async Task LoadsPinnedClincPlusAndExcludesOutOfScopeRows()
    {
        Skip.If(Environment.GetEnvironmentVariable("VENN_RUN_DATASET_TESTS") != "1",
            "Set VENN_RUN_DATASET_TESTS=1 to fetch the pinned public Parquet source.");
        string cache = Path.Combine(Path.GetTempPath(), "venn-parquet-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var client = new HttpClient();
            VennSpaceDatasetLoader.Source source = await VennSpaceDatasetLoader.LoadAsync(client, cache,
                "clinc", "clinc/clinc_oos", "8e951f061d8a5bedeaec359c02de3185e8c3359a", "plus", "intent", CancellationToken.None);
            Assert.Equal(1_250, source.OutOfScope);
            Assert.Equal(20_750, source.Train.Count + source.Test.Count + source.Duplicates + source.OutOfScope);
            Assert.All(source.Train.Concat(source.Test), row => Assert.Equal(row.Sha256, VennSpaceDatasetLoader.TextHash(row.Text)));
        }
        finally
        {
            if (Directory.Exists(cache)) Directory.Delete(cache, recursive: true);
        }
    }
}
