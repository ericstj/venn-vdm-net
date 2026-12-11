using VennNet;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennServingEmbeddingCacheTests
{
    [Fact]
    public void TextKeysMatchUpstreamAndPersistHalfVectors()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-serving-cache-" + Guid.NewGuid().ToString("N"));
        string path = Path.Combine(directory, "cache.sqlite");
        try
        {
            const string text = "move my appointment";
            string key = VennServingEmbeddingCache.TextKey(text, EmbeddingPrompt.Classification);
            Assert.Equal("cc7e09be47a0afb7441c4ccb7dd1127bbe49a427f545a97df6634fb1188733f7", key);
            Assert.Equal("e3e2d24a9eb3eb18e1c8bf705e6746f3fb90b8f5b8d66f2dbbea2d0b54053317",
                VennServingEmbeddingCache.TextKey("café 🧠", EmbeddingPrompt.Classification));
            Assert.NotEqual(key, VennServingEmbeddingCache.TextKey(text, EmbeddingPrompt.SentenceSimilarity));

            int calls = 0;
            var firstCache = new VennServingEmbeddingCache(path);
            float[][] first = firstCache.Encode([text, text], [key, key], missing =>
            {
                calls++;
                Assert.Single(missing);
                Assert.Equal(text, missing[0]);
                return [Vector(0.6f, 0.8f)];
            }, CancellationToken.None);
            Assert.Equal(1, calls);
            Assert.Equal(first[0], first[1]);
            Assert.NotSame(first[0], first[1]);

            var reopenedCache = new VennServingEmbeddingCache(path);
            float[][] second = reopenedCache.Encode([text], [key], _ => throw new InvalidOperationException("Expected a persisted cache hit."), CancellationToken.None);
            Assert.Equal(1, calls);
            Assert.True(VectorMath.Dot(second[0], Vector(0.6f, 0.8f)) > 0.99999f);
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void MediaKeysSeparateKindAndFrames()
    {
        byte[] content = [1, 2, 3];
        string image = VennServingEmbeddingCache.MediaKey("image", content);
        Assert.Equal("7a4eea798f4e3009f366138e08100d0ea1c4556c1430086cd684d7ae78ef6d03", image);
        Assert.NotEqual(image, VennServingEmbeddingCache.MediaKey("audio", content));
        Assert.NotEqual(image, VennServingEmbeddingCache.FrameKey(2, 2, "image-default", content));
    }

    [Fact]
    public void Persists2304DimensionalFrameVectors()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-serving-cache-" + Guid.NewGuid().ToString("N"));
        string path = Path.Combine(directory, "cache.sqlite");
        byte[] frame = new byte[3 * 3 * 3];
        string key = VennServingEmbeddingCache.FrameKey(3, 3, "image-thirds-70", frame);
        try
        {
            var firstCache = new VennServingEmbeddingCache(path);
            float[] first = firstCache.Encode([frame], [key], _ => [Vector(0.6f, 0.8f, 2304)], CancellationToken.None)[0];
            Assert.Equal(2304, first.Length);

            var reopenedCache = new VennServingEmbeddingCache(path);
            float[] second = reopenedCache.Encode([frame], [key], _ => throw new InvalidOperationException("Expected a persisted cache hit."), CancellationToken.None)[0];
            Assert.Equal(2304, second.Length);
            Assert.True(VectorMath.Dot(second, first) > 0.99999f);
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task CacheHitsAreNotBlockedByConcurrentInference()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-serving-cache-" + Guid.NewGuid().ToString("N"));
        string path = Path.Combine(directory, "cache.sqlite");
        try
        {
            var cache = new VennServingEmbeddingCache(path);
            string hitKey = VennServingEmbeddingCache.TextKey("cached", EmbeddingPrompt.Classification);
            string missKey = VennServingEmbeddingCache.TextKey("uncached", EmbeddingPrompt.Classification);
            cache.Encode(["cached"], [hitKey], _ => [Vector(0.6f, 0.8f)], CancellationToken.None);

            using var inferenceStarted = new ManualResetEventSlim();
            using var finishInference = new ManualResetEventSlim();
            Task<float[][]> miss = Task.Run(() => cache.Encode(["uncached"], [missKey], _ =>
            {
                inferenceStarted.Set();
                if (!finishInference.Wait(TimeSpan.FromSeconds(10))) throw new TimeoutException("Timed out waiting to finish inference.");
                return [Vector(0.6f, 0.8f)];
            }, CancellationToken.None));

            try
            {
                Assert.True(inferenceStarted.Wait(TimeSpan.FromSeconds(5)));
                float[][] hit = await Task.Run(() => cache.Encode(["cached"], [hitKey],
                    _ => throw new InvalidOperationException("Expected a cache hit."), CancellationToken.None))
                    .WaitAsync(TimeSpan.FromSeconds(2));
                Assert.Equal(768, hit[0].Length);
            }
            finally
            {
                finishInference.Set();
                await miss;
            }
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [SkippableFact]
    public void ServerReadersUsePersistedTextCacheBeforeLoadingModel()
    {
        string? readerDirectory = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrWhiteSpace(readerDirectory), "Set VENN_READER_MODEL_DIR to exercise the serving cache with ONNX.");
        string directory = Path.Combine(Path.GetTempPath(), "venn-serving-reader-cache-" + Guid.NewGuid().ToString("N"));
        string database = Path.Combine(directory, "cache.sqlite");
        const string text = "move my appointment";
        try
        {
            float[] expected;
            using (var readers = new VennServerReaders(readerDirectory, database))
                expected = readers.EncodeText([text], EmbeddingPrompt.Classification, CancellationToken.None)[0];

            using var cachedReaders = new VennServerReaders(Path.Combine(directory, "missing-model"), database);
            float[] actual = cachedReaders.EncodeText([text], EmbeddingPrompt.Classification, CancellationToken.None)[0];
            Assert.Equal("idle", cachedReaders.State);
            Assert.True(VectorMath.Dot(actual, expected) > 0.99999f);
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    private static float[] Vector(float first, float second, int dimensions = 768)
    {
        var vector = new float[dimensions];
        vector[0] = first;
        vector[1] = second;
        return vector;
    }
}
