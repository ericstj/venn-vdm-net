using Faiss.Cpu.Indexes.Flat;
using Faiss.Cpu.Indexes.Mapped;
using VennNet;
using Xunit;

namespace VennNetTests;

public class FaissAdapterTests
{
    [Fact]
    public void ReconstructsNativeIndexInStorageOrder()
    {
        using var index = new IndexFlatL2(VectorTag.Text.Dimensions);
        float[] flat = [.. Unit(0), .. Unit(1), .. Unit(2)];
        index.Add(3, flat);
        var adapter = new FaissAdapter(index, ["first", "second", "third"], [0.5, null, "third outcome"]);
        VectorBatch[] batches = adapter.Batches(2).ToArray();
        Assert.Equal(2, batches.Length);
        Assert.Equal(["first", "second"], batches[0].Ids);
        Assert.Equal(Unit(1), batches[0].Vectors[1]);
        Assert.Equal([0.5, null], batches[0].Outcomes);
        Assert.Equal(["third"], batches[1].Ids);
        Assert.Equal(Unit(2), batches[1].Vectors[0]);
        Assert.Equal("third outcome", batches[1].Outcomes[0]);
        Assert.True(batches[0].Tag.Matches(VectorTag.Text));
    }

    [Fact]
    public void RejectsMismatchedRowsAndInvalidVectors()
    {
        using var wrong = new IndexFlatL2(3);
        Assert.Throws<ArgumentException>(() => new FaissAdapter(wrong, []));
        using var mapped = new IndexIDMap2<IndexFlatL2>(new IndexFlatL2(VectorTag.Text.Dimensions), takeOwnership: true);
        Assert.Throws<ArgumentException>(() => new FaissAdapter(mapped, []));
        using var index = new IndexFlatL2(VectorTag.Text.Dimensions);
        index.Add(1, Unit(0));
        Assert.Throws<ArgumentException>(() => new FaissAdapter(index, []));
        Assert.Throws<ArgumentException>(() => new FaissAdapter(index, ["id"], []));
        var adapter = new FaissAdapter(index, ["id"]);
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Batches(0));
        index.Add(1, Unit(1));
        Assert.Throws<ArgumentException>(() => adapter.Batches().ToArray());

        using var zero = new IndexFlatL2(VectorTag.Text.Dimensions);
        zero.Add(1, new float[VectorTag.Text.Dimensions]);
        Assert.Throws<InvalidDataException>(() => new FaissAdapter(zero, ["id"]).Batches().ToArray());
    }

    [Fact]
    public void SearchesNativeOutcomeIndexesWithPrefiltersAndExactKeys()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "test", 3, "state");
        using var a = new IndexFlatL2(3);
        using var b = new IndexFlatL2(3);
        a.Add(3, [1f, 0f, 0f, 1f, 0.5f, 0f, 1f, 1f, 0f]);
        b.Add(1, [1f, 0f, 0f]);
        IReadOnlyDictionary<string, object?>[] metadata =
        [
            new Dictionary<string, object?> { ["group"] = "other", ["rank"] = 2L },
            new Dictionary<string, object?> { ["group"] = "one", ["rank"] = 2L },
            new Dictionary<string, object?> { ["group"] = "one", ["rank"] = 3L },
        ];
        string key = FaissOutcomeAdapter.ExactKey([1f, 0f, 0f]);
        Assert.Equal("602c61866d1f7c4c30742b290c29f601b610a2e8b5bd43b547fc0ac6cc823555", key);
        var partition = new FaissOutcomePartition(a, ["a0", "a1", "a2"], [9, 5, 1], metadata,
            new Dictionary<string, int> { [key] = 2 });
        var adapter = new FaissOutcomeAdapter(new Dictionary<string, FaissOutcomePartition>
        {
            ["a"] = partition,
            ["b"] = new(b, ["b0"], [3]),
        }, tag, float16Queries: true);

        var raw = adapter.Search([[1, 0, 0], [1, 1, 0]], ["a", "b", "missing"], 2);
        Assert.Equal(["a0", "a1"], raw["a"][0].Select(item => item.Id));
        Assert.Equal(0, raw["a"][0][0].Distance);
        Assert.Single(raw["b"][0]);
        Assert.Empty(raw["missing"][0]);
        Assert.Equal("a2", raw["a"][1][0].Id);
        float rounded = (float)(Half)0.10001f;
        double quantizedDistance = adapter.Search([[1, 0.10001f, 0]], ["a"], 1)["a"][0][0].Distance;
        Assert.InRange(Math.Abs(quantizedDistance - rounded * rounded), 0, 1e-8);

        var filter = new Dictionary<string, object?> { ["group"] = "one", ["rank"] = 2.0 };
        var filtered = adapter.Search([[1, 0, 0]], ["a"], 1, filter, exactMatch: true);
        Assert.Equal("a1", filtered["a"][0][0].Id);
        Assert.Equal(0.25, filtered["a"][0][0].Distance);
        var exact = adapter.Search([[1, 0, 0]], ["a"], 2, exactMatch: true);
        Assert.Single(exact["a"][0]);
        Assert.Equal("a2", exact["a"][0][0].Id);
        Assert.Equal(0, exact["a"][0][0].Distance);
        OutcomeResult decision = new OutcomeAdapterService(adapter).Decide([1, 0, 0], tag, ["a", "b"], k: 1);
        Assert.Equal("a", decision.Answer);
        Assert.Equal("a0", decision.Options["a"].EvidenceIds[0]);
        Assert.Throws<ArgumentException>(() => adapter.Search([[1, 0, 0]], ["b"], 1, filter));
        Assert.Throws<ArgumentException>(() => new FaissOutcomeAdapter(new Dictionary<string, FaissOutcomePartition>(), tag)
            .Search([[1, 0, 0]], ["a"], 1, exactMatch: true));
        a.Add(1, [1f, 2f, 0f]);
        Assert.Throws<ArgumentException>(() => adapter.Search([[1, 0, 0]], ["a"], 1));
    }

    [Fact]
    public void ValidatesNativeOutcomeMetricAndFloat16Keys()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "test", 3, "state");
        using var ip = new IndexFlatIP(3);
        ip.Add(1, [1f, 0f, 0f]);
        var adapter = new FaissOutcomeAdapter(new Dictionary<string, FaissOutcomePartition> { ["a"] = new(ip, ["id"], [1]) }, tag);
        Assert.Throws<ArgumentException>(() => adapter.Search([[1, 0, 0]], ["a"], 1));
        Assert.Throws<ArgumentException>(() => FaissOutcomeAdapter.ExactKey([float.MaxValue]));
        Assert.Equal(FaissOutcomeAdapter.ExactKey([1f, 0.10001f, 0f]), FaissOutcomeAdapter.ExactKey([1f, (float)(Half)0.10001f, 0f]));
    }

    private static float[] Unit(int dimension)
    {
        var result = new float[VectorTag.Text.Dimensions];
        result[dimension] = 1;
        return result;
    }
}
