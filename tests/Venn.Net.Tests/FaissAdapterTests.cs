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

    private static float[] Unit(int dimension)
    {
        var result = new float[VectorTag.Text.Dimensions];
        result[dimension] = 1;
        return result;
    }
}
