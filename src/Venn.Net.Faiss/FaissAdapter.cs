using Faiss.Cpu.Interfaces;

namespace VennNet;

/// <summary>Reads pinned text vectors from a caller-owned FAISS index in storage order.</summary>
/// <remarks>The index and parallel ID and outcome lists remain caller-owned; the caller must serialize reads and writes.</remarks>
public sealed class FaissAdapter
{
    private readonly IReconstructFloatIndex _index;
    private readonly IReadOnlyList<string> _ids;
    private readonly IReadOnlyList<object?>? _outcomes;

    /// <summary>Create a reader for a sequential-ID index with parallel IDs and optional outcomes.</summary>
    public FaissAdapter(IReconstructFloatIndex index, IReadOnlyList<string> ids, IReadOnlyList<object?>? outcomes = null)
    {
        _index = index ?? throw new ArgumentNullException(nameof(index));
        _ids = ids ?? throw new ArgumentNullException(nameof(ids));
        _outcomes = outcomes;
        Validate();
    }

    /// <summary>Reconstruct batches of up to 65,536 pinned vectors.</summary>
    public IEnumerable<VectorBatch> Batches(int batchSize = 1024)
    {
        if (batchSize is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return Enumerate();

        IEnumerable<VectorBatch> Enumerate()
        {
            Validate();
            int count = _ids.Count;
            for (int offset = 0; offset < count; offset += Math.Min(batchSize, count - offset))
            {
                Validate();
                if (_ids.Count != count) throw new InvalidOperationException("The FAISS index changed during enumeration.");
                int rows = Math.Min(batchSize, count - offset);
                float[] flat = _index.Reconstruct(offset, rows);
                if (flat.Length != rows * VectorTag.Text.Dimensions) throw new InvalidDataException("FAISS returned an invalid vector batch.");
                var vectors = new float[rows][];
                var ids = new string[rows];
                var outcomes = new object?[rows];
                for (int i = 0; i < rows; i++)
                {
                    ids[i] = _ids[offset + i] ?? throw new InvalidDataException("FAISS row IDs cannot be null.");
                    outcomes[i] = _outcomes?[offset + i];
                    try { vectors[i] = VectorMath.ValidateAndCopy(flat.AsSpan(i * VectorTag.Text.Dimensions, VectorTag.Text.Dimensions), VectorTag.Text.Dimensions, "vector"); }
                    catch (ArgumentException error) { throw new InvalidDataException("FAISS returned an invalid vector.", error); }
                }
                yield return new VectorBatch(ids, vectors, outcomes);
            }
        }
    }

    private void Validate()
    {
        if (_index.Dimensions != VectorTag.Text.Dimensions || _index.TotalCount != _ids.Count ||
            _outcomes is not null && _outcomes.Count != _ids.Count || _index is not IIDSequentialFloatIndex ||
            _index is IIDMappedFloatIndex)
            throw new ArgumentException("FAISS dimensions, positional keys, IDs and outcomes must match the pinned text profile.");
    }
}
