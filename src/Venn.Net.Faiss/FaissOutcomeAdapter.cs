using System.Buffers.Binary;
using System.Security.Cryptography;
using Faiss.Cpu.Indexes.Flat;
using Faiss.Cpu.Interfaces;
using Faiss.Models;

namespace VennNet;

/// <summary>Caller-owned FAISS index and parallel case data for one option.</summary>
public sealed record FaissOutcomePartition(IReconstructFloatIndex Index, IReadOnlyList<string> Ids,
    IReadOnlyList<double> Outcomes, IReadOnlyList<IReadOnlyDictionary<string, object?>>? Metadata = null,
    IReadOnlyDictionary<string, int>? ExactPositions = null);

/// <summary>Searches caller-owned, sequential-ID FAISS indexes and parallel outcome data.</summary>
/// <remarks>The caller must serialize changes to indexes and lists with searches.</remarks>
public sealed class FaissOutcomeAdapter : IOutcomeAdapter
{
    private readonly IReadOnlyDictionary<string, FaissOutcomePartition> _partitions;
    private readonly bool _float16Queries;

    /// <summary>Create an adapter over L2 indexes; optionally quantize query keys to float16.</summary>
    public FaissOutcomeAdapter(IReadOnlyDictionary<string, FaissOutcomePartition> partitions, VectorTag tag, bool float16Queries = false)
    {
        _partitions = partitions ?? throw new ArgumentNullException(nameof(partitions));
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        _float16Queries = float16Queries;
    }

    /// <summary>The representation stored by the indexes.</summary>
    public VectorTag Tag { get; }
    /// <summary>FAISS reports squared Euclidean distances.</summary>
    public string Distance => "squared_l2";
    /// <summary>Completed writes are visible when the caller serializes access.</summary>
    public string ReadAfterWrite => "immediate in-process; caller serializes reads and writes";

    /// <summary>Return the lowercase SHA-256 of the little-endian float16 key for an exact-position map.</summary>
    public static string ExactKey(ReadOnlySpan<float> vector)
    {
        if (vector.IsEmpty) throw new ArgumentException("Vectors cannot be empty.", nameof(vector));
        byte[] bytes = new byte[checked(vector.Length * sizeof(ushort))];
        for (int i = 0; i < vector.Length; i++)
        {
            Half value = (Half)vector[i];
            if (!float.IsFinite(vector[i]) || !Half.IsFinite(value))
                throw new ArgumentException("Exact keys must be representable as float16.", nameof(vector));
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * sizeof(ushort)), BitConverter.HalfToUInt16Bits(value));
        }
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    /// <summary>Search each option, applying metadata equality filters before nearest-neighbor selection.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(options);
        if (queries.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(queries));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        if (filters is not null) OutcomeStore.ValidateFilters(filters);
        if (exactMatch && !_float16Queries) throw new ArgumentException("Exact-key overrides require float16 query keys.", nameof(exactMatch));

        float[] flatQueries = new float[checked(queries.Count * Tag.Dimensions)];
        for (int row = 0; row < queries.Count; row++)
        {
            float[] vector = VectorMath.ValidateAndCopy(queries[row], Tag.Dimensions, nameof(queries));
            for (int i = 0; i < vector.Length; i++)
            {
                if (_float16Queries)
                {
                    vector[i] = (float)(Half)vector[i];
                    if (!float.IsFinite(vector[i])) throw new ArgumentException("Query keys must be representable as float16.", nameof(queries));
                }
                flatQueries[row * Tag.Dimensions + i] = vector[i];
            }
        }

        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(StringComparer.Ordinal);
        foreach (string option in options)
        {
            var rows = new IReadOnlyList<OutcomeEvidence>[queries.Count];
            Array.Fill(rows, Array.Empty<OutcomeEvidence>());
            result.Add(option, rows);
            if (!_partitions.TryGetValue(option, out FaissOutcomePartition? partition)) continue;
            Validate(partition, filters is { Count: > 0 });
            if (partition.Ids.Count == 0) continue;

            int[]? positions = null;
            using IndexFlatL2? subset = filters is { Count: > 0 } ? new IndexFlatL2(Tag.Dimensions) : null;
            IReconstructFloatIndex search = partition.Index;
            if (subset is not null)
            {
                positions = Enumerable.Range(0, partition.Ids.Count)
                    .Where(i => OutcomeStore.Matches(partition.Metadata![i], filters!)).ToArray();
                if (positions.Length == 0) continue;
                var vectors = new float[checked(positions.Length * Tag.Dimensions)];
                for (int i = 0; i < positions.Length; i++)
                    partition.Index.Reconstruct(positions[i]).CopyTo(vectors, i * Tag.Dimensions);
                subset.Add(positions.Length, vectors);
                search = subset;
            }

            int count = Math.Min(k, (int)search.TotalCount);
            var distances = new float[checked(queries.Count * count)];
            var labels = new long[distances.Length];
            search.Search(queries.Count, flatQueries, count, distances, labels);
            for (int row = 0; row < queries.Count; row++)
            {
                if (exactMatch && partition.ExactPositions is not null &&
                    partition.ExactPositions.TryGetValue(ExactKey(flatQueries.AsSpan(row * Tag.Dimensions, Tag.Dimensions)), out int exact))
                {
                    if ((uint)exact >= (uint)partition.Ids.Count) throw new InvalidDataException("Invalid FAISS exact-key position.");
                    if (positions is null || Array.IndexOf(positions, exact) >= 0)
                    {
                        rows[row] = [Evidence(partition, exact, 0)];
                        continue;
                    }
                }
                var neighbors = new List<OutcomeEvidence>(count);
                for (int i = 0; i < count; i++)
                {
                    int slot = row * count + i;
                    if (labels[slot] < 0) continue;
                    if (labels[slot] >= (positions?.Length ?? partition.Ids.Count) || !float.IsFinite(distances[slot]))
                        throw new InvalidDataException("FAISS returned an invalid neighbor.");
                    int position = positions is null ? (int)labels[slot] : positions[(int)labels[slot]];
                    neighbors.Add(Evidence(partition, position, Math.Max(0, distances[slot])));
                }
                rows[row] = neighbors;
            }
        }
        return result;
    }

    private void Validate(FaissOutcomePartition partition, bool filtered)
    {
        if (partition is null || partition.Index is null || partition.Ids is null || partition.Outcomes is null ||
            partition.Index.Dimensions != Tag.Dimensions || partition.Index.Metric != MetricType.L2 ||
            partition.Index is not IIDSequentialFloatIndex || partition.Index is IIDMappedFloatIndex ||
            partition.Index.TotalCount != partition.Ids.Count || partition.Outcomes.Count != partition.Ids.Count ||
            filtered && (partition.Metadata is null || partition.Metadata.Count != partition.Ids.Count))
            throw new ArgumentException("FAISS dimensions, L2 metric, positional keys, IDs and outcomes must agree.");
        if (filtered && partition.Metadata!.Any(value => value is null))
            throw new ArgumentException("Filtered FAISS reads require metadata for every row.");
    }

    private static OutcomeEvidence Evidence(FaissOutcomePartition partition, int position, double distance)
    {
        string id = partition.Ids[position] ?? throw new InvalidDataException("FAISS row IDs cannot be null.");
        double outcome = partition.Outcomes[position];
        if (!double.IsFinite(outcome)) throw new InvalidDataException("FAISS outcomes must be finite.");
        return new OutcomeEvidence(id, outcome, distance);
    }
}
