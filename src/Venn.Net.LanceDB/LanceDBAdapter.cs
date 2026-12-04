using System.Globalization;
using Apache.Arrow;
using Apache.Arrow.Types;
using lancedb;

namespace VennNet;

/// <summary>Streams pinned text vectors from a caller-owned LanceDB table.</summary>
/// <remarks>The caller must keep the table open and serialize mutations with enumeration.</remarks>
public sealed class LanceDBAdapter
{
    private readonly lancedb.Table _table;
    private readonly string _id, _vector;
    private readonly string? _outcome;

    /// <summary>Create a reader for a table containing pinned venn-1 text vectors.</summary>
    public LanceDBAdapter(lancedb.Table table, string idColumn = "id", string vectorColumn = "vector", string? outcomeColumn = null)
    {
        _table = table ?? throw new ArgumentNullException(nameof(table));
        _id = Identifier(idColumn);
        _vector = Identifier(vectorColumn);
        _outcome = outcomeColumn is null ? null : Identifier(outcomeColumn);
    }

    /// <summary>Stream batches of at most 65,536 vectors in table scan order.</summary>
    public IEnumerable<VectorBatch> Batches(int batchSize = 1024)
    {
        if (batchSize is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return Enumerate();

        IEnumerable<VectorBatch> Enumerate()
        {
            string[] columns = _outcome is null ? [_id, _vector] : [_id, _vector, _outcome];
            using Query query = _table.Query().Select(columns);
            using AsyncRecordBatchReader reader = query.ToBatches(maxBatchLength: batchSize).GetAwaiter().GetResult();
            IAsyncEnumerator<RecordBatch> enumerator = reader.GetAsyncEnumerator();
            try
            {
                while (enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult())
                {
                    using RecordBatch batch = enumerator.Current;
                    IArrowArray idsColumn = batch.Column(_id);
                    IArrowArray vectorsColumn = batch.Column(_vector);
                    IArrowArray? outcomesColumn = _outcome is null ? null : batch.Column(_outcome);
                    var ids = new string[batch.Length];
                    var vectors = new float[batch.Length][];
                    var outcomes = new object?[batch.Length];
                    for (int i = 0; i < batch.Length; i++)
                    {
                        object? id = Scalar(idsColumn, i);
                        if (id is not (string or byte or sbyte or short or ushort or int or uint or long or ulong))
                            throw new InvalidDataException("LanceDB returned an invalid ID.");
                        ids[i] = Convert.ToString(id, CultureInfo.InvariantCulture)!;
                        vectors[i] = Vector(vectorsColumn, i);
                        outcomes[i] = outcomesColumn is null ? null : Scalar(outcomesColumn, i);
                    }
                    if (ids.Length > 0) yield return new VectorBatch(ids, vectors, outcomes);
                }
            }
            finally
            {
                enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult();
            }
        }
    }

    private static string Identifier(string value)
    {
        PgVectorOutcomeAdapter.QuoteIdentifier(value, nameof(value));
        return value;
    }

    private static float[] Vector(IArrowArray array, int index)
    {
        if (array.IsNull(index)) throw new InvalidDataException("LanceDB returned a null vector.");
        (IArrowArray values, int offset, int length) = array switch
        {
            FixedSizeListArray fixedList => (fixedList.Values,
                (fixedList.Offset + index) * ((FixedSizeListType)fixedList.Data.DataType).ListSize,
                ((FixedSizeListType)fixedList.Data.DataType).ListSize),
            ListArray list => (list.Values, list.ValueOffsets[index], list.GetValueLength(index)),
            _ => throw new InvalidDataException("LanceDB returned an unsupported vector column."),
        };
        if (length != VectorTag.Text.Dimensions) throw new InvalidDataException("LanceDB returned an invalid vector dimension.");
        var vector = new float[length];
        for (int i = 0; i < vector.Length; i++)
        {
            vector[i] = values switch
            {
                FloatArray floats => floats.GetValue(offset + i) ?? throw new InvalidDataException("LanceDB returned a null vector component."),
                DoubleArray doubles => (float)(doubles.GetValue(offset + i) ?? throw new InvalidDataException("LanceDB returned a null vector component.")),
                _ => throw new InvalidDataException("LanceDB returned an unsupported vector component type."),
            };
        }
        try { return VectorMath.ValidateAndCopy(vector, VectorTag.Text.Dimensions, "vector"); }
        catch (ArgumentException error) { throw new InvalidDataException("LanceDB returned an invalid vector.", error); }
    }

    private static object? Scalar(IArrowArray array, int index)
    {
        if (array.IsNull(index)) return null;
        return array switch
        {
            StringArray a => a.GetString(index),
            LargeStringArray a => a.GetString(index),
            BooleanArray a => a.GetValue(index),
            Int8Array a => a.GetValue(index),
            Int16Array a => a.GetValue(index),
            Int32Array a => a.GetValue(index),
            Int64Array a => a.GetValue(index),
            UInt8Array a => a.GetValue(index),
            UInt16Array a => a.GetValue(index),
            UInt32Array a => a.GetValue(index),
            UInt64Array a => a.GetValue(index),
            FloatArray a => a.GetValue(index),
            DoubleArray a => a.GetValue(index),
            _ => throw new InvalidDataException("LanceDB returned an unsupported scalar column."),
        };
    }
}
