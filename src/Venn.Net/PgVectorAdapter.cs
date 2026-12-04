using System.Data;
using System.Data.Common;
using System.Globalization;
using System.Text.Json;

namespace VennNet;

/// <summary>Streams pinned text vectors from a caller-owned PostgreSQL/pgvector connection.</summary>
/// <remarks>The connection remains caller-owned and must stay open throughout enumeration.</remarks>
public sealed class PgVectorAdapter
{
    private readonly DbConnection _connection;
    private readonly string _query;
    private readonly bool _hasOutcome;

    /// <summary>Create a reader for a table containing pinned venn-1 text vectors.</summary>
    public PgVectorAdapter(DbConnection connection, string table, string idColumn = "id",
        string vectorColumn = "embedding", string? outcomeColumn = null)
    {
        _connection = connection ?? throw new ArgumentNullException(nameof(connection));
        string tableName = PgVectorOutcomeAdapter.QuoteIdentifier(table, nameof(table));
        string id = PgVectorOutcomeAdapter.QuoteIdentifier(idColumn, nameof(idColumn));
        string vector = PgVectorOutcomeAdapter.QuoteIdentifier(vectorColumn, nameof(vectorColumn));
        _hasOutcome = outcomeColumn is not null;
        string outcome = _hasOutcome ? ", " + PgVectorOutcomeAdapter.QuoteIdentifier(outcomeColumn!, nameof(outcomeColumn)) : "";
        _query = $"SELECT {id}, {vector}::text{outcome} FROM {tableName} ORDER BY {id}";
    }

    /// <summary>Enumerate table rows in ID order, yielding batches of at most 65,536 pinned vectors.</summary>
    public IEnumerable<VectorBatch> Batches(int batchSize = 1024)
    {
        if (batchSize is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return Enumerate();

        IEnumerable<VectorBatch> Enumerate()
        {
            if (_connection.State != ConnectionState.Open)
                throw new InvalidOperationException("The caller-owned PostgreSQL connection must be open.");
            using DbCommand command = _connection.CreateCommand();
            command.CommandText = _query;
            using DbDataReader reader = command.ExecuteReader(CommandBehavior.SequentialAccess);
            var ids = new List<string>(batchSize);
            var vectors = new List<float[]>(batchSize);
            var outcomes = new List<object?>(batchSize);
            while (reader.Read())
            {
                if (reader.IsDBNull(0)) throw new InvalidDataException("pgvector returned a null ID.");
                string id = Convert.ToString(reader.GetValue(0), CultureInfo.InvariantCulture)
                    ?? throw new InvalidDataException("pgvector returned an invalid ID.");
                if (reader.IsDBNull(1)) throw new InvalidDataException("pgvector returned a null vector.");
                float[]? vector;
                try { vector = JsonSerializer.Deserialize<float[]>(reader.GetString(1)); }
                catch (JsonException error) { throw new InvalidDataException("pgvector returned an invalid vector.", error); }
                try { vector = VectorMath.ValidateAndCopy(vector, VectorTag.Text.Dimensions, "vector"); }
                catch (ArgumentException error) { throw new InvalidDataException("pgvector returned an invalid vector.", error); }
                ids.Add(id);
                vectors.Add(vector);
                outcomes.Add(_hasOutcome && !reader.IsDBNull(2) ? reader.GetValue(2) : null);
                if (ids.Count == batchSize)
                {
                    yield return new VectorBatch(ids.ToArray(), vectors.ToArray(), outcomes.ToArray());
                    ids.Clear(); vectors.Clear(); outcomes.Clear();
                }
            }
            if (ids.Count > 0) yield return new VectorBatch(ids.ToArray(), vectors.ToArray(), outcomes.ToArray());
        }
    }
}

/// <summary>A batch of pinned text vectors and their application-owned IDs and optional outcomes.</summary>
public sealed record VectorBatch(IReadOnlyList<string> Ids, IReadOnlyList<float[]> Vectors, IReadOnlyList<object?> Outcomes)
{
    /// <summary>The pinned text vector representation.</summary>
    public VectorTag Tag => VectorTag.Text;
}
