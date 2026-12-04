using System.Data;
using System.Data.Common;
using System.Globalization;

namespace VennNet;

/// <summary>Searches a caller-owned PostgreSQL/pgvector connection for nearest outcome cases.</summary>
/// <remarks>The connection remains caller-owned and must be open during searches.</remarks>
public sealed class PgVectorOutcomeAdapter : IOutcomeAdapter
{
    private readonly DbConnection _connection;
    private readonly string _table;
    private readonly string _id;
    private readonly string _vector;
    private readonly string _option;
    private readonly string _outcome;

    /// <summary>Create an adapter over a table with ID, vector, option and outcome columns.</summary>
    public PgVectorOutcomeAdapter(DbConnection connection, string table, VectorTag tag,
        string idColumn = "id", string vectorColumn = "embedding", string optionColumn = "option",
        string outcomeColumn = "outcome")
    {
        _connection = connection ?? throw new ArgumentNullException(nameof(connection));
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        _table = QuoteIdentifier(table, nameof(table));
        _id = QuoteIdentifier(idColumn, nameof(idColumn));
        _vector = QuoteIdentifier(vectorColumn, nameof(vectorColumn));
        _option = QuoteIdentifier(optionColumn, nameof(optionColumn));
        _outcome = QuoteIdentifier(outcomeColumn, nameof(outcomeColumn));
    }

    /// <inheritdoc />
    public VectorTag Tag { get; }

    /// <inheritdoc />
    public string ReadAfterWrite => "app connection transaction visibility; snapshot isolation may hide external writes";

    /// <inheritdoc />
    public string Distance => "squared_l2";

    /// <inheritdoc />
    public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(options);
        if (exactMatch) throw new NotSupportedException("pgvector does not implement exact-key utility overrides.");
        if (_connection.State != ConnectionState.Open)
            throw new InvalidOperationException("The caller-owned PostgreSQL connection must be open.");
        if (queries.Count is < 1 or > 128) throw new ArgumentOutOfRangeException(nameof(queries));
        if (options.Count is < 1 or > 256 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be distinct, nonempty, and cannot be 'none'.", nameof(options));
        if (k is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(k));
        if (filters is { Count: > 32 }) throw new ArgumentException("At most 32 metadata filters are supported.", nameof(filters));

        string filterSql = string.Empty;
        var filterValues = new List<object?>();
        if (filters is not null)
        {
            int filterIndex = 0;
            foreach ((string key, object? value) in filters)
            {
                string column = QuoteIdentifier(key, nameof(filters));
                object? filterValue = ValidateFilterValue(value);
                if (filterValue is null) filterSql += $" AND {column} IS NULL";
                else
                {
                    filterSql += $" AND {column} IS NOT DISTINCT FROM @filter{filterIndex++}";
                    filterValues.Add(filterValue);
                }
            }
        }

        string[] vectorLiterals = queries.Select(query =>
        {
            float[] vector = VectorMath.ValidateAndCopy(query, Tag.Dimensions, nameof(queries));
            return "[" + string.Join(',', vector.Select(value => value.ToString("R", CultureInfo.InvariantCulture))) + "]";
        }).ToArray();
        string sql = $"SELECT {_id}, {_outcome}, ({_vector} <-> CAST(@query AS vector))^2 " +
            $"FROM {_table} WHERE {_option} = @option{filterSql} " +
            $"ORDER BY {_vector} <-> CAST(@query AS vector) LIMIT @limit";
        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(options.Count, StringComparer.Ordinal);
        foreach (string option in options)
        {
            var rows = new IReadOnlyList<OutcomeEvidence>[queries.Count];
            for (int queryIndex = 0; queryIndex < queries.Count; queryIndex++)
            {
                using DbCommand command = _connection.CreateCommand();
                command.CommandText = sql;
                AddParameter(command, "@query", vectorLiterals[queryIndex]);
                AddParameter(command, "@option", option);
                for (int i = 0; i < filterValues.Count; i++) AddParameter(command, $"@filter{i}", filterValues[i]!);
                AddParameter(command, "@limit", k);
                using DbDataReader reader = command.ExecuteReader();
                var evidence = new List<OutcomeEvidence>(k);
                while (reader.Read())
                {
                    if (reader.IsDBNull(0) || reader.IsDBNull(1) || reader.IsDBNull(2))
                        throw new InvalidDataException("pgvector returned a null ID, outcome or distance.");
                    string id = Convert.ToString(reader.GetValue(0), CultureInfo.InvariantCulture)
                        ?? throw new InvalidDataException("pgvector returned an invalid ID.");
                    double outcome = Convert.ToDouble(reader.GetValue(1), CultureInfo.InvariantCulture);
                    double distance = Convert.ToDouble(reader.GetValue(2), CultureInfo.InvariantCulture);
                    if (!double.IsFinite(outcome) || !double.IsFinite(distance) || distance < 0)
                        throw new InvalidDataException("pgvector returned non-finite or negative evidence values.");
                    evidence.Add(new OutcomeEvidence(id, outcome, distance));
                }
                rows[queryIndex] = evidence;
            }
            result.Add(option, rows);
        }
        return result;
    }

    private static void AddParameter(DbCommand command, string name, object value)
    {
        DbParameter parameter = command.CreateParameter();
        parameter.ParameterName = name;
        parameter.Value = value;
        command.Parameters.Add(parameter);
    }

    private static object? ValidateFilterValue(object? value) => value switch
    {
        null or string or bool or short or int or long => value,
        byte number => (short)number,
        sbyte number => (short)number,
        ushort number => (int)number,
        uint number => (long)number,
        ulong number => (decimal)number,
        float number when float.IsFinite(number) => number,
        double number when double.IsFinite(number) => number,
        _ => throw new ArgumentException("Filters must contain finite scalar values.", nameof(value)),
    };

    internal static string QuoteIdentifier(string value, string parameterName)
    {
        if (string.IsNullOrEmpty(value) || !(value[0] == '_' || IsAsciiLetter(value[0])) ||
            value.Skip(1).Any(character => character != '_' && !IsAsciiLetter(character) && !char.IsAsciiDigit(character)))
            throw new ArgumentException("Use simple SQL identifiers containing only ASCII letters, digits and underscores.", parameterName);
        return $"\"{value}\"";
    }

    private static bool IsAsciiLetter(char value) => value is >= 'a' and <= 'z' or >= 'A' and <= 'Z';
}
