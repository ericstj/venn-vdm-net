using System.Globalization;
using lancedb;

namespace VennNet;

/// <summary>Searches a caller-owned LanceDB table for per-option outcome evidence.</summary>
/// <remarks>The caller must keep the table open and serialize checkout or mutation with searches.</remarks>
public sealed class LanceDBOutcomeAdapter : IOutcomeAdapter
{
    private readonly Table _table;
    private readonly string _id, _vector, _option, _outcome;

    /// <summary>Create an adapter for an application-owned LanceDB table.</summary>
    public LanceDBOutcomeAdapter(Table table, VectorTag tag, string idColumn = "id", string vectorColumn = "vector",
        string optionColumn = "option", string outcomeColumn = "outcome")
    {
        _table = table ?? throw new ArgumentNullException(nameof(table));
        Tag = tag ?? throw new ArgumentNullException(nameof(tag));
        _id = Identifier(idColumn);
        _vector = Identifier(vectorColumn);
        _option = Identifier(optionColumn);
        _outcome = Identifier(outcomeColumn);
    }

    /// <summary>The representation stored by the table.</summary>
    public VectorTag Tag { get; }
    /// <summary>LanceDB's L2 distance is squared Euclidean distance.</summary>
    public string Distance => "squared_l2";
    /// <summary>Each search checks out the latest table version before querying.</summary>
    public string ReadAfterWrite => "fresh query on the app's table after completed writes; checkout_latest before reads";

    /// <summary>Search each option with equality prefilters applied before L2 nearest-neighbor selection.</summary>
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
        if (exactMatch) throw new NotSupportedException("LanceDB does not implement exact-key utility overrides.");
        if (filters is not null) OutcomeStore.ValidateFilters(filters);
        float[][] vectors = queries.Select(query => VectorMath.ValidateAndCopy(query, Tag.Dimensions, nameof(queries))).ToArray();
        string[] conditions = filters?.Select(pair => Predicate(Identifier(pair.Key), pair.Value)).ToArray() ?? [];

        _table.CheckoutLatest().GetAwaiter().GetResult();
        var result = new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>(StringComparer.Ordinal);
        foreach (string option in options)
        {
            string where = string.Join(" AND ", new[] { Predicate(_option, option) }.Concat(conditions));
            var rows = new IReadOnlyList<OutcomeEvidence>[vectors.Length];
            result.Add(option, rows);
            for (int i = 0; i < vectors.Length; i++)
            {
                using Query root = _table.Query();
                using VectorQuery search = root.NearestTo(vectors[i]).Column(_vector).DistanceType(DistanceType.L2)
                    .Where(where).Limit(k).Select([_id, _outcome]);
                IReadOnlyList<Dictionary<string, object?>> records = search.ToList().GetAwaiter().GetResult();
                rows[i] = records.Select(ReadEvidence).ToArray();
            }
        }
        return result;
    }

    private OutcomeEvidence ReadEvidence(Dictionary<string, object?> row)
    {
        if (!row.TryGetValue(_id, out object? id) || id is not (string or byte or sbyte or short or ushort or int or uint or long or ulong) ||
            !row.TryGetValue(_outcome, out object? outcome) || !TryNumber(outcome, out double value) ||
            !row.TryGetValue("_distance", out object? distance) || !TryNumber(distance, out double d) || d < 0)
            throw new InvalidDataException("LanceDB returned invalid outcome evidence.");
        return new OutcomeEvidence(Convert.ToString(id, CultureInfo.InvariantCulture)!, value, d);
    }

    private static bool TryNumber(object? value, out double number)
    {
        if (value is byte or sbyte or short or ushort or int or uint or long or ulong or float or double)
        {
            number = Convert.ToDouble(value, CultureInfo.InvariantCulture);
            return double.IsFinite(number);
        }
        number = 0;
        return false;
    }

    private static string Identifier(string value)
    {
        PgVectorOutcomeAdapter.QuoteIdentifier(value, nameof(value));
        return value;
    }

    private static string Predicate(string column, object? value)
    {
        string quoted = "`" + Identifier(column) + "`";
        string literal = value switch
        {
            null => "IS NULL",
            string text => "= '" + text.Replace("'", "''", StringComparison.Ordinal) + "'",
            bool boolean => boolean ? "= true" : "= false",
            IFormattable number => "= " + number.ToString(null, CultureInfo.InvariantCulture),
            _ => throw new ArgumentException("Unsupported filter value.", nameof(value)),
        };
        return quoted + " " + literal;
    }
}
