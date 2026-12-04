using System.Collections;
using System.Data;
using System.Data.Common;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using Npgsql;
using VennNet;
using Xunit;

namespace VennNetTests;

public class PgVectorOutcomeAdapterTests
{
    private static readonly VectorTag Tag = new("experimental:test", new string('a', 40), "test", 2);

    [SkippableFact]
    public void StreamsLivePinnedVectorsInIdOrderAndReleasesReader()
    {
        string? connectionString = Environment.GetEnvironmentVariable("VENN_PGVECTOR_CONNECTION_STRING");
        Skip.If(string.IsNullOrEmpty(connectionString), "Set VENN_PGVECTOR_CONNECTION_STRING to a PostgreSQL database with pgvector installed.");
        using var connection = new NpgsqlConnection(connectionString);
        connection.Open();
        using (var setup = connection.CreateCommand())
        {
            setup.CommandText = """
                CREATE TEMP TABLE venn_test_vectors (id text, embedding vector, outcome text);
                INSERT INTO venn_test_vectors VALUES
                    ('c', array_fill(3::real, ARRAY[768])::vector, 'third'),
                    ('a', array_fill(1::real, ARRAY[768])::vector, 'first'),
                    ('b', array_fill(2::real, ARRAY[768])::vector, null);
                CREATE TEMP TABLE venn_test_bad_vectors (id text, embedding vector);
                INSERT INTO venn_test_bad_vectors VALUES ('bad', '[1,0]');
                """;
            setup.ExecuteNonQuery();
        }
        var adapter = new PgVectorAdapter(connection, "venn_test_vectors", outcomeColumn: "outcome");
        VectorBatch[] batches = adapter.Batches(2).ToArray();
        Assert.Equal(new[] { 2, 1 }, batches.Select(batch => batch.Ids.Count));
        Assert.Equal(new[] { "a", "b", "c" }, batches.SelectMany(batch => batch.Ids));
        Assert.Equal(new object?[] { "first", null, "third" }, batches.SelectMany(batch => batch.Outcomes));
        Assert.Same(VectorTag.Text, batches[0].Tag);
        Assert.Equal(768, batches[0].Vectors[0].Length);
        Assert.All(batches[0].Vectors[0], value => Assert.Equal(1, value));
        Assert.Throws<InvalidDataException>(() => new PgVectorAdapter(connection, "venn_test_bad_vectors").Batches().ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Batches(0));
        Assert.Throws<ArgumentException>(() => new PgVectorAdapter(connection, "x; DROP TABLE x"));
        using (IEnumerator<VectorBatch> iterator = adapter.Batches(1).GetEnumerator()) Assert.True(iterator.MoveNext());
        using var command = connection.CreateCommand();
        command.CommandText = "SELECT 1";
        Assert.Equal(1, command.ExecuteScalar());
    }

    [SkippableFact]
    public void SearchesLivePgVectorAndAnswersUsingFilteredEvidence()
    {
        string? connectionString = Environment.GetEnvironmentVariable("VENN_PGVECTOR_CONNECTION_STRING");
        Skip.If(string.IsNullOrEmpty(connectionString), "Set VENN_PGVECTOR_CONNECTION_STRING to a PostgreSQL database with pgvector installed.");
        using var connection = new NpgsqlConnection(connectionString);
        connection.Open();
        using (var setup = connection.CreateCommand())
        {
            setup.CommandText = """
                CREATE TEMP TABLE venn_test_cases (
                    id text, embedding vector(2), option text, outcome double precision,
                    region text, deleted boolean, count integer
                );
                INSERT INTO venn_test_cases VALUES
                    ('excluded', '[1,0]', 'a', 100, 'west', null, 3),
                    ('a1', '[1,0.1]', 'a', 2, 'east', null, 3),
                    ('a2', '[1,0.2]', 'a', 4, 'east', null, 3),
                    ('b1', '[1,0.05]', 'b', 5, 'east', null, 3),
                    ('deleted', '[1,0]', 'b', 50, 'east', true, 3);
                """;
            setup.ExecuteNonQuery();
        }
        var adapter = new PgVectorOutcomeAdapter(connection, "venn_test_cases", Tag);
        var filters = new Dictionary<string, object?> { ["region"] = "east", ["deleted"] = null, ["count"] = (ushort)3 };
        var neighbors = adapter.Search([new float[] { 1, 0 }, new float[] { 1, 0.2f }], ["a", "b"], 2, filters);
        Assert.Equal(new[] { "a1", "a2" }, neighbors["a"][0].Select(item => item.Id));
        Assert.Equal(new[] { "a2", "a1" }, neighbors["a"][1].Select(item => item.Id));
        Assert.Equal(0.01, neighbors["a"][0][0].Distance, 6);
        Assert.Equal(new[] { "b1" }, neighbors["b"][0].Select(item => item.Id));

        var service = new OutcomeAdapterService(adapter);
        OutcomeResult result = service.Decide([1, 0], Tag, ["a", "b"], k: 2, filters: filters, random: new Random(0));
        Assert.Equal("b", result.Answer);
        Assert.Equal("b", result.Action);
        Assert.Equal(3, result.Options["a"].Mean);
        Assert.Equal(1, result.Options["a"].Spread);
        Assert.Equal(1, result.ActionProbability);
        OutcomeResult minimum = service.Decide([1, 0], Tag, ["a", "b"], k: 2, minSupport: 2,
            filters: filters, minimize: true, random: new Random(0));
        Assert.Equal("a", minimum.Answer);
        Assert.False(minimum.Options["b"].Supported);
        Assert.Throws<NotSupportedException>(() => service.Decide([1, 0], Tag, ["a"], exactMatch: true));
    }

    [Fact]
    public void SearchesWithParameterizedPrefiltersAndReadsEvidence()
    {
        using var connection = new RecordingConnection();
        var adapter = new PgVectorOutcomeAdapter(connection, "cases", Tag);
        CultureInfo previous = CultureInfo.CurrentCulture;
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> results;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("fr-FR");
            results = adapter.Search([new float[] { 1, 0.25f }, new float[] { 0.5f, 1 }], ["a", "b"], 2,
                new Dictionary<string, object?> { ["region"] = "east' OR true --", ["deleted"] = null, ["count"] = (ushort)3 });
        }
        finally { CultureInfo.CurrentCulture = previous; }

        Assert.Equal(4, connection.Commands.Count);
        Assert.Equal("a-id", results["a"][0][0].Id);
        Assert.Equal(0.25, results["a"][0][0].Distance);
        Assert.Equal(4.5, results["b"][1][0].Outcome);
        foreach (var command in connection.Commands)
        {
            Assert.Contains("\"region\" IS NOT DISTINCT FROM @filter0", command.Sql);
            Assert.Contains("\"deleted\" IS NULL", command.Sql);
            Assert.Contains("\"count\" IS NOT DISTINCT FROM @filter1", command.Sql);
            Assert.Contains("ORDER BY \"embedding\" <-> CAST(@query AS vector) LIMIT @limit", command.Sql);
            Assert.DoesNotContain("east' OR true --", command.Sql);
            Assert.Equal("east' OR true --", command.Parameters["@filter0"]);
            Assert.Equal(3, command.Parameters["@filter1"]);
            Assert.Equal(2, command.Parameters["@limit"]);
        }
        Assert.Equal("[1,0.25]", connection.Commands[0].Parameters["@query"]);
        Assert.Equal("[0.5,1]", connection.Commands[1].Parameters["@query"]);
        Assert.Equal("b", connection.Commands[2].Parameters["@option"]);
    }

    [Fact]
    public void InvalidBatchIsRejectedBeforeAnyDatabaseCommand()
    {
        using var connection = new RecordingConnection();
        var adapter = new PgVectorOutcomeAdapter(connection, "cases", Tag);
        Assert.Throws<ArgumentException>(() => adapter.Search([new float[] { 1, 0 }, new float[] { 0, 0 }], ["a"], 2));
        Assert.Throws<ArgumentException>(() => adapter.Search([new float[] { 1, 0 }], ["a"], 2,
            new Dictionary<string, object?> { ["bad;--"] = 1 }));
        Assert.Empty(connection.Commands);
    }

    private sealed class RecordingConnection : DbConnection
    {
        public List<(string Sql, Dictionary<string, object> Parameters)> Commands { get; } = [];
        [AllowNull]
        public override string ConnectionString { get; set; } = string.Empty;
        public override string Database => "test";
        public override string DataSource => "test";
        public override string ServerVersion => "test";
        public override ConnectionState State => ConnectionState.Open;
        public override void ChangeDatabase(string databaseName) => throw new NotSupportedException();
        public override void Close() { }
        public override void Open() { }
        protected override DbTransaction BeginDbTransaction(IsolationLevel isolationLevel) => throw new NotSupportedException();
        protected override DbCommand CreateDbCommand() => new RecordingCommand(this);
    }

    private sealed class RecordingCommand(RecordingConnection connection) : DbCommand
    {
        private readonly RecordingParameters _parameters = new();
        [AllowNull]
        public override string CommandText { get; set; } = string.Empty;
        public override int CommandTimeout { get; set; }
        public override CommandType CommandType { get; set; }
        public override bool DesignTimeVisible { get; set; }
        public override UpdateRowSource UpdatedRowSource { get; set; }
        protected override DbConnection? DbConnection { get => connection; set => throw new NotSupportedException(); }
        protected override DbParameterCollection DbParameterCollection => _parameters;
        protected override DbTransaction? DbTransaction { get; set; }
        public override void Cancel() => throw new NotSupportedException();
        public override int ExecuteNonQuery() => throw new NotSupportedException();
        public override object ExecuteScalar() => throw new NotSupportedException();
        public override void Prepare() { }
        protected override DbParameter CreateDbParameter() => new RecordingParameter();
        protected override DbDataReader ExecuteDbDataReader(CommandBehavior behavior)
        {
            var values = _parameters.Cast<DbParameter>().ToDictionary(parameter => parameter.ParameterName, parameter => parameter.Value!);
            connection.Commands.Add((CommandText, values));
            using var table = new DataTable();
            table.Columns.Add("id", typeof(string));
            table.Columns.Add("outcome", typeof(double));
            table.Columns.Add("distance", typeof(double));
            table.Rows.Add(values["@option"] + "-id", 4.5, 0.25);
            return table.CreateDataReader();
        }
    }

    private sealed class RecordingParameter : DbParameter
    {
        public override DbType DbType { get; set; }
        public override ParameterDirection Direction { get; set; }
        public override bool IsNullable { get; set; }
        [AllowNull] public override string ParameterName { get; set; } = string.Empty;
        [AllowNull] public override string SourceColumn { get; set; } = string.Empty;
        public override object? Value { get; set; }
        public override bool SourceColumnNullMapping { get; set; }
        public override int Size { get; set; }
        public override void ResetDbType() { }
    }

    private sealed class RecordingParameters : DbParameterCollection
    {
        private readonly List<DbParameter> _items = [];
        public override int Count => _items.Count;
        public override object SyncRoot => ((ICollection)_items).SyncRoot;
        public override int Add(object value) { _items.Add((DbParameter)value); return _items.Count - 1; }
        public override void AddRange(Array values) { foreach (object value in values) Add(value); }
        public override void Clear() => _items.Clear();
        public override bool Contains(object value) => _items.Contains((DbParameter)value);
        public override bool Contains(string value) => IndexOf(value) >= 0;
        public override void CopyTo(Array array, int index) => ((ICollection)_items).CopyTo(array, index);
        public override IEnumerator GetEnumerator() => _items.GetEnumerator();
        public override int IndexOf(object value) => _items.IndexOf((DbParameter)value);
        public override int IndexOf(string parameterName) => _items.FindIndex(item => item.ParameterName == parameterName);
        public override void Insert(int index, object value) => _items.Insert(index, (DbParameter)value);
        public override void Remove(object value) => _items.Remove((DbParameter)value);
        public override void RemoveAt(int index) => _items.RemoveAt(index);
        public override void RemoveAt(string parameterName) => RemoveAt(IndexOf(parameterName));
        protected override DbParameter GetParameter(int index) => _items[index];
        protected override DbParameter GetParameter(string parameterName) => _items[IndexOf(parameterName)];
        protected override void SetParameter(int index, DbParameter value) => _items[index] = value;
        protected override void SetParameter(string parameterName, DbParameter value) => _items[IndexOf(parameterName)] = value;
    }
}
