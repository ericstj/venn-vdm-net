using Apache.Arrow;
using Apache.Arrow.Types;
using lancedb;
using VennNet;
using Xunit;

namespace VennNetTests;

public class LanceDBAdapterTests
{
    [Fact]
    public async Task StreamsPinnedVectorsInBatchesAndReleasesReader()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-lancedb-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var connection = new Connection();
            await connection.Connect(directory);
            using RecordBatch rows = TextRows(17, VectorTag.Text.Dimensions);
            using lancedb.Table table = await connection.CreateTable("vectors", rows);
            var adapter = new LanceDBAdapter(table, outcomeColumn: "outcome");
            var batches = adapter.Batches(4).ToArray();
            Assert.Equal(17, batches.Sum(batch => batch.Ids.Count));
            Assert.All(batches, batch => Assert.InRange(batch.Ids.Count, 1, 4));
            Assert.Equal(Enumerable.Range(0, 17).Select(i => i.ToString()), batches.SelectMany(batch => batch.Ids));
            Assert.Equal(Enumerable.Range(1, 17).Select(i => (float)i), batches.SelectMany(batch => batch.Vectors).Select(vector => vector[0]));
            Assert.Equal(Enumerable.Range(0, 17).Select(i => i % 2 == 0 ? (object?)(double)i : null), batches.SelectMany(batch => batch.Outcomes));
            Assert.All(new LanceDBAdapter(table).Batches(6).SelectMany(batch => batch.Outcomes), Assert.Null);
            Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Batches(0));
            Assert.Throws<ArgumentException>(() => new LanceDBAdapter(table, vectorColumn: "bad name"));
            using (var iterator = adapter.Batches(2).GetEnumerator()) Assert.True(iterator.MoveNext());
            Assert.Equal(17, await table.CountRows());

            using RecordBatch badRows = TextRows(1, 3);
            using lancedb.Table badTable = await connection.CreateTable("bad_vectors", badRows);
            Assert.Throws<InvalidDataException>(() => new LanceDBAdapter(badTable).Batches().ToArray());

            using RecordBatch variableRows = VariableTextRows();
            using lancedb.Table variableTable = await connection.CreateTable("variable_vectors", variableRows);
            var variable = new LanceDBAdapter(variableTable).Batches(2).SelectMany(batch => batch.Vectors).ToArray();
            Assert.Equal(new[] { 1f, 2f, 3f }, variable.Select(vector => vector[0]));

            using RecordBatch nonfiniteRows = VariableTextRows(nonfinite: true);
            using lancedb.Table nonfiniteTable = await connection.CreateTable("nonfinite_vectors", nonfiniteRows);
            Assert.Throws<InvalidDataException>(() => new LanceDBAdapter(nonfiniteTable).Batches().ToArray());
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task SearchesLocalTableWithPrefiltersAndFreshWrites()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-lancedb-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var connection = new Connection();
            await connection.Connect(directory);
            using RecordBatch batch = Rows();
            using lancedb.Table table = await connection.CreateTable("cases", batch);
            Assert.Equal(5, await table.CountRows());
            var tag = new VectorTag("experimental:test", new string('a', 40), "test", 3, "state");
            var adapter = new LanceDBOutcomeAdapter(table, tag);
            var filters = new Dictionary<string, object?> { ["group_name"] = "one", ["rank"] = 2L };
            var found = adapter.Search([[1, 0, 0], [1, 1, 0]], ["a", "b", "missing"], 1, filters);
            Assert.Equal("a1", found["a"][0][0].Id);
            Assert.Equal(0.25, found["a"][0][0].Distance);
            Assert.Equal(5, found["a"][0][0].Outcome);
            Assert.Equal("b0", found["b"][0][0].Id);
            Assert.Empty(found["missing"][0]);

            var quoted = adapter.Search([[1, 0, 0]], ["o'hara"], 1, new Dictionary<string, object?> { ["group_name"] = "a'b" });
            Assert.Equal("quoted", quoted["o'hara"][0][0].Id);
            Assert.Empty(adapter.Search([[1, 0, 0]], ["a' OR true --"], 1)["a' OR true --"][0]);
            var nulls = adapter.Search([[1, 0, 0]], ["a"], 1, new Dictionary<string, object?> { ["group_name"] = null });
            Assert.Equal("null", nulls["a"][0][0].Id);
            Assert.Throws<NotSupportedException>(() => adapter.Search([[1, 0, 0]], ["a"], 1, exactMatch: true));
            Assert.Throws<ArgumentException>(() => new LanceDBOutcomeAdapter(table, tag, optionColumn: "option;DROP TABLE cases"));
            Assert.Throws<ArgumentException>(() => adapter.Search([[1, 0, 0]], ["a"], 1, new Dictionary<string, object?> { ["bad name"] = 1 }));

            await table.Delete("id = 'a1'");
            Assert.Empty(adapter.Search([[1, 0, 0]], ["a"], 1, filters)["a"][0]);
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    private static RecordBatch Rows()
    {
        string[] ids = ["a0", "a1", "b0", "quoted", "null"];
        string[] options = ["a", "a", "b", "o'hara", "a"];
        string?[] groups = ["other", "one", "one", "a'b", null];
        double[] outcomes = [9, 5, 3, 2, 1];
        float[][] vectors = [[1, 0, 0], [1, 0.5f, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]];
        var id = new StringArray.Builder();
        var option = new StringArray.Builder();
        var group = new StringArray.Builder();
        var outcome = new DoubleArray.Builder();
        var rank = new Int32Array.Builder();
        var item = new Field("item", FloatType.Default, false);
        var vector = new FixedSizeListArray.Builder(item, 3);
        var values = (FloatArray.Builder)vector.ValueBuilder;
        for (int i = 0; i < ids.Length; i++)
        {
            id.Append(ids[i]); option.Append(options[i]);
            if (groups[i] is null) group.AppendNull(); else group.Append(groups[i]);
            outcome.Append(outcomes[i]); rank.Append(2); vector.Append();
            foreach (float component in vectors[i]) values.Append(component);
        }
        var schema = new Schema.Builder()
            .Field(new Field("id", StringType.Default, false))
            .Field(new Field("option", StringType.Default, false))
            .Field(new Field("group_name", StringType.Default, true))
            .Field(new Field("outcome", DoubleType.Default, false))
            .Field(new Field("rank", Int32Type.Default, false))
            .Field(new Field("vector", new FixedSizeListType(item, 3), false))
            .Build();
        return new RecordBatch(schema, [id.Build(), option.Build(), group.Build(), outcome.Build(), rank.Build(), vector.Build()], ids.Length);
    }

    private static RecordBatch TextRows(int count, int dimensions)
    {
        var id = new Int32Array.Builder();
        var outcome = new DoubleArray.Builder();
        var item = new Field("item", FloatType.Default, false);
        var vector = new FixedSizeListArray.Builder(item, dimensions);
        var values = (FloatArray.Builder)vector.ValueBuilder;
        for (int i = 0; i < count; i++)
        {
            id.Append(i);
            if (i % 2 == 0) outcome.Append(i); else outcome.AppendNull();
            vector.Append();
            values.Append(i + 1);
            for (int j = 1; j < dimensions; j++) values.Append(0);
        }
        var schema = new Schema.Builder()
            .Field(new Field("id", Int32Type.Default, false))
            .Field(new Field("vector", new FixedSizeListType(item, dimensions), false))
            .Field(new Field("outcome", DoubleType.Default, true))
            .Build();
        return new RecordBatch(schema, [id.Build(), vector.Build(), outcome.Build()], count);
    }

    private static RecordBatch VariableTextRows(bool nonfinite = false)
    {
        var id = new Int32Array.Builder();
        var item = new Field("item", DoubleType.Default, false);
        var vector = new ListArray.Builder(item);
        var values = (DoubleArray.Builder)vector.ValueBuilder;
        for (int i = 0; i < 3; i++)
        {
            id.Append(i);
            vector.Append();
            values.Append(nonfinite ? double.NaN : i + 1);
            for (int j = 1; j < VectorTag.Text.Dimensions; j++) values.Append(0);
        }
        var schema = new Schema.Builder()
            .Field(new Field("id", Int32Type.Default, false))
            .Field(new Field("vector", new ListType(item), false))
            .Build();
        return new RecordBatch(schema, [id.Build(), vector.Build()], 3);
    }
}
