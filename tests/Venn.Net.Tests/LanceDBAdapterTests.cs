using Apache.Arrow;
using Apache.Arrow.Types;
using lancedb;
using VennNet;
using Xunit;

namespace VennNetTests;

public class LanceDBAdapterTests
{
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
}
