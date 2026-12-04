using System.Data;
using System.Data.Common;
using System.Diagnostics.CodeAnalysis;
using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class OutcomeTests
{
    private static readonly VectorTag Tag = new("experimental:test", new string('a', 40), "test", 2);

    [Fact]
    public void NumericFiltersCompareValuesAcrossScalarTypesWithoutLosingLargeIntegerPrecision()
    {
        var store = new OutcomeStore(Tag);
        store.Add("a", "small", [1, 0], 1, new Dictionary<string, object?> { ["n"] = 2L });
        store.Add("a", "large", [1, 0], 2, new Dictionary<string, object?> { ["n"] = 9007199254740993UL });
        IReadOnlyList<OutcomeEvidence> Search(object value) => store.Search([[1, 0]], ["a"], 10,
            new Dictionary<string, object?> { ["n"] = value })["a"][0];
        Assert.Equal("small", Assert.Single(Search(2)).Id);
        Assert.Equal("small", Assert.Single(Search(2.0)).Id);
        Assert.Equal("large", Assert.Single(Search(9007199254740993L)).Id);
        Assert.Empty(Search(9007199254740992.0));
        Assert.Empty(Search(true));
    }

    [Fact]
    public void DecisionsMatchUpstreamFaissAdapter()
    {
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "outcome_oracle.json")));
        var tag = new VectorTag("experimental:oracle", new string('a', 40), "test-4", 4);
        var store = new OutcomeStore(tag);
        foreach (JsonElement row in oracle.RootElement.GetProperty("cases").EnumerateArray())
        {
            var metadata = row.GetProperty("metadata").EnumerateObject()
                .ToDictionary(property => property.Name, property => (object?)property.Value.GetString());
            store.Add(row.GetProperty("option").GetString()!, row.GetProperty("id").GetString()!,
                Floats(row.GetProperty("vector")), row.GetProperty("outcome").GetDouble(), metadata);
        }
        foreach (JsonElement row in oracle.RootElement.GetProperty("results").EnumerateArray())
        {
            JsonElement input = row.GetProperty("input"), expected = row.GetProperty("answer");
            string[] options = input.GetProperty("options").EnumerateArray().Select(value => value.GetString()!).ToArray();
            Dictionary<string, object?>? filters = input.TryGetProperty("filters", out JsonElement filterValues)
                ? filterValues.EnumerateObject().ToDictionary(property => property.Name, property => (object?)property.Value.GetString()) : null;
            OutcomeResult actual = store.Decide(Floats(input.GetProperty("state")), tag, options,
                k: input.GetProperty("k").GetInt32(),
                minSupport: input.TryGetProperty("min_support", out JsonElement min) ? min.GetInt32() : 1,
                minimize: input.TryGetProperty("goal", out JsonElement goal) && goal.GetString() == "minimize",
                filters: filters, exactMatch: input.TryGetProperty("exact_match", out JsonElement exact) && exact.GetBoolean(),
                unsupportedValue: input.TryGetProperty("unsupported_value", out JsonElement prior) ? prior.GetDouble() : null,
                random: new Random(0));
            Assert.Equal(expected.GetProperty("answer").GetString(), actual.Answer);
            Assert.Equal(expected.GetProperty("action").GetString(), actual.Action);
            Assert.Equal(expected.GetProperty("exploratory").GetBoolean(), actual.Exploratory);
            AssertClose(expected.GetProperty("action_probability").GetDouble(), actual.ActionProbability);
            foreach (string option in options)
            {
                JsonElement stats = expected.GetProperty("options").GetProperty(option);
                OutcomeStatistics actualStats = actual.Options[option];
                Assert.Equal(stats.GetProperty("count").GetInt32(), actualStats.Count);
                Assert.Equal(stats.GetProperty("supported").GetBoolean(), actualStats.Supported);
                AssertNullableClose(stats.GetProperty("mean"), actualStats.Mean);
                AssertNullableClose(stats.GetProperty("spread"), actualStats.Spread);
                AssertNullableClose(stats.GetProperty("mean_distance"), actualStats.MeanDistance);
                Assert.Equal(stats.GetProperty("evidence_ids").EnumerateArray().Select(value => value.GetString()), actualStats.EvidenceIds);
            }
            OutcomeResult adapted = new OutcomeAdapterService(store).Decide(Floats(input.GetProperty("state")), tag, options,
                k: input.GetProperty("k").GetInt32(),
                minSupport: input.TryGetProperty("min_support", out min) ? min.GetInt32() : 1,
                minimize: input.TryGetProperty("goal", out goal) && goal.GetString() == "minimize",
                filters: filters, exactMatch: input.TryGetProperty("exact_match", out exact) && exact.GetBoolean(),
                unsupportedValue: input.TryGetProperty("unsupported_value", out prior) ? prior.GetDouble() : null,
                random: new Random(0));
            Assert.Equal(actual.Answer, adapted.Answer);
            Assert.Equal(actual.Action, adapted.Action);
            Assert.Equal(actual.ActionProbability, adapted.ActionProbability);
            Assert.Equal(actual.Exploratory, adapted.Exploratory);
            foreach (string option in options)
            {
                Assert.Equal(actual.Options[option].Mean, adapted.Options[option].Mean);
                Assert.Equal(actual.Options[option].Spread, adapted.Options[option].Spread);
                Assert.Equal(actual.Options[option].MeanDistance, adapted.Options[option].MeanDistance);
                Assert.Equal(actual.Options[option].EvidenceIds, adapted.Options[option].EvidenceIds);
                Assert.Equal(actual.Options[option].Supported, adapted.Options[option].Supported);
            }
        }
    }

    [Fact]
    public void FindsNearestEligibleCasesBeforeComputingOutcomes()
    {
        var store = new OutcomeStore(Tag);
        var vector = new float[] { 1, 0 };
        store.Add("account", "excluded", vector, 0, new Dictionary<string, object?> { ["region"] = "west" });
        store.Add("account", "a1", [1, 0.1f], 0.8, new Dictionary<string, object?> { ["region"] = "east" });
        store.Add("account", "a2", [1, 0.2f], 1.0, new Dictionary<string, object?> { ["region"] = "east" });
        store.Add("billing", "b1", [1, 0.1f], 0.4, new Dictionary<string, object?> { ["region"] = "east" });
        vector[0] = 10;
        OutcomeResult result = store.Decide([1, 0], Tag, ["account", "billing"], k: 2,
            filters: new Dictionary<string, object?> { ["region"] = "east" }, random: new Random(0));
        Assert.Equal("account", result.Answer);
        Assert.Equal("account", result.Action);
        Assert.Equal(0.9, result.Options["account"].Mean!.Value, 10);
        Assert.Equal(0.1, result.Options["account"].Spread!.Value, 10);
        Assert.Equal(new[] { "a1", "a2" }, result.Options["account"].EvidenceIds);
        Assert.Equal(1, result.ActionProbability);
        Assert.Equal("billing", store.Decide([1, 0], Tag, ["account", "billing"], k: 2, minimize: true,
            filters: new Dictionary<string, object?> { ["region"] = "east" }).Answer);
    }

    [Fact]
    public void OutcomeStoreImplementsFilteredAdapterSearch()
    {
        IOutcomeAdapter adapter = new OutcomeStore(Tag);
        var store = Assert.IsType<OutcomeStore>(adapter);
        store.Add("account", "excluded", [1, 0], 0, new Dictionary<string, object?> { ["region"] = "west" });
        store.Add("account", "nearest", [1, 0.1f], 0.8, new Dictionary<string, object?> { ["region"] = "east" });
        store.Add("account", "next", [1, 0.2f], 1, new Dictionary<string, object?> { ["region"] = "east" });

        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> result =
            adapter.Search([new float[] { 1, 0 }], ["account", "billing"], 2,
                new Dictionary<string, object?> { ["region"] = "east" });

        Assert.Equal("squared_l2", adapter.Distance);
        Assert.Equal("immediate in-process; reads and writes are serialized by the store", adapter.ReadAfterWrite);
        Assert.Equal(new[] { "nearest", "next" }, result["account"][0].Select(caseValue => caseValue.Id));
        Assert.Equal(0.01, result["account"][0][0].Distance, 6);
        Assert.Empty(result["billing"][0]);
    }

    [Fact]
    public void AdapterServiceAnswersBatchAndRejectsMalformedEvidence()
    {
        var store = new OutcomeStore(Tag);
        store.Add("a", "a0", [1, 0], 3);
        store.Add("b", "b1", [0, 1], 5);
        var service = new OutcomeAdapterService(store);
        OutcomeResult[] results = service.DecideBatch([new float[] { 1, 0 }, new float[] { 0, 1 }], Tag, ["a", "b"],
            k: 1, epsilon: [0, 1], random: new Random(2));
        Assert.All(results, result => Assert.Equal("b", result.Answer));
        Assert.Equal(0.5, results[1].ActionProbability);
        Assert.True(results[1].Exploratory);
        Assert.Equal("a0", results[0].Options["a"].EvidenceIds[0]);
        Assert.Throws<ArgumentException>(() => service.Decide([1, 0], new VectorTag("experimental:test", new string('b', 40), "test", 2), ["a"]));
        Assert.Throws<ArgumentException>(() => service.DecideBatch([new float[] { 1, 0 }], Tag, ["a"], epsilon: [0, 1]));

        var malformed = new StubOutcomeAdapter(new Dictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>>
        {
            ["a"] = new IReadOnlyList<OutcomeEvidence>[] { new[] { new OutcomeEvidence("a", double.NaN, 0) } },
        });
        Assert.Throws<InvalidDataException>(() => new OutcomeAdapterService(malformed).Decide([1, 0], Tag, ["a"]));
        Assert.Throws<InvalidDataException>(() => new OutcomeAdapterService(malformed).Decide([1, 0], Tag, ["a", "b"]));
    }

    [Fact]
    public void AdapterExactSearchUsesFloat16QueryEvenWithoutExactMatch()
    {
        var store = new OutcomeStore(Tag);
        store.Add("a", "nearest", [1, 0.1f], 1);
        var query = new float[] { 1, 0.10008f };
        OutcomeResult direct = store.Decide(query, Tag, ["a"], k: 1, exactMatch: true, random: new Random(1));
        OutcomeResult adapted = new OutcomeAdapterService(store).Decide(query, Tag, ["a"], k: 1, exactMatch: true, random: new Random(1));
        Assert.Equal(direct.Options["a"].MeanDistance, adapted.Options["a"].MeanDistance);
        Assert.Throws<ArgumentException>(() => store.Search([new float[] { 100000, 1 }], ["a"], 1, exactMatch: true));
    }

    [Fact]
    public void PgVectorAdapterValidatesIdentifiersAndRequiresCallerOwnedConnection()
    {
        var connection = new StubDbConnection();
        var adapter = new PgVectorOutcomeAdapter(connection, "outcome_cases", Tag);

        Assert.Equal(Tag, adapter.Tag);
        Assert.Equal("squared_l2", adapter.Distance);
        Assert.Throws<ArgumentException>(() => new PgVectorOutcomeAdapter(connection, "cases; DROP TABLE cases", Tag));
        Assert.Throws<ArgumentException>(() => new PgVectorOutcomeAdapter(connection, "cases", Tag, vectorColumn: "embedding\";--"));
        Assert.Throws<NotSupportedException>(() => adapter.Search([new float[] { 1, 0 }], ["account"], 1, exactMatch: true));
        Assert.Throws<InvalidOperationException>(() => adapter.Search([new float[] { 1, 0 }], ["account"], 1));
    }

    [Fact]
    public void HandlesMissingSupportExactKeysAndExploration()
    {
        var store = new OutcomeStore(Tag);
        store.Add("a", "one", [1, 0], 0.2);
        store.Add("a", "two", [1, 0.001f], 0.8);
        OutcomeResult unsupported = store.Decide([1, 0], Tag, ["a", "b"], k: 2, minSupport: 2, exactMatch: true,
            unsupportedValue: 1, epsilon: 0, random: new Random(1));
        Assert.Equal("none", unsupported.Answer);
        Assert.Equal(1, unsupported.Options["a"].Count);
        Assert.True(unsupported.Exploratory);
        Assert.Equal(0.5, unsupported.ActionProbability);
        OutcomeResult explore = store.Decide([1, 0], Tag, ["a", "b"], k: 2, epsilon: 1, random: new Random(1));
        Assert.Equal("a", explore.Answer);
        Assert.True(explore.Exploratory);
        Assert.Equal(0.5, explore.ActionProbability);
    }

    [Fact]
    public void NearestCasesBreakDistanceTiesByInsertionOrder()
    {
        var store = new OutcomeStore(Tag);
        for (int i = 0; i < 20_000; i++)
            store.Add("a", $"far-{i}", [3 + (i % 7), 3 + (i % 5)], 0);
        store.Add("a", "tie-0", [0, 1], 1);
        store.Add("a", "near", [1, 0.01f], 1);
        for (int i = 1; i < 5; i++) store.Add("a", $"tie-{i}", [i % 2 == 0 ? 0 : 2, 1], 1);
        OutcomeResult result = store.Decide([1, 0], Tag, ["a"], k: 4, random: new Random(0));
        Assert.Equal(new[] { "near", "tie-0", "tie-1", "tie-2" }, result.Options["a"].EvidenceIds);
    }

    [Fact]
    public void RejectsIncompatibleTagsAndInvalidInputs()
    {
        var store = new OutcomeStore(Tag);
        var differentTag = new VectorTag("experimental:test", new string('b', 40), "test", 2);
        Assert.Throws<ArgumentException>(() => store.Decide([1, 0], differentTag, ["a"]));
        Assert.Throws<ArgumentException>(() => store.Decide([1, 0], Tag, ["a", "a"]));
        Assert.Throws<ArgumentException>(() => store.Add("a", "1", [0, 0], 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => store.Decide([1, 0], Tag, ["a"], epsilon: double.NaN));
    }

    private static float[] Floats(JsonElement element) => element.EnumerateArray().Select(value => value.GetSingle()).ToArray();
    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(expected - actual) < 2e-5, $"Expected {expected}, got {actual}");
    private static void AssertNullableClose(JsonElement expected, double? actual)
    {
        if (expected.ValueKind == JsonValueKind.Null) Assert.Null(actual);
        else AssertClose(expected.GetDouble(), Assert.IsType<double>(actual));
    }

    private sealed class StubDbConnection : DbConnection
    {
        [AllowNull]
        public override string ConnectionString { get; set; } = string.Empty;
        public override string Database => "test";
        public override string DataSource => "test";
        public override string ServerVersion => "test";
        public override ConnectionState State => ConnectionState.Closed;
        public override void ChangeDatabase(string databaseName) => throw new NotSupportedException();
        public override void Close() { }
        public override void Open() => throw new NotSupportedException();
        protected override DbTransaction BeginDbTransaction(IsolationLevel isolationLevel) => throw new NotSupportedException();
        protected override DbCommand CreateDbCommand() => throw new NotSupportedException();
    }

    private sealed class StubOutcomeAdapter(IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> result) : IOutcomeAdapter
    {
        public VectorTag Tag => OutcomeTests.Tag;
        public string ReadAfterWrite => "immediate";
        public string Distance => "squared_l2";
        public IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
            IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
            IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false) => result;
    }
}
