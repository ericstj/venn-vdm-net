using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class DecisionTests
{
    private static string ModelPath => Path.Combine(AppContext.BaseDirectory, "models", "venn-1");

    [Fact]
    public void UniversalHeadMatchesUpstreamDecisions()
    {
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        JsonElement data = oracle.RootElement;
        float[] question = Floats(data.GetProperty("question"));
        float[][] vectors = data.GetProperty("options").EnumerateArray().Select(Floats).ToArray();
        string[] labels = data.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!).ToArray();
        VennModel model = VennModel.Load(ModelPath);
        foreach (JsonElement row in data.GetProperty("results").EnumerateArray())
        {
            int count = row.GetProperty("count").GetInt32();
            var options = Enumerable.Range(0, count).Select(i => new VennOption(labels[i], vectors[i])).ToArray();
            PreparedQuestion prepared = model.Prepare(question, options);
            float[] state = Floats(row.GetProperty("state"));
            float[] logits = prepared.Logits(state);
            double[] expectedLogits = Doubles(row.GetProperty("logits"));
            for (int i = 0; i < logits.Length; i++) AssertClose(expectedLogits[i], logits[i], 3e-5);
            JsonElement answers = row.GetProperty("answers");
            CheckDecision(answers.GetProperty("choice"), prepared.Choice(state));
            CheckDecision(answers.GetProperty("noul"), prepared.Noul(state, 0.4));
            ScoreResult score = prepared.Score(state, Enumerable.Range(2, count).Select(i => (double)i).ToArray());
            CheckDecision(answers.GetProperty("score"), score.Decision);
            AssertClose(answers.GetProperty("score").GetProperty("expected_score").GetDouble(), score.ExpectedScore!.Value, 1e-5);
        }
    }

    [Fact]
    public void PreparedQuestionValidatesAndCopiesInputs()
    {
        VennModel model = VennModel.Load(ModelPath);
        float[] question = Unit(0);
        float[] option = Unit(1);
        Assert.Throws<ArgumentException>(() => model.Prepare(question, []));
        Assert.Throws<ArgumentException>(() => model.Prepare(question, [new("none", option)]));
        Assert.Throws<ArgumentException>(() => model.Prepare(question, [new("x", option), new("x", option)]));
        Assert.Throws<ArgumentException>(() => model.Prepare(question, [new("x", new float[768])]));
        PreparedQuestion prepared = model.Prepare(question, [new("x", option), new("y", Unit(2))]);
        float[] logits = prepared.Logits(Unit(1));
        option[1] = 100;
        question[0] = 0;
        Assert.Equal(logits, prepared.Logits(Unit(1)));
        Assert.Throws<ArgumentException>(() => prepared.Choice(new float[768]));
        Assert.Throws<ArgumentOutOfRangeException>(() => prepared.Choice(Unit(1), threshold: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => prepared.Choice(Unit(1), temperature: 0));
        Assert.Throws<ArgumentException>(() => prepared.Score(Unit(1), [1]));
        Assert.Equal("none", prepared.Choice(Unit(1), threshold: 1).Answer);
    }

    [Fact]
    public void BatchDecisionsMatchSingleStates()
    {
        VennModel model = VennModel.Load(ModelPath);
        var random = new Random(7);
        float[] Vector() => Enumerable.Range(0, 768).Select(_ => (float)random.NextDouble() * 2 - 1).ToArray();
        PreparedQuestion prepared = model.Prepare(Vector(), [new("a", Vector()), new("b", Vector()), new("c", Vector())]);
        float[][] states = Enumerable.Range(0, 203).Select(_ => Vector()).ToArray();
        float[][] logits = prepared.Logits(states);
        var flat = new float[states.Length * 4];
        prepared.Logits(states.SelectMany(s => s).ToArray(), flat);
        DecisionResult[] choices = prepared.Choice(states, 0.3);
        DecisionResult[] noul = prepared.Noul(states, 0.4);
        ScoreResult[] scores = prepared.Score(states, [1, 2, 3]);
        for (int i = 0; i < states.Length; i++)
        {
            Assert.Equal(prepared.Logits(states[i]), logits[i]);
            Assert.Equal(logits[i], flat.AsSpan(i * 4, 4).ToArray());
            Assert.Equivalent(prepared.Choice(states[i], 0.3), choices[i]);
            Assert.Equivalent(prepared.Noul(states[i], 0.4), noul[i]);
            Assert.Equivalent(prepared.Score(states[i], [1, 2, 3]), scores[i]);
        }
        Assert.Empty(prepared.Choice(Array.Empty<float[]>()));
        states[150] = new float[768];
        Assert.Throws<ArgumentException>(() => prepared.Logits(states));
        Assert.Throws<ArgumentException>(() => prepared.Logits(new float[767], new float[4]));
    }

    [Fact]
    public void RejectsAlteredModelArtifact()
    {
        string directory = Path.Combine(Path.GetTempPath(), "venn-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            foreach (string file in new[] { "manifest.json", "config.json", "universal.safetensors" })
                File.Copy(Path.Combine(ModelPath, file), Path.Combine(directory, file));
            File.AppendAllText(Path.Combine(directory, "config.json"), " ");
            Assert.Throws<InvalidDataException>(() => VennModel.Load(directory));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private static void CheckDecision(JsonElement expected, DecisionResult actual)
    {
        Assert.Equal(expected.GetProperty("answer").GetString(), actual.Answer);
        Assert.False(actual.Calibrated);
        AssertClose(expected.GetProperty("confidence").GetDouble(), actual.Confidence, 1e-5);
        foreach (JsonProperty property in expected.GetProperty("probabilities").EnumerateObject())
            AssertClose(property.Value.GetDouble(), actual.Probabilities[property.Name], 1e-5);
    }

    private static void AssertClose(double expected, double actual, double tolerance)
        => Assert.True(Math.Abs(expected - actual) <= tolerance, $"Expected {expected}, got {actual}");

    private static float[] Floats(JsonElement element) => element.EnumerateArray().Select(e => e.GetSingle()).ToArray();
    private static double[] Doubles(JsonElement element) => element.EnumerateArray().Select(e => e.GetDouble()).ToArray();
    private static float[] Unit(int i) { var result = new float[768]; result[i] = 1; return result; }
}
