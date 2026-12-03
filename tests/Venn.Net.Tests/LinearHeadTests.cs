using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class LinearHeadTests
{
    [Fact]
    public void FitMatchesUpstreamMultinomialOptimizer()
    {
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "linear_oracle.json")));
        JsonElement data = oracle.RootElement;
        float[][] vectors = Rows(data.GetProperty("vectors"));
        int[] targets = data.GetProperty("targets").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        double[] weights = data.GetProperty("weights").EnumerateArray().Select(e => e.GetDouble()).ToArray();
        float[][] optionVectors = Rows(data.GetProperty("options"));
        var options = optionVectors.Select((vector, i) => new VennOption($"label-{i}", vector)).ToArray();
        LinearChoiceHead head = LinearChoiceHead.Fit(vectors, targets, options, data.GetProperty("c").GetDouble(), weights);
        float[][] tests = Rows(data.GetProperty("test"));
        double[][] expected = RowsDouble(data.GetProperty("logits"));
        for (int row = 0; row < tests.Length; row++)
        {
            double[] actual = head.Logits(tests[row]);
            for (int label = 0; label < actual.Length; label++)
                AssertClose(expected[row][label], actual[label], 2e-5);
        }
        DecisionResult result = head.Decide(tests[0], ["label-2", "label-0"]);
        Assert.Equal("label-2", result.Answer);
        Assert.Equal(0, result.Probabilities["none"]);
        Assert.Throws<ArgumentException>(() => head.Decide(tests[0], ["label-0", "missing"]));
    }

    [Fact]
    public void ValidatesTrainingDataAndProtectsOptionVectors()
    {
        float[] x = [1, 0];
        var options = new[] { new VennOption("a", [1f, 0]), new VennOption("b", [0f, 1]) };
        LinearChoiceHead head = LinearChoiceHead.Fit([x, [0, 1], x, [0, 1]], [0, 1, 0, 1], options);
        double[] before = head.Logits(x);
        head.Options[0].Vector[0] = 100;
        Assert.Equal(before, head.Logits(x));
        Assert.Throws<ArgumentException>(() => LinearChoiceHead.Fit([x, [0, 1]], [0], options));
        Assert.Throws<ArgumentException>(() => LinearChoiceHead.Fit([x, [0, 1]], [0, 0], options));
        Assert.Throws<ArgumentOutOfRangeException>(() => LinearChoiceHead.Fit([x, [0, 1]], [0, 1], options, c: 0));
    }

    [Fact]
    public void CrossValidationSelectsRegularizationAndFitsTemperature()
    {
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "linear_oracle.json")));
        JsonElement data = oracle.RootElement;
        float[][] vectors = Rows(data.GetProperty("vectors"));
        int[] targets = data.GetProperty("targets").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        float[][] optionVectors = Rows(data.GetProperty("options"));
        var options = optionVectors.Select((vector, i) => new VennOption($"label-{i}", vector)).ToArray();
        LinearChoiceTrainingResult first = LinearChoiceHead.FitCrossValidated(vectors, targets, options, folds: 3, seed: 8);
        LinearChoiceTrainingResult repeated = LinearChoiceHead.FitCrossValidated(vectors, targets, options, folds: 3, seed: 8);
        Assert.Equal(5, first.CrossValidationLossByC.Count);
        Assert.InRange(first.C, 0.01, 100);
        Assert.InRange(first.Temperature, Math.Exp(-5), Math.Exp(5));
        Assert.Equal(first.C, repeated.C);
        Assert.Equal(first.Temperature, repeated.Temperature);
        Assert.Equal(first.CrossValidationLossByC, repeated.CrossValidationLossByC);
        Assert.Equal(options.Length, first.Head.Logits(vectors[0]).Length);
    }

    private static float[][] Rows(JsonElement element) => element.EnumerateArray()
        .Select(row => row.EnumerateArray().Select(value => value.GetSingle()).ToArray()).ToArray();
    private static double[][] RowsDouble(JsonElement element) => element.EnumerateArray()
        .Select(row => row.EnumerateArray().Select(value => value.GetDouble()).ToArray()).ToArray();
    private static void AssertClose(double expected, double actual, double tolerance)
        => Assert.True(Math.Abs(expected - actual) < tolerance, $"Expected {expected}, got {actual}");
}
