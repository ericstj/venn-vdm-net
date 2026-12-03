using VennNet;
using Xunit;

namespace VennNetTests;

public class IndexOperationsTests
{
    [Fact]
    public void PopulationShiftMatchesUpstreamSeededPermutationTest()
    {
        float[][] a = [[0, 0], [0.1f, 0], [0, 0.1f]];
        float[][] b = [[1, 1], [1.1f, 1], [1, 1.1f]];
        PopulationShiftResult result = PopulationShift.Test(a, b, 0.5, permutations: 49, seed: 42, alpha: 0.05);
        Assert.False(result.Shifted);
        Assert.Equal(0.08, result.PValue);
        Assert.InRange(Math.Abs(1.3884121916107512 - result.EffectSize), 0, 1e-12);
        Assert.Contains("p-value is not P(shifted)", result.Test);
        Assert.Equal(result, PopulationShift.Test(a, b, 0.5, permutations: 49, seed: 42, alpha: 0.05));
    }

    [Fact]
    public void PopulationShiftRejectsInvalidInputs()
    {
        float[][] vectors = [[1, 0], [0, 1]];
        Assert.Throws<ArgumentException>(() => PopulationShift.Test(vectors[..1], vectors, 1));
        Assert.Throws<ArgumentException>(() => PopulationShift.Test(vectors, vectors, 1, permutations: 18));
        Assert.Throws<ArgumentOutOfRangeException>(() => PopulationShift.Test(vectors, vectors, double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => PopulationShift.Test(vectors, vectors, 1, alpha: 1));
        Assert.Throws<ArgumentException>(() => PopulationShift.Test(vectors, [[1], [2]], 1));
    }

    [Fact]
    public void CounterfactualComparesByOptionIdentityAndRetainsTies()
    {
        double[][] before = [[2, 1, -5], [2, 2, 0]];
        double[][] after = [[1, 2, -5], [2, 2, 0]];
        ChoiceLogitComparison result = CounterfactualChoice.Compare(["a", "b"], before, ["b", "a"], after);
        Assert.True(result.SameOptionSet);
        Assert.Empty(result.Added);
        Assert.Empty(result.Removed);
        Assert.Equal(["a", "b", "none"], result.ComparedOptions);
        Assert.Equal("a", result.Rows[0].BaseChoice);
        Assert.Equal("a", result.Rows[0].VariantChoice);
        Assert.True(result.Rows[0].SharedScoresUnchanged);
        Assert.Equal(["a", "b"], result.Rows[1].BaseTies);
        Assert.Equal(["b", "a"], result.Rows[1].VariantTies);

        ChoiceLogitComparison replacement = CounterfactualChoice.Compare(["a", "b"], [[4, 1, 0]], ["b", "c"], [[1, 7, 0]]);
        Assert.Equal(["c"], replacement.Added);
        Assert.Equal(["a"], replacement.Removed);
        Assert.Equal(["b", "none"], replacement.ComparedOptions);

        ChoiceLogitComparison floatFrame = CounterfactualChoice.Compare(["a"], new float[][] { [1, 0] },
            ["a"], new float[][] { [1, 0] });
        Assert.True(floatFrame.Rows[0].SharedScoresUnchanged);
    }

    [Fact]
    public void CounterfactualRejectsMalformedFramesAndUnrepresentableDeltas()
    {
        Assert.Throws<ArgumentException>(() => CounterfactualChoice.Compare([], [[0]], ["b"], [[1, 0]]));
        Assert.Throws<ArgumentException>(() => CounterfactualChoice.Compare(["a"], [[double.NaN, 0]], ["b"], [[1, 0]]));
        Assert.Throws<ArgumentOutOfRangeException>(() => CounterfactualChoice.Compare(["a"], [[1, 0]], ["a"], [[1, 0]], -1));
        Assert.Throws<ArgumentException>(() => CounterfactualChoice.Compare(["a"], [[1, 0]], ["a"], [[1, 0], [1, 0]]));
        Assert.Throws<ArgumentException>(() => CounterfactualChoice.Compare(["a"], [[1e308, 0]], ["a"], [[-1e308, 0]]));
    }

    [Fact]
    public void LoggedPolicyEstimatorsMatchAnalyticAndExtremeCases()
    {
        LoggedPolicyEstimate deterministic = OffPolicy.EstimateLoggedPolicy([1, 0, 1, 0], [.5, .5, .5, .5], [1, 0, 1, 0]);
        Assert.Equal(1, deterministic.Ips);
        Assert.Equal(1, deterministic.Snips);
        Assert.Equal(2, deterministic.EffectiveSampleSize, 12);
        Assert.Equal(2, deterministic.NonzeroWeightRows);
        Assert.Equal(2, deterministic.MaxWeight);
        Assert.Equal(.5, deterministic.ObservedRewardMean);

        LoggedPolicyEstimate extreme = OffPolicy.EstimateLoggedPolicy([1, 2, 3], [1e-200, 1e-200, 1e-200], [1, 1, 1]);
        Assert.Equal(2, extreme.Snips);
        Assert.Equal(3, extreme.EffectiveSampleSize, 12);
        Assert.True(Math.Abs(extreme.Ips / 2e200 - 1) < 1e-12);
        LoggedPolicyEstimate tinyWeights = OffPolicy.EstimateLoggedPolicy([1, 2, 3], [.5, .5, .5], [1e-200, 1e-200, 1e-200]);
        Assert.True(Math.Abs(tinyWeights.Ips / 4e-200 - 1) < 1e-12);
        Assert.Equal(2, tinyWeights.Snips);

        double neighbor = double.BitDecrement(1e100);
        LoggedPolicyEstimate cancellation = OffPolicy.EstimateLoggedPolicy([1e100, -neighbor], [.5, .5], [.5, .5]);
        Assert.True(Math.Abs(cancellation.Ips / ((1e100 - neighbor) / 2) - 1) < 1e-12);
        Assert.Throws<ArgumentException>(() => OffPolicy.EstimateLoggedPolicy([1e308, -1e308, 1e-308], [1, 1, 1], [1, 1, 1]));

        double[] unitRewards = Enumerable.Repeat(1.0, 1000).ToArray();
        LoggedPolicyEstimate manyLargeWeights = OffPolicy.EstimateLoggedPolicy(unitRewards,
            Enumerable.Repeat(1e-152, 1000).ToArray(), unitRewards);
        Assert.Equal(1000, manyLargeWeights.EffectiveSampleSize, 12);
        Assert.Equal(1, manyLargeWeights.Snips);
        foreach (double sign in new[] { 1.0, -1.0 })
        {
            LoggedPolicyEstimate mixed = OffPolicy.EstimateLoggedPolicy([0, sign * 1e300], [1e-200, 1], [1, 1e-200]);
            Assert.True(Math.Abs(mixed.Ips / (sign * 5e99) - 1) < 1e-12);
            Assert.True(Math.Abs(mixed.Snips / (sign * 1e-100) - 1) < 1e-12);
        }
        Assert.Throws<ArgumentException>(() => OffPolicy.EstimateLoggedPolicy([1, 2], [.5], [.5]));
        Assert.Throws<ArgumentException>(() => OffPolicy.EstimateLoggedPolicy([1], [0], [1]));
        Assert.Throws<ArgumentException>(() => OffPolicy.EstimateLoggedPolicy([1], [.5], [0]));
        Assert.Throws<ArgumentException>(() => OffPolicy.EstimateLoggedPolicy([double.NaN], [.5], [.5]));
    }

    [Fact]
    public void PreparedQuestionBatchMatchesIndependentQuestionsAndStreamsCalibration()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
        PreparedQuestion[] questions =
        [
            model.Prepare(Unit(4), [new VennOption("a", Unit(0))], temperature: 0.7),
            model.Prepare(Unit(5), [new VennOption("b", Unit(1)), new VennOption("c", Unit(2))], temperature: 1.2),
            model.Prepare(Unit(6), [new VennOption("d", Unit(3)), new VennOption("e", Unit(5)), new VennOption("f", Unit(7))], temperature: 2.5),
        ];
        float[][] states = Enumerable.Range(0, 17).Select(index => Unit(index % 10)).ToArray();
        var batch = new PreparedQuestionBatch(questions, maxWorkspaceBytes: 1024);
        Assert.Equal([1, 2, 3], batch.Lengths);
        float[][][] actual = batch.Logits(states);
        for (int q = 0; q < questions.Length; q++)
            for (int row = 0; row < states.Length; row++)
                Assert.Equal(questions[q].Logits(states[row]), actual[q][row]);

        PreparedQuestionBatchChunk[] chunks = batch.Stream(states, batchSize: 10).ToArray();
        Assert.Equal(Enumerable.Range(0, states.Length), chunks.Select(chunk => chunk.Offset));
        for (int row = 0; row < states.Length; row++)
            for (int q = 0; q < questions.Length; q++)
            {
                double temperature = questions[q].CalibrationTemperature;
                double[] logits = actual[q][row].Select(value => (double)value / temperature).ToArray();
                double maximum = logits.Max(), denominator = logits.Sum(value => Math.Exp(value - maximum));
                double[] probabilities = logits.Select(value => Math.Exp(value - maximum) / denominator).ToArray();
                Assert.Equal(probabilities, chunks[row].Probabilities[q][0]);
            }
        Assert.Empty(batch.Logits(Array.Empty<float[]>())[0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => new PreparedQuestionBatch(questions, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => batch.Stream(states, batchSize: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => batch.Stream(states, temperature: 0));
        Assert.Throws<ArgumentException>(() => new PreparedQuestionBatch([questions[0],
            VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1")).Prepare(Unit(4), [new VennOption("x", Unit(1))])]));
    }

    private static float[] Unit(int index)
    {
        var vector = new float[VennModel.Dimensions];
        vector[index] = 1;
        return vector;
    }
}
