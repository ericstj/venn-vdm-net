using VennNet;
using Xunit;

namespace VennNetTests;

public class BilinearOutcomeHeadTests
{
    [Fact]
    public void MuonMatrixMatchesFloat64ReferenceWithMomentumAndTranspose()
    {
        var optimizer = new MuonMatrix(3, 2);
        double[] weights = [0.2, -0.4, 0.3, 0.1, -0.2, 0.5];
        optimizer.Step(weights, [0.5, -0.3, -0.2, 0.1, 0.4, 0.3], 0.5, 0.03, 0.01);
        optimizer.Step(weights, [0.2, 0.6, -0.8, 0.4, 0.1, -0.5], 0.5, 0.03, 0.01);

        double[] expected = [0.155085723382244, -0.403575021782603, 0.337782457121045,
            0.080278173175241, -0.230174693439724, 0.49524878277186];
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], weights[i], 12);
    }

    [Fact]
    public void BilinearHeadLearnsOptionPreferences()
    {
        var states = new List<float[]>();
        var actions = new List<int>();
        for (int label = 0; label < 2; label++)
        {
            for (int row = 0; row < 12; row++)
            {
                states.Add([label == 0 ? 1f : 0.02f, label == 1 ? 1f : 0.02f]);
                actions.Add(label);
            }
        }
        var head = BilinearOutcomeHead.Fit(states, actions, ["account", "billing"], rank: 2,
            epochs: 16, batchSize: 8, learningRate: 0.03, weightDecay: 0.001, seed: 3);
        Assert.True(head.TrainingLosses[^1] < head.TrainingLosses[0]);
        Assert.Equal("account", head.Decide([1, 0]));
        Assert.Equal("billing", head.Decide([0, 1]));
        Assert.Equal(2, head.Scores([1, 0]).Length);
        Assert.Equal(new[] { "account", "billing" }, head.Labels);
        Assert.Equal(3, BilinearOutcomeHead.Fit(states, actions, ["account", "billing", "other"],
            rank: 2, epochs: 2).Labels.Count);
        Assert.Throws<ArgumentException>(() => BilinearOutcomeHead.Fit(states, actions, ["account", "billing"],
            optionVectors: [[1, 0]]));
        BilinearOutcomeHead zeroOption = BilinearOutcomeHead.Fit(states, actions, ["account", "billing"],
            optionVectors: [[0, 0], [1, 0]], rank: 2, epochs: 1);
        Assert.All(zeroOption.Scores([1, 0]), score => Assert.True(double.IsFinite(score)));
        Assert.All(head.Scores([0, 0]), score => Assert.True(double.IsFinite(score)));
        Assert.Throws<ArgumentException>(() => head.Scores([float.NaN, 0]));
    }

    [Fact]
    public void OutcomeStoreCanCompileGreedyDecisionsIntoHead()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "demo", 2);
        var store = new OutcomeStore(tag);
        for (int i = 0; i < 6; i++)
        {
            store.Add("account", $"a{i}", [1f, 0.02f], 0.9);
            store.Add("billing", $"b{i}", [1f, 0.02f], 0.1);
            store.Add("account", $"c{i}", [0.02f, 1f], 0.1);
            store.Add("billing", $"d{i}", [0.02f, 1f], 0.9);
        }

        BilinearOutcomeHead head = store.FitBehaviorCloningHead(["account", "billing"],
            rank: 2, epochs: 64, learningRate: 0.03, seed: 3);
        Assert.Equal("account", head.Decide([1, 0]));
        Assert.Equal("billing", head.Decide([0, 1]));
    }

    [Theory]
    [InlineData(OutcomeTrainingObjective.BehaviorCloning, false, OutcomeTrainingOptimizer.AdamW)]
    [InlineData(OutcomeTrainingObjective.AdvantageWeightedRegression, false, OutcomeTrainingOptimizer.AdamW)]
    [InlineData(OutcomeTrainingObjective.AdvantageWeightedRegression, true, OutcomeTrainingOptimizer.AdamW)]
    [InlineData(OutcomeTrainingObjective.BehaviorCloning, false, OutcomeTrainingOptimizer.Muon)]
    [InlineData(OutcomeTrainingObjective.AdvantageWeightedRegression, false, OutcomeTrainingOptimizer.Muon)]
    public void CompiledHeadUsesHeldOutChunksAndLearnsTheOutcomePolicy(OutcomeTrainingObjective objective, bool minimize,
        OutcomeTrainingOptimizer optimizer)
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "demo", 3);
        var store = new OutcomeStore(tag);
        string[] labels = ["account", "billing", "support"];
        var random = new Random(23);
        for (int i = 0; i < 600; i++)
        {
            int cluster = i % labels.Length;
            int option = i % 10 < 7 ? cluster : (cluster + 1 + i % 2) % labels.Length;
            float[] vector = Enumerable.Range(0, labels.Length).Select(index =>
                (index == cluster ? 1f : 0f) + (float)(random.NextDouble() - 0.5) * 0.1f).ToArray();
            double outcome = option == cluster ? 1 : -1;
            store.Add(labels[option], $"case-{i}", vector, minimize ? -outcome : outcome);
        }
        for (int i = 0; i < 25; i++) store.Add("unused", $"unused-{i}", [1, 0, 0], 100);

        OutcomeHeadTrainingResult result = store.FitHead(labels, optimizer, objective: objective, minimize: minimize, k: 5,
            rank: 3, maxEpochs: 60, patience: 6, batchSize: 32, learningRate: 0.03, seed: 3);
        OutcomeHeadTrainingReport report = result.Report;
        Assert.Equal(600, report.TotalRecords);
        Assert.True(report.TrainRecords > 0 && report.ValidationRecords > 0 && report.ReportRecords > 0);
        Assert.Equal(report.TotalRecords, report.TrainRecords + report.ValidationRecords + report.ReportRecords);
        Assert.InRange(report.BestEpoch, 1, report.Epochs);
        Assert.Equal(report.Epochs, report.ValidationLosses.Count);
        Assert.Equal(report.ValidationLosses[report.BestEpoch - 1], report.ValidationLoss, 10);
        Assert.InRange(report.ValidationLoss, report.ValidationLosses.Min(), report.ValidationLosses.Min() + 1e-6);
        Assert.InRange(report.ReportAgreementWithLabels, 0, 1);
        if (objective == OutcomeTrainingObjective.AdvantageWeightedRegression) Assert.True(report.Tau > 0);
        else Assert.Null(report.Tau);
        if (optimizer == OutcomeTrainingOptimizer.Muon)
        {
            Assert.Equal(0.03, report.MuonLearningRate);
            string path = Path.Combine(Path.GetTempPath(), $"venn-muon-{Guid.NewGuid():N}.pt");
            try
            {
                new BilinearOutcomeFamily(result.Head, tag, objective, minimize: minimize, report: report).Save(path);
                BilinearOutcomeFamily loaded = BilinearOutcomeFamily.Load(path);
                Assert.Equal(0.03, loaded.Report.GetProperty("hyperparameters").GetProperty("muon_lr").GetDouble());
                Assert.Equal(result.Head.Decide([1, 0, 0]), loaded.Decide([1, 0, 0], tag));
            }
            finally { File.Delete(path); }
        }
        else Assert.Null(report.MuonLearningRate);
        for (int i = 0; i < labels.Length; i++)
        {
            var vector = new float[labels.Length];
            vector[i] = 1;
            Assert.Equal(labels[i], result.Head.Decide(vector));
        }
    }

    [Fact]
    public void AdamWRejectsAMuonRateAndMuonRejectsNonfiniteRates()
    {
        var store = new OutcomeStore(new VectorTag("experimental:test", new string('a', 40), "demo", 2));

        Assert.Throws<ArgumentException>(() => store.FitHead(["a"], OutcomeTrainingOptimizer.AdamW, muonLearningRate: 0.01));
        Assert.Throws<ArgumentOutOfRangeException>(() => store.FitHead(["a"], OutcomeTrainingOptimizer.Muon, muonLearningRate: double.NaN));
    }

    [Fact]
    public void CompilingUsesOnlySelectedOptions()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "demo", 2);
        var store = new OutcomeStore(tag);
        for (int i = 0; i < 10; i++)
        {
            store.Add("account", $"a{i}", [1, 0.1f], 0.9);
            store.Add("billing", $"b{i}", [0.1f, 1], 0.4);
        }
        BilinearOutcomeHead before = store.FitBehaviorCloningHead(["account", "billing"], rank: 2, epochs: 3, seed: 7);
        for (int i = 0; i < 10; i++) store.Add("unused", $"u{i}", [1, 1], 1);
        BilinearOutcomeHead after = store.FitBehaviorCloningHead(["account", "billing"], rank: 2, epochs: 3, seed: 7);
        Assert.Equal(before.TrainingLosses, after.TrainingLosses);
        Assert.Equal(before.Scores([1, 0]), after.Scores([1, 0]));
        Assert.Throws<InvalidOperationException>(() => store.FitHead(["account", "billing"]));
    }

    [Fact]
    public void SmallOptionPartitionsStillGetThreeWholeChunkSplits()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "demo", 2);
        var store = new OutcomeStore(tag);
        string[] labels = ["a", "b", "c", "d"];
        foreach (string label in labels)
            for (int i = 0; i < 80; i++) store.Add(label, $"{label}-{i}", [1, i / 100f], i % 2);
        OutcomeHeadTrainingReport report = store.FitHead(labels, rank: 2, maxEpochs: 1, seed: 0).Report;
        Assert.Equal(320, report.TotalRecords);
        Assert.True(report.TrainRecords > 0 && report.ValidationRecords > 0 && report.ReportRecords > 0);
        Assert.Equal(320, report.TrainRecords + report.ValidationRecords + report.ReportRecords);
    }

    [Fact]
    public void CompilingOneOptionAllowsKeysRoundedToZero()
    {
        var tag = new VectorTag("experimental:test", new string('a', 40), "demo", 2);
        var store = new OutcomeStore(tag);
        for (int i = 0; i < 320; i++) store.Add("only", $"case-{i}", [1e-8f, 0], i % 2);
        OutcomeHeadTrainingResult result = store.FitHead(["only"], maxEpochs: 2, rank: 2);
        Assert.Equal("only", result.Head.Decide([0, 0]));
        Assert.Equal(320, result.Report.TotalRecords);
        Assert.Equal(0, result.Report.ValidationLoss);
    }
}
