using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class ResidualFamilyTests
{
    private static readonly string ModelDirectory = Path.Combine(AppContext.BaseDirectory, "models", "venn-1");
    private static readonly string[] Labels = ["account", "billing", "support"];

    [Theory]
    [InlineData("lowrank", "rank16_bilinear", false)]
    [InlineData("fields", "rank16_bilinear", true)]
    [InlineData("mlp", "residual_mlp_hidden64", false)]
    public void LoadsUpstreamFamiliesAndMatchesTheirDecisions(string kind, string scorer, bool fields)
    {
        VennModel model = VennModel.Load(ModelDirectory);
        string directory = TemporaryDirectory();
        try
        {
            string stem = "residual_family_" + kind;
            File.Copy(Fixture(stem + ".pt"), Path.Combine(directory, stem + ".pt"));
            using (var stream = File.Create(Path.Combine(directory, stem + ".universal.pt")))
                TorchArchive.Save(stream, model.Universal.StateDictionary());
            JsonObject metadata = JsonNode.Parse(File.ReadAllText(Fixture(stem + ".json")))!.AsObject();
            string path = Path.Combine(directory, "family.json");
            File.WriteAllText(path, metadata.ToJsonString());
            ResidualChoiceFamily family = ResidualChoiceFamily.Load(path, model);
            metadata["k2_fallback"] = false;
            string direct = Path.Combine(directory, "direct.json");
            File.WriteAllText(direct, metadata.ToJsonString());
            ResidualChoiceFamily residual = ResidualChoiceFamily.Load(direct, model);
            Assert.Equal(scorer, family.Scorer);
            Assert.Equal(fields, family.Fields);
            Assert.Equal(Labels, family.Labels);
            Assert.Equal((bool)metadata["calibrated"]!, family.Calibrated);
            Assert.Equal((double)metadata["temperature"]!, family.Temperature);

            using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Fixture("residual_family_oracle.json")));
            int fallbackCases = 0;
            foreach (JsonElement row in oracle.RootElement.GetProperty(kind).EnumerateArray())
            {
                string[] labels = row.GetProperty("labels").EnumerateArray().Select(value => value.GetString()!).ToArray();
                double? threshold = row.GetProperty("threshold").ValueKind == JsonValueKind.Null ? null : row.GetProperty("threshold").GetDouble();
                double[] expectedLogits = row.GetProperty("logits").EnumerateArray().Select(value => value.GetDouble()).ToArray();
                double[] logits;
                DecisionResult actual;
                if (fields)
                {
                    float[][] state = row.GetProperty("state").EnumerateArray().Select(ReadFloats).ToArray();
                    logits = residual.FieldLogits(state, labels);
                    actual = family.DecideFields(state, labels, threshold);
                }
                else
                {
                    float[] state = ReadFloats(row.GetProperty("state"));
                    logits = residual.Logits(state, labels);
                    actual = family.Decide(state, labels, threshold);
                }
                Assert.Equal(expectedLogits.Length, logits.Length);
                for (int i = 0; i < logits.Length; i++) AssertClose(expectedLogits[i], logits[i], 5e-5);
                JsonElement expected = row.GetProperty("answer");
                Assert.Equal(expected.GetProperty("answer").GetString(), actual.Answer);
                Assert.Equal(expected.GetProperty("calibrated").GetBoolean(), actual.Calibrated);
                AssertClose(expected.GetProperty("confidence").GetDouble(), actual.Confidence, 2e-5);
                foreach (JsonProperty property in expected.GetProperty("probabilities").EnumerateObject())
                    AssertClose(property.Value.GetDouble(), actual.Probabilities[property.Name], 2e-5);
                if (labels.Length == 2 && family.K2Fallback) fallbackCases++;
            }
            Assert.Equal(family.K2Fallback, fallbackCases > 0);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void TrainsReportsAndRoundTripsAFamily()
    {
        VennModel model = VennModel.Load(ModelDirectory);
        (VennOption[] options, float[] question, FamilyExample[] examples) = Problem(60, fields: false, groups: false);
        ResidualChoiceFamily family = ResidualChoiceFamily.Fit(model, "dotnet-residual", question, options, examples,
            new ResidualFamilyOptions { Folds = 2, MaxEpochs = 3, Seed = 7 });
        JsonObject report = family.Report;
        Assert.Equal(60, (int)report["examples"]!);
        Assert.Equal("2-fold cross-validation", (string)report["settings"]!["chosen_by"]!);
        Assert.Equal(new[] { "0.001", "0.01", "0.1" }, report["cv_loss_by_weight_decay"]!.AsObject().Select(item => item.Key));
        Assert.All(report["cv_loss_by_weight_decay"]!.AsObject(), item => Assert.Equal(3, item.Value!.AsArray().Count));
        Assert.Equal("out-of-fold logits", (string)report["temperature_source"]!);
        Assert.False(family.Calibrated);
        Assert.Equal(500, (int)report["additional_report_items_needed"]!);
        Assert.InRange((double)report["cv_accuracy"]!, 0.5, 1);

        ResidualChoiceFamily same = ResidualChoiceFamily.Fit(model, "dotnet-residual", question, options, examples,
            new ResidualFamilyOptions { Folds = 2, MaxEpochs = 3, Seed = 7 });
        float[] probe = examples[4].Vectors[0];
        Assert.Equal(family.Logits(probe), same.Logits(probe));

        string directory = TemporaryDirectory();
        try
        {
            string path = family.Save(directory);
            ResidualChoiceFamily loaded = ResidualChoiceFamily.Load(path, model);
            string[] subset = ["support", "account", "billing"];
            double[] expected = family.Logits(probe, subset), actual = loaded.Logits(probe, subset);
            for (int i = 0; i < expected.Length; i++) AssertClose(expected[i], actual[i], 2e-5);
            Assert.Equal(family.Decide(probe, subset).Answer, loaded.Decide(probe, subset).Answer);
            Assert.True(JsonNode.DeepEquals(family.Report, loaded.Report), loaded.Report.ToJsonString());

            Assert.Equal(path, loaded.Save(directory));
            Assert.Equal(3, Directory.GetFiles(directory).Length);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void TrainsFieldFamiliesWithGroupsAndASplit()
    {
        VennModel model = VennModel.Load(ModelDirectory);
        (VennOption[] options, float[] question, FamilyExample[] examples) = Problem(45, fields: true, groups: true);
        int[] train = Enumerable.Range(0, 30).ToArray(), selection = Enumerable.Range(30, 6).ToArray(), report = Enumerable.Range(36, 9).ToArray();
        ResidualChoiceFamily family = ResidualChoiceFamily.Fit(model, "dotnet-fields", question, options, examples,
            new ResidualFamilyOptions { Folds = 3, MaxEpochs = 2, BalancedClassWeights = true, Train = train, Selection = selection, Report = report });
        JsonObject info = family.Report;
        Assert.True(family.Fields);
        Assert.Equal("3-fold cross-validation grouped by group_id", (string)info["settings"]!["chosen_by"]!);
        Assert.Equal("selection slice", (string)info["temperature_source"]!);
        Assert.Equal("balanced", (string)info["class_weight"]!);
        Assert.Equal(new[] { 30, 6, 9 }, info["split_counts"]!.AsArray().Select(value => (int)value!));
        Assert.Equal(491, (int)info["additional_report_items_needed"]!);
        Assert.NotNull(info["report_accuracy"]);
        DecisionResult result = family.DecideFields(examples[0].Vectors);
        Assert.InRange(result.Probabilities.Values.Sum(), 0.999999, 1.000001);
        Assert.Throws<ArgumentException>(() => family.Decide(examples[0].Vectors[0]));
        Assert.Throws<ArgumentException>(() => ResidualChoiceFamily.Fit(model, "bad", question, options, examples,
            new ResidualFamilyOptions { Train = [0, 1, 2], Report = [3, 4, 5] }));
    }

    [SkippableFact]
    public void UpstreamLoadsAndAnswersWithADotNetTrainedFamily()
    {
        string? checkout = Environment.GetEnvironmentVariable("VENN_UPSTREAM_DIR");
        string? python = Environment.GetEnvironmentVariable("VENN_ORACLE_PYTHON");
        Skip.If(string.IsNullOrEmpty(checkout) || string.IsNullOrEmpty(python),
            "Set VENN_UPSTREAM_DIR and VENN_ORACLE_PYTHON to run the upstream interoperability test.");
        VennModel model = VennModel.Load(ModelDirectory);
        string directory = TemporaryDirectory();
        try
        {
            foreach (bool fields in new[] { false, true })
            {
                (VennOption[] options, float[] question, FamilyExample[] examples) = Problem(45, fields, groups: false);
                ResidualChoiceFamily family = ResidualChoiceFamily.Fit(model, fields ? "dotnet-fields" : "dotnet-single", question, options,
                    examples, new ResidualFamilyOptions { Folds = 2, MaxEpochs = 2 });
                string registry = Path.Combine(directory, fields ? "fields" : "single");
                family.Save(Path.Combine(registry, "families"));
                float[] asked = (float[])question.Clone();
                asked[4] = 0;
                asked[7] = 0.6f;
                ResidualChoiceFamily bound = family.WithInstructions(asked);
                string[][] subsets = [Labels, ["support", "account"], ["billing", "support", "account"], ["billing"]];
                var cases = subsets.SelectMany((subset, index) => new[] { examples[index], examples[index + 20] }.Select(example => new
                {
                    state = fields ? (object)example.Vectors.Select(vector => vector.Select(value => value * 1.7f).ToArray()).ToArray() : example.Vectors[0],
                    labels = subset,
                    threshold = index == 2 ? 0.9 : (double?)null,
                    logits = fields ? NoFallback(family, model, registry).WithInstructions(asked).FieldLogits(example.Vectors.Select(vector => vector.Select(value => value * 1.7f).ToArray()).ToArray(), subset)
                        : NoFallback(family, model, registry).WithInstructions(asked).Logits(example.Vectors[0], subset),
                    expected = fields ? bound.DecideFields(example.Vectors.Select(vector => vector.Select(value => value * 1.7f).ToArray()).ToArray(), subset, index == 2 ? 0.9 : null)
                        : bound.Decide(example.Vectors[0], subset, index == 2 ? 0.9 : null),
                })).ToArray();
                var payload = new
                {
                    name = family.Name,
                    question = asked,
                    options = options.Select(option => new { label = option.Label, vector = option.Vector }),
                    temperature = family.Temperature,
                    k2_fallback = family.K2Fallback,
                    cases,
                };
                string casesPath = Path.Combine(directory, (fields ? "fields" : "single") + ".json");
                File.WriteAllText(casesPath, JsonSerializer.Serialize(payload));
                var start = new ProcessStartInfo(python!) { RedirectStandardOutput = true, RedirectStandardError = true };
                foreach (string argument in new[] { Fixture("gen_residual_family_oracle.py"), "verify", checkout!, ModelDirectory, registry, casesPath })
                    start.ArgumentList.Add(argument);
                using Process process = Process.Start(start)!;
                Task<string> error = process.StandardError.ReadToEndAsync();
                string output = process.StandardOutput.ReadToEnd();
                process.WaitForExit();
                Assert.True(process.ExitCode == 0, output + Environment.NewLine + error.Result);
            }
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private static ResidualChoiceFamily NoFallback(ResidualChoiceFamily family, VennModel model, string registry)
    {
        string path = Directory.GetFiles(Path.Combine(registry, "families"), "*.json").Single();
        JsonObject metadata = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
        if (!family.K2Fallback) return ResidualChoiceFamily.Load(path, model);
        metadata["k2_fallback"] = false;
        string copy = Path.Combine(Path.GetDirectoryName(registry)!, Path.GetFileName(registry) + "-direct.json");
        File.WriteAllText(copy, metadata.ToJsonString());
        foreach (string file in Directory.GetFiles(Path.Combine(registry, "families"), "*.pt"))
            File.Copy(file, Path.Combine(Path.GetDirectoryName(registry)!, Path.GetFileName(file)), overwrite: true);
        return ResidualChoiceFamily.Load(copy, model);
    }

    private static (VennOption[] Options, float[] Question, FamilyExample[] Examples) Problem(int count, bool fields, bool groups)
    {
        var random = new Random(count + (fields ? 1 : 0));
        VennOption[] options = Labels.Select((label, i) =>
        {
            var vector = new float[VennModel.Dimensions];
            vector[i] = 1.5f;
            vector[5 + i] = 0.3f;
            return new VennOption(label, vector);
        }).ToArray();
        float[] question = new float[VennModel.Dimensions];
        question[4] = 0.8f;
        FamilyExample[] examples = Enumerable.Range(0, count).Select(index =>
        {
            int label = index % 3;
            float[][] vectors = Enumerable.Range(0, fields ? 2 : 1).Select(field =>
            {
                var vector = new float[VennModel.Dimensions];
                vector[label] = 1;
                vector[3 + field] = 0.3f;
                for (int i = 0; i < 8; i++) vector[i] += (float)(random.NextDouble() - 0.5) * 0.8f;
                for (int i = 8; i < vector.Length; i++) vector[i] += (float)(random.NextDouble() - 0.5) * 0.02f;
                return vector;
            }).ToArray();
            string? group = groups ? $"g{index / 3 * 3 + label}" : null;
            return fields ? new FamilyExample(Labels[label], vectors, group) : new FamilyExample(Labels[label], vectors[0], group);
        }).ToArray();
        return (options, question, examples);
    }

    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, name);
    private static float[] ReadFloats(JsonElement element) => element.EnumerateArray().Select(value => value.GetSingle()).ToArray();
    private static void AssertClose(double expected, double actual, double tolerance)
        => Assert.True(Math.Abs(expected - actual) < tolerance, $"Expected {expected}, got {actual}");
    private static string TemporaryDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "venn-residual-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    [Theory]
    [InlineData(100, false)]
    [InlineData(2000, false)]
    [InlineData(100, true)]
    [InlineData(2000, true)]
    public void ScorerGradientsMatchFiniteDifferences(int examples, bool fields)
    {
        VennModel model = VennModel.Load(ModelDirectory);
        var random = new Random(examples + (fields ? 1 : 0));
        const int classes = 4, rows = 3;
        int fieldCount = fields ? 3 : 1;
        float[][] options = Enumerable.Range(0, classes).Select(_ => RandomVector(random, normalize: false)).ToArray();
        float[] question = RandomVector(random, normalize: false);
        float[][][] states = Enumerable.Range(0, rows)
            .Select(_ => Enumerable.Range(0, fieldCount).Select(_ => RandomVector(random, normalize: true)).ToArray()).ToArray();
        UniversalHead universal = model.Universal;
        var data = new FamilyData(universal, universal.CreateBasis(question, options), question, options, states, fieldCount, fields);
        var scorer = new FamilyScorer(examples, fields);
        for (int i = 0; i < scorer.Count; i++) scorer.Parameters[i] = (random.NextDouble() - 0.5) * 0.1;
        (int Row, int[] Options, int Target)[] episodes = [(0, [2, 0, 3], 1), (1, [1, 3], 2), (2, [3, 1, 0, 2], 0)];
        double[] weights = [1.0, 0.5, 2.0];

        var constants = new FamilyScorer.Constants(classes);
        var work = new FamilyScorer.Work(classes, fieldCount, universal.Hidden, !scorer.LowRank);
        double Loss()
        {
            scorer.Prepare(data, constants);
            double total = 0;
            for (int e = 0; e < episodes.Length; e++)
                total += weights[e] * scorer.Evaluate(data, constants, episodes[e].Row, episodes[e].Options, episodes[e].Target, 0, null, work);
            return total;
        }

        var gradient = new FamilyScorer.Gradient(scorer.Count, classes);
        scorer.Prepare(data, constants);
        for (int e = 0; e < episodes.Length; e++)
            scorer.Evaluate(data, constants, episodes[e].Row, episodes[e].Options, episodes[e].Target, weights[e], gradient, work);
        scorer.Finish(data, gradient);

        int checkedCount = 0;
        for (int sample = 0; sample < 400; sample++)
        {
            int index = random.Next(scorer.Count);
            double original = scorer.Parameters[index];
            const double step = 1e-5;
            scorer.Parameters[index] = original + step;
            double plus = Loss();
            scorer.Parameters[index] = original - step;
            double minus = Loss();
            scorer.Parameters[index] = original;
            double numeric = (plus - minus) / (2 * step), analytic = gradient.Values[index];
            Assert.True(Math.Abs(numeric - analytic) <= 1e-6 + 1e-4 * Math.Abs(numeric),
                $"Parameter {index}: analytic {analytic}, numeric {numeric}");
            if (numeric != 0) checkedCount++;
        }
        Assert.True(checkedCount > 50);
    }

    private static float[] RandomVector(Random random, bool normalize)
    {
        var vector = new float[VennModel.Dimensions];
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(random.NextDouble() - 0.5);
        if (normalize)
        {
            double norm = Math.Sqrt(vector.Sum(value => (double)value * value));
            for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
        }
        return vector;
    }
}
