using System.Diagnostics;
using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class LinearFamilyTests
{
    [Fact]
    public void TrainsGroupedFamilyWithSelectionAndReportSlices()
    {
        string directory = TemporaryDirectory();
        try
        {
            VennOption[] options = [new("account", Vector(1, 0)), new("billing", Vector(0, 1))];
            FamilyExample[] examples = Enumerable.Range(0, 16).Select(i =>
                new FamilyExample(options[i % 2].Label, Vector(i % 2 == 0 ? 1 : 0.1f + i * 0.01f,
                    i % 2 == 0 ? 0.1f + i * 0.01f : 1), i < 8 ? $"{i % 2}-{i / 4}" : $"row-{i}")).ToArray();
            int[] train = Enumerable.Range(0, 8).ToArray();
            int[] selection = [8, 9, 10, 11], report = [12, 13, 14, 15];
            var settings = new LinearFamilyOptions
            {
                Seed = 5,
                Folds = 2,
                Train = train,
                Selection = selection,
                Report = report,
                ClassWeights = new Dictionary<string, double> { ["account"] = 2 },
            };
            LinearChoiceFamily family = LinearChoiceFamily.Fit("grouped", Vector(0.5f, 0.5f), options, examples, settings);
            JsonObject info = family.Report;
            Assert.Equal("selection slice", info["temperature_source"]!.GetValue<string>());
            Assert.Equal("2-fold cross-validation log loss grouped by group_id", info["settings"]!["chosen_by"]!.GetValue<string>());
            Assert.Equal(new[] { 8, 4, 4 }, info["split_counts"]!.AsArray().Select(value => value!.GetValue<int>()));
            Assert.Equal(496, info["additional_report_items_needed"]!.GetValue<int>());
            Assert.False(family.Calibrated);
            Assert.Equal(5, info["cv_log_loss_by_C"]!.AsObject().Count);
            LinearChoiceHead expected = LinearChoiceHead.Fit(train.Select(i => examples[i].Vectors[0]).ToArray(),
                train.Select(i => i % 2).ToArray(), options, family.Head.C, train.Select(i => i % 2 == 0 ? 2d : 1d).ToArray());
            double[] expectedLogits = expected.Logits(examples[0].Vectors[0]);
            double[] actualLogits = family.Head.Logits(examples[0].Vectors[0]);
            for (int i = 0; i < expectedLogits.Length; i++) AssertClose(expectedLogits[i], actualLogits[i]);
            string path = family.Save(directory);
            LinearChoiceFamily loaded = LinearChoiceFamily.Load(path);
            Assert.Equal(family.Temperature, loaded.Temperature);
            Assert.Equal(family.Logits(examples[12].Vectors[0]), loaded.Logits(examples[12].Vectors[0]));
            Assert.Equal("selection slice", loaded.Report["temperature_source"]!.GetValue<string>());
            Assert.Throws<ArgumentException>(() => LinearChoiceFamily.Fit("grouped", Vector(1, 1), options, examples,
                settings with { Train = [0, 1, 4, 5], Selection = [2, 3], Report = [] }));
            Assert.Throws<ArgumentException>(() => LinearChoiceFamily.Fit("fields", Vector(1, 1), options,
                examples.Select(example => new FamilyExample(example.Label, new[] { example.Vectors[0] })).ToArray()));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LoadsUpstreamFamilyAndMatchesItsDecisions(bool variant)
    {
        string directory = TemporaryDirectory();
        try
        {
            JsonObject metadata = JsonNode.Parse(File.ReadAllText(Fixture("linear_family_upstream.json")))!.AsObject();
            string weights = variant ? "linear_family_variant" : "linear_family_upstream";
            metadata["weights"] = weights;
            string path = Path.Combine(directory, "family.json");
            File.WriteAllText(path, metadata.ToJsonString());
            File.Copy(Fixture(weights + ".npz"), Path.Combine(directory, weights + ".npz"));
            LinearChoiceFamily family = LinearChoiceFamily.Load(path);
            Assert.Equal("portable-upstream", family.Name);
            Assert.Equal(new[] { "account", "billing", "support" }, family.Labels);
            Assert.False(family.Calibrated);
            Assert.InRange(family.Head.C, 0.01, 100);

            using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Fixture("linear_family_oracle.json")));
            foreach (JsonElement row in oracle.RootElement.EnumerateArray())
            {
                float[] state = ReadFloats(row.GetProperty("state"));
                string[] labels = row.GetProperty("labels").EnumerateArray().Select(value => value.GetString()!).ToArray();
                double[] logits = family.Logits(state);
                double[] expectedLogits = row.GetProperty("logits").EnumerateArray().Select(value => value.GetDouble()).ToArray();
                for (int i = 0; i < logits.Length; i++) AssertClose(expectedLogits[i], logits[i]);
                JsonElement expected = row.GetProperty("answer");
                DecisionResult actual = family.Decide(state, labels);
                Assert.Equal(expected.GetProperty("answer").GetString(), actual.Answer);
                AssertClose(expected.GetProperty("confidence").GetDouble(), actual.Confidence);
                foreach (JsonProperty property in expected.GetProperty("probabilities").EnumerateObject())
                    AssertClose(property.Value.GetDouble(), actual.Probabilities[property.Name]);
            }
            float[] scaledState = ReadFloats(oracle.RootElement[1].GetProperty("state"));
            Assert.True(Math.Abs(family.Logits(scaledState)[0] - family.Head.Logits(scaledState)[0]) > 0.01);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void TrainedFamilyRoundTripsWithItsOptionsAndTemperature()
    {
        string directory = TemporaryDirectory();
        try
        {
            LinearChoiceFamily original = CreateFamily();
            float[] state = Vector(0.3f, 0.7f);
            string path = original.Save(directory);
            LinearChoiceFamily loaded = LinearChoiceFamily.Load(path);
            Assert.Equal(original.Name, loaded.Name);
            Assert.Equal(original.Temperature, loaded.Temperature);
            Assert.Equal(original.Head.C, loaded.Head.C);
            Assert.Equal(original.Head.Iterations, loaded.Head.Iterations);
            Assert.Equal(original.Logits(state), loaded.Logits(state));
            Assert.Equivalent(original.Decide(state, ["billing", "account"], 0.7), loaded.Decide(state, ["billing", "account"], 0.7));
            float[] instructions = loaded.Instructions;
            instructions[3] = 0;
            Assert.NotEqual(0, loaded.Instructions[3]);

            string replacement = original.Save(directory);
            Assert.Equal(path, replacement);
            Assert.Equal(original.Logits(state), LinearChoiceFamily.Load(replacement).Logits(state));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void RejectsEscapingWeightsPathsAndMalformedArrays()
    {
        string directory = TemporaryDirectory();
        try
        {
            JsonObject metadata = JsonNode.Parse(File.ReadAllText(Fixture("linear_family_upstream.json")))!.AsObject();
            string path = Path.Combine(directory, "family.json");
            metadata["weights"] = "..\\other";
            File.WriteAllText(path, metadata.ToJsonString());
            Assert.Throws<InvalidDataException>(() => LinearChoiceFamily.Load(path));

            metadata["weights"] = "weights";
            File.WriteAllText(path, metadata.ToJsonString());
            string weights = Path.Combine(directory, "weights.npz");
            File.Copy(Fixture("linear_family_upstream.npz"), weights);
            using (var archive = ZipFile.Open(weights, ZipArchiveMode.Update))
            {
                archive.GetEntry("W.npy")!.Delete();
                using Stream broken = archive.CreateEntry("W.npy").Open();
                broken.Write([0x93, (byte)'N']);
            }
            Assert.Throws<InvalidDataException>(() => LinearChoiceFamily.Load(path));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [SkippableFact]
    public void UpstreamLoadsAndAnswersWithADotNetTrainedFamily()
    {
        string? checkout = Environment.GetEnvironmentVariable("VENN_UPSTREAM_DIR");
        string? python = Environment.GetEnvironmentVariable("VENN_ORACLE_PYTHON");
        Skip.If(string.IsNullOrEmpty(checkout) || string.IsNullOrEmpty(python),
            "Set VENN_UPSTREAM_DIR and VENN_ORACLE_PYTHON to run the upstream interoperability test.");
        string directory = TemporaryDirectory();
        try
        {
            VennOption[] registered = [new("account", Vector(1, 0)), new("billing", Vector(0, 1))];
            FamilyExample[] examples = Enumerable.Range(0, 12).Select(i => new FamilyExample(registered[i % 2].Label,
                Vector(i % 2 == 0 ? 1 : 0.1f + i * 0.01f, i % 2 == 0 ? 0.1f + i * 0.01f : 1))).ToArray();
            LinearChoiceFamily family = LinearChoiceFamily.Fit("dotnet-family", Vector(0.5f, 0.5f), registered, examples,
                new LinearFamilyOptions { Folds = 2 });
            family.Save(Path.Combine(directory, "families"));
            string[][] subsets = [["account", "billing"], ["billing", "account"], ["account", "billing"]];
            float[][] states = [Vector(1, 0), Vector(0.4f, 1.2f), Vector(0.1f, 0.2f)];
            double?[] thresholds = [null, 0.9, null];
            var cases = states.Select((state, index) => new
            {
                state,
                labels = subsets[index],
                threshold = thresholds[index],
                expected = family.Decide(state, subsets[index], thresholds[index])
            }).ToArray();
            var payload = new
            {
                name = family.Name,
                question = family.Instructions,
                options = family.Head.Options.Select(option => new { label = option.Label, vector = option.Vector }),
                fit_vectors = examples.Select(example => example.Vectors[0]),
                fit_targets = Enumerable.Range(0, examples.Length).Select(i => i % 2),
                fit_c = family.Head.C,
                cases
            };
            string casesPath = Path.Combine(directory, "cases.json");
            File.WriteAllText(casesPath, JsonSerializer.Serialize(payload));
            var start = new ProcessStartInfo(python!) { RedirectStandardOutput = true, RedirectStandardError = true };
            foreach (string argument in new[] { Fixture("gen_linear_family_oracle.py"), "verify", checkout!,
                Path.Combine(AppContext.BaseDirectory, "models", "venn-1"), directory, casesPath })
                start.ArgumentList.Add(argument);
            using Process process = Process.Start(start)!;
            string output = process.StandardOutput.ReadToEnd();
            string error = process.StandardError.ReadToEnd();
            process.WaitForExit();
            Assert.True(process.ExitCode == 0, output + Environment.NewLine + error);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private static LinearChoiceFamily CreateFamily()
    {
        var options = new[] { new VennOption("account", Vector(1, 0)), new VennOption("billing", Vector(0, 1)) };
        float[][] states = [Vector(1, 0.1f), Vector(0.9f, 0.2f), Vector(0.1f, 1), Vector(0.2f, 0.9f)];
        LinearChoiceHead head = LinearChoiceHead.Fit(states, [0, 0, 1, 1], options, c: 10);
        float[] question = new float[768];
        question[3] = 1;
        return new LinearChoiceFamily("dotnet-family", head, question, temperature: 1.3);
    }

    private static float[] Vector(float first, float second)
    {
        var result = new float[768];
        result[0] = first;
        result[1] = second;
        return result;
    }

    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, name);
    private static float[] ReadFloats(JsonElement element) => element.EnumerateArray().Select(value => value.GetSingle()).ToArray();
    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(expected - actual) < 2e-5, $"Expected {expected}, got {actual}");
    private static string TemporaryDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "venn-family-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
