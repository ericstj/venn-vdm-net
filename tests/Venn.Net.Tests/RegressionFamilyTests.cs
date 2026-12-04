using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using VennNet;
using Xunit;

namespace VennNetTests;

public class RegressionFamilyTests
{
    private static readonly string ModelDirectory = Path.Combine(AppContext.BaseDirectory, "models", "venn-1");
    private static readonly string[] CaseNames = ["ridge", "ridge-primal", "ridge-cv", "kernel", "inputs", "kernel-inputs"];
    public static TheoryData<string> Cases => new(CaseNames);

    [Theory]
    [InlineData(0UL, new[] { 0.6369616873214543, 0.2697867137638703, 0.04097352393619469 }, new[] { 2, 9, 3, 10, 0, 4, 7, 5, 1, 8, 6 }, 0.033585575305464355, new[] { 109, 84, 7, 132, 229 })]
    [InlineData(7UL, new[] { 0.625095466604667, 0.8972138009695755, 0.7756856902451935 }, new[] { 3, 10, 6, 8, 1, 9, 0, 7, 4, 5, 2 }, 0.2784256121007733, new[] { 155, 93, 255, 163, 275 })]
    [InlineData(1099511627781UL, new[] { 0.004739459374490829, 0.3725845824112115, 0.5872294266977701 }, new[] { 9, 2, 7, 3, 4, 1, 10, 5, 6, 0, 8 }, 0.17601582374235958, new[] { 257, 64, 265, 157, 181 })]
    public void NumpyRandomMatchesDefaultRng(ulong seed, double[] random, int[] permutation, double next, int[] large)
    {
        var rng = new NumpyRandom(seed);
        Assert.Equal(random, rng.NextDoubles(3));
        Assert.Equal(permutation, rng.Permutation(11));
        Assert.Equal(next, rng.NextDouble());
        Assert.Equal(large, rng.Permutation(300)[..5]);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void LoadsUpstreamFamiliesAndMatchesTheirAnswers(string name)
    {
        OracleCase oracle = Oracle(name);
        RegressionFamily family = RegressionFamily.Load(Fixture($"regression_family_{name}.json"));
        Assert.Equal($"regression-{name}", family.Name);
        Assert.Equal(oracle.Inputs.Length > 0 || oracle.Prompt != "Classification", family.TextOnly);
        AssertAnswers(oracle.Answers, family.Predict(oracle.Probes, oracle.ProbeTexts), 1e-12);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void FitsTheFamilyUpstreamFits(string name)
    {
        OracleCase oracle = Oracle(name);
        RegressionFamily family = RegressionFamily.Fit($"regression-{name}", oracle.States, oracle.Targets, oracle.Options);
        AssertJsonClose(oracle.Report, family.Report, "report");
        AssertAnswers(oracle.Answers, family.Predict(oracle.Probes, oracle.ProbeTexts), 1e-8);

        string directory = TemporaryDirectory();
        try
        {
            string saved = family.Save(directory);
            JsonNode upstream = JsonNode.Parse(File.ReadAllText(Fixture($"regression_family_{name}.json")))!;
            AssertJsonClose(upstream, JsonNode.Parse(File.ReadAllText(saved)), "metadata");
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void SavesLoadsAndReplacesAFamily()
    {
        OracleCase oracle = Oracle("inputs");
        RegressionFamily family = RegressionFamily.Fit("round-trip", oracle.States, oracle.Targets, oracle.Options);
        string directory = TemporaryDirectory();
        try
        {
            string first = family.Save(directory);
            string path = family.Save(directory);
            Assert.Equal(first, path);
            Assert.Single(Directory.GetFiles(directory, "*.npz"));
            RegressionFamily loaded = RegressionFamily.Load(path);
            Assert.Equal(family.Inputs, loaded.Inputs);
            Assert.Equal("SentenceSimilarity", loaded.Prompt);
            Assert.Equal(family.IntervalOffsets, loaded.IntervalOffsets);
            Assert.Equal(family.Predict(oracle.Probes, oracle.ProbeTexts), loaded.Predict(oracle.Probes, oracle.ProbeTexts));
            Assert.Throws<ArgumentException>(() => loaded.Predict(oracle.Probes));

            JsonObject metadata = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
            metadata["prompt"] = "invalid";
            File.WriteAllText(path, metadata.ToJsonString());
            Assert.Throws<InvalidDataException>(() => RegressionFamily.Load(path));
            metadata["prompt"] = "SentenceSimilarity";
            metadata["text_only"] = false;
            File.WriteAllText(path, metadata.ToJsonString());
            Assert.Throws<InvalidDataException>(() => RegressionFamily.Load(path));
            metadata["text_only"] = true;
            metadata["head_scalars"]!["scale"] = 0.1;
            File.WriteAllText(path, metadata.ToJsonString());
            Assert.Throws<InvalidDataException>(() => RegressionFamily.Load(path));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [SkippableFact]
    public void UpstreamLoadsAndAnswersWithDotNetFittedFamilies()
    {
        string? checkout = Environment.GetEnvironmentVariable("VENN_UPSTREAM_DIR");
        string? python = Environment.GetEnvironmentVariable("VENN_ORACLE_PYTHON");
        Skip.If(string.IsNullOrEmpty(checkout) || string.IsNullOrEmpty(python),
            "Set VENN_UPSTREAM_DIR and VENN_ORACLE_PYTHON to run the upstream interoperability test.");
        string directory = TemporaryDirectory();
        try
        {
            string registry = Path.Combine(directory, "registry");
            var payload = new List<object>();
            foreach (string name in CaseNames)
            {
                OracleCase oracle = Oracle(name);
                RegressionFamily family = RegressionFamily.Fit($"dotnet-{name}", oracle.States, oracle.Targets, oracle.Options);
                family.Save(Path.Combine(registry, "families"));
                payload.Add(new
                {
                    name = family.Name,
                    states = oracle.Probes,
                    texts = oracle.ProbeTexts,
                    expected = family.Predict(oracle.Probes, oracle.ProbeTexts),
                });
            }
            string casesPath = Path.Combine(directory, "cases.json");
            File.WriteAllText(casesPath, JsonSerializer.Serialize(payload));
            var start = new ProcessStartInfo(python!) { RedirectStandardOutput = true, RedirectStandardError = true };
            foreach (string argument in new[] { Fixture("gen_regression_family_oracle.py"), "verify", checkout!, ModelDirectory, registry, casesPath })
                start.ArgumentList.Add(argument);
            using Process process = Process.Start(start)!;
            Task<string> error = process.StandardError.ReadToEndAsync();
            string output = process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            Assert.True(process.ExitCode == 0, output + Environment.NewLine + error.Result);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private sealed record OracleCase(float[][] States, double[] Targets, RegressionFamilyOptions Options, float[][] Probes,
        string[]? ProbeTexts, string[] Inputs, string Prompt, JsonNode Report, JsonArray Answers);

    // Regenerates the oracle's states: numpy default_rng(seed).random((rows, 768)) - 0.5, the first four columns times 8.
    private static OracleCase Oracle(string name)
    {
        JsonObject oracle = JsonNode.Parse(File.ReadAllText(Fixture("regression_family_oracle.json")))![name]!.AsObject();
        int rows = oracle["rows"]!.GetValue<int>();
        var rng = new NumpyRandom((ulong)oracle["seed"]!.GetValue<int>());
        float[][] states = Enumerable.Range(0, rows).Select(_ => rng.NextDoubles(VennModel.Dimensions)
            .Select((value, j) => (float)(j < 4 ? (value - 0.5) * 8 : value - 0.5)).ToArray()).ToArray();
        float[] probe = rng.NextDoubles(VennModel.Dimensions).Select(value => (float)(value - 0.5)).ToArray();
        float[][] probes = [states[0], states[5].Select(value => value * 2.5f).ToArray(), probe];

        JsonObject options = oracle["options"]!.AsObject();
        int[]? Indices(string key) => options["split"]?[key]?.AsArray().Select(value => value!.GetValue<int>()).ToArray();
        string[] inputs = options["inputs"]?.AsArray().Select(value => value!.GetValue<string>()).ToArray() ?? [];
        string prompt = options["prompt"]?.GetValue<string>() ?? "Classification";
        bool split = options["split"] is not null;
        var settings = new RegressionFamilyOptions
        {
            Form = options["form"]?.GetValue<string>() == "kernel_ridge" ? RegressionForm.KernelRidge : RegressionForm.Ridge,
            Seed = options["seed"]?.GetValue<int>() ?? 0,
            Folds = options["cv"]?["folds"]?.GetValue<int>() ?? 5,
            Repeats = options["cv"]?["repeats"]?.GetValue<int>() ?? 3,
            Alphas = options["alphas"]?.AsArray().Select(value => value!.GetValue<double>()).ToArray(),
            Prompt = prompt,
            Inputs = inputs,
            Texts = oracle["texts"]?.AsArray().Select(value => value!.GetValue<string>()).ToArray(),
            Train = split ? Indices("train") ?? [] : null,
            Selection = split ? Indices("selection") ?? [] : null,
            Report = split ? Indices("report") ?? [] : null,
        };
        return new OracleCase(states, oracle["targets"]!.AsArray().Select(value => value!.GetValue<double>()).ToArray(), settings, probes,
            oracle["probe_texts"]?.AsArray().Select(value => value!.GetValue<string>()).ToArray(), inputs, prompt,
            oracle["report"]!, oracle["answers"]!.AsArray());
    }

    private static void AssertAnswers(JsonArray expected, RegressionAnswer[] actual, double tolerance)
    {
        Assert.Equal(expected.Count, actual.Length);
        for (int i = 0; i < actual.Length; i++)
        {
            JsonNode answer = expected[i]!;
            AssertClose(answer["score"]!.GetValue<double>(), actual[i].Score, tolerance);
            AssertClose(answer["interval"]![0]!.GetValue<double>(), actual[i].Lower, tolerance);
            AssertClose(answer["interval"]![1]!.GetValue<double>(), actual[i].Upper, tolerance);
            Assert.Equal(answer["interval_level"]!.GetValue<double>(), actual[i].Level);
            Assert.Equal(answer["calibrated"]!.GetValue<bool>(), actual[i].Calibrated);
        }
    }

    // Compares structure, key order and values; numbers agree to 1e-7 relative. Timing, checksums and weight-file names differ by design.
    private static void AssertJsonClose(JsonNode? expected, JsonNode? actual, string path)
    {
        if (expected is null || actual is null)
        {
            Assert.True(expected is null && actual is null, $"{path}: expected {expected?.ToJsonString() ?? "null"}, got {actual?.ToJsonString() ?? "null"}");
            return;
        }
        switch (expected)
        {
            case JsonObject expectedObject:
                JsonObject actualObject = Assert.IsType<JsonObject>(actual);
                Assert.True(expectedObject.Select(item => item.Key).SequenceEqual(actualObject.Select(item => item.Key)),
                    $"{path}: keys {string.Join(",", expectedObject.Select(item => item.Key))} != {string.Join(",", actualObject.Select(item => item.Key))}");
                foreach (var (key, value) in expectedObject)
                {
                    if (key is "seconds" or "checksum" or "weights") continue;
                    AssertJsonClose(value, actualObject[key], $"{path}.{key}");
                }
                break;
            case JsonArray expectedArray:
                JsonArray actualArray = Assert.IsType<JsonArray>(actual);
                Assert.True(expectedArray.Count == actualArray.Count, $"{path}: {expectedArray.Count} != {actualArray.Count} items");
                for (int i = 0; i < expectedArray.Count; i++) AssertJsonClose(expectedArray[i], actualArray[i], $"{path}[{i}]");
                break;
            default:
                if (expected.GetValueKind() == JsonValueKind.Number)
                {
                    double e = double.Parse(expected.ToJsonString()), a = double.Parse(actual.ToJsonString());
                    Assert.True(Math.Abs(e - a) <= 1e-7 * Math.Max(1, Math.Abs(e)), $"{path}: expected {e}, got {a}");
                }
                else Assert.True(JsonNode.DeepEquals(expected, actual), $"{path}: expected {expected.ToJsonString()}, got {actual.ToJsonString()}");
                break;
        }
    }

    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, name);
    private static void AssertClose(double expected, double actual, double tolerance)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"Expected {expected}, got {actual}");
    private static string TemporaryDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "venn-regression-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
