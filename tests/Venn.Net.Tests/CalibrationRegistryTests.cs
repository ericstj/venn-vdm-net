using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class CalibrationRegistryTests
{
    [Fact]
    public void FitsAndPersistsUpstreamTemperaturePerFamilyAndKind()
    {
        (float[][] logits, int[] targets) = Rows();
        string directory = TemporaryDirectory();
        try
        {
            string path = Path.Combine(directory, "calibrations.json");
            var registry = new CalibrationRegistry(path);
            double temperature = registry.Fit("routing", logits, targets);
            Assert.InRange(temperature, 5.3828, 5.3832);
            Assert.Equal(temperature, registry.GetTemperature("routing"));
            Assert.Equal(2, registry.GetTemperature("routing", "Score", 2));

            var loaded = new CalibrationRegistry(path);
            Assert.Equal(temperature, loaded.GetTemperature("routing"));
            loaded.Fit("routing", logits, targets, "Score");
            Assert.Collection(loaded.Temperatures, _ => { }, _ => { });
            Assert.True(loaded.Delete("routing"));
            Assert.False(loaded.Delete("routing"));
            Assert.Single(new CalibrationRegistry(path).Temperatures);
            using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(path));
            Assert.Equal(temperature, document.RootElement.GetProperty("routing/Score").GetDouble());
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void RejectsInvalidCalibrationDataAndRegistryValues()
    {
        (float[][] logits, int[] targets) = Rows();
        string directory = TemporaryDirectory();
        string invalidPath = Path.Combine(Path.GetTempPath(), "venn-invalid-calibration-" + Guid.NewGuid().ToString("N") + ".json");
        try
        {
            var registry = new CalibrationRegistry(Path.Combine(directory, "calibrations.json"));
            Assert.Throws<ArgumentException>(() => registry.Fit("small", logits[..199], targets[..199]));
            Assert.Throws<ArgumentException>(() => registry.Fit("wrong-count", logits, targets[..^1]));
            Assert.Throws<ArgumentException>(() => registry.Fit("bad-target", logits, [.. targets[..^1], 4]));
            float[][] invalid = [.. logits];
            invalid[0] = [float.NaN, 0, 0, 0];
            Assert.Throws<ArgumentException>(() => registry.Fit("nonfinite", invalid, targets));
            Assert.Throws<ArgumentOutOfRangeException>(() => registry.GetTemperature("x", fallback: 0));

            File.WriteAllText(invalidPath, "{\"x/Choice\":0}");
            Assert.Throws<InvalidDataException>(() => new CalibrationRegistry(invalidPath));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
            File.Delete(invalidPath);
        }
    }

    [Fact]
    public void RegisteredTemperatureCanBeAppliedToPreparedQuestion()
    {
        (float[][] logits, int[] targets) = Rows();
        string directory = TemporaryDirectory();
        try
        {
            var registry = new CalibrationRegistry(Path.Combine(directory, "calibrations.json"));
            registry.Fit("routing", logits, targets);
            double temperature = registry.GetTemperature("routing");
            VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));
            var question = model.Prepare(UnitVector(2), [new VennOption("option", UnitVector(0)), new VennOption("other", UnitVector(1))]);
            float[] state = UnitVector(0);
            double[] raw = question.Logits(state).Select(value => (double)value).ToArray();
            DecisionResult answer = question.Choice(state, temperature: temperature);
            double max = raw.Max(), denominator = raw.Sum(value => Math.Exp((value - max) / temperature));
            Assert.Equal(Math.Exp((raw[0] - max) / temperature) / denominator, answer.Probabilities["option"], 12);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private static (float[][] Logits, int[] Targets) Rows()
    {
        const int rows = 240, classes = 4;
        var logits = new float[rows][];
        var targets = new int[rows];
        for (int i = 0; i < rows; i++)
        {
            targets[i] = (i * 3 + 1) % classes;
            logits[i] = new float[classes];
            for (int j = 0; j < classes; j++)
                logits[i][j] = (float)(((i * 17 + j * 11) % 23 - 11) * 0.17 + (j == targets[i] ? 0.25 : 0));
        }
        return (logits, targets);
    }

    private static string TemporaryDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "venn-calibration-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static float[] UnitVector(int index)
    {
        var result = new float[VennModel.Dimensions];
        result[index] = 1;
        return result;
    }
}
