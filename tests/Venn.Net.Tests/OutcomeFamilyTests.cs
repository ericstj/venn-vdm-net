using System.Diagnostics;
using System.IO.Compression;
using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class OutcomeFamilyTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LoadsUpstreamFamilyWithStridedTensorsAndByteOrder(bool bigEndian)
    {
        string directory = TemporaryDirectory();
        try
        {
            string path = Path.Combine(directory, "upstream.pt");
            File.Copy(Fixture("outcome_family_upstream.pt"), path);
            if (bigEndian) MakeBigEndian(path);
            BilinearOutcomeFamily family = BilinearOutcomeFamily.Load(path);
            var tag = new VectorTag("experimental:oracle", new string('a', 40), "test-3", 3, "query", "context");
            Assert.Equal(new[] { "account", "billing", "support" }, family.Head.Labels);
            Assert.Equal(OutcomeTrainingObjective.AdvantageWeightedRegression, family.Objective);
            Assert.True(family.Minimize);
            Assert.Equal(5, family.K);
            Assert.True(family.ExactMatch);
            Assert.Equal(-0.2, family.UnsupportedValue);
            Assert.Equal("upstream \u03a9", family.Report.GetProperty("note").GetString());
            Assert.True(family.Report.GetProperty("labels").GetProperty("tau").GetDouble() > 0);
            Assert.Equal(384, family.Report.GetProperty("records").GetProperty("total").GetInt32());
            using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Fixture("outcome_family_oracle.json")));
            foreach (JsonElement row in oracle.RootElement.EnumerateArray())
            {
                float[] vector = Floats(row.GetProperty("state"));
                double[] scores = family.Scores(vector, tag);
                double[] expected = row.GetProperty("scores").EnumerateArray().Select(value => value.GetDouble()).ToArray();
                for (int i = 0; i < scores.Length; i++) AssertClose(expected[i], scores[i]);
                Assert.Equal(row.GetProperty("answer").GetString(), family.Decide(vector, tag));
            }
            Assert.Throws<ArgumentException>(() => family.Decide([1, 0, 0],
                new VectorTag("experimental:oracle", new string('a', 40), "different", 3)));
            string saved = Path.Combine(directory, "roundtrip.pt");
            family.Save(saved);
            BilinearOutcomeFamily loaded = BilinearOutcomeFamily.Load(saved);
            Assert.Equal(family.Report.ToString(), loaded.Report.ToString());
            Assert.Equal(family.Scores([1, 0, 0], tag), loaded.Scores([1, 0, 0], tag));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void RejectsUnsupportedPickleGlobalsAndDuplicateEntries()
    {
        string directory = TemporaryDirectory();
        try
        {
            string path = Path.Combine(directory, "bad.pt");
            File.Copy(Fixture("outcome_family_upstream.pt"), path);
            using (var archive = ZipFile.Open(path, ZipArchiveMode.Update))
            {
                ZipArchiveEntry entry = archive.Entries.Single(item => item.FullName.EndsWith("/data.pkl", StringComparison.Ordinal));
                string name = entry.FullName;
                entry.Delete();
                using Stream destination = archive.CreateEntry(name).Open();
                destination.Write([0x80, 2, (byte)'c', (byte)'o', (byte)'s', (byte)'\n', (byte)'s', (byte)'y', (byte)'s', (byte)'t', (byte)'e', (byte)'m', (byte)'\n', (byte)'.']);
            }
            Assert.Throws<InvalidDataException>(() => BilinearOutcomeFamily.Load(path));
            File.Copy(Fixture("outcome_family_upstream.pt"), path, overwrite: true);
            using (var archive = ZipFile.Open(path, ZipArchiveMode.Update))
            {
                string name = archive.Entries.Single(item => item.FullName.EndsWith("/data.pkl", StringComparison.Ordinal)).FullName;
                archive.CreateEntry(name);
            }
            Assert.Throws<InvalidDataException>(() => BilinearOutcomeFamily.Load(path));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RejectsCyclicOrExpandedMetadata(bool cyclic)
    {
        string directory = TemporaryDirectory();
        try
        {
            string path = Path.Combine(directory, "bad-report.pt");
            File.Copy(Fixture("outcome_family_upstream.pt"), path);
            using (var archive = ZipFile.Open(path, ZipArchiveMode.Update))
            {
                ZipArchiveEntry entry = archive.Entries.Single(item => item.FullName.EndsWith("/data.pkl", StringComparison.Ordinal));
                string name = entry.FullName;
                using var buffer = new MemoryStream();
                using (Stream source = entry.Open()) source.CopyTo(buffer);
                byte[] pickle = buffer.ToArray();
                byte[] reportMarker = [(byte)'X', 6, 0, 0, 0, .. "report"u8.ToArray()];
                int reportIndex = pickle.AsSpan().IndexOf(reportMarker);
                Assert.True(reportIndex >= 0 && pickle[reportIndex + 13] == '}' && pickle[reportIndex + 14] == 'q');
                Assert.Equal(new byte[] { (byte)'u', (byte)'u', (byte)'.' }, pickle[^3..]);
                byte reportMemo = pickle[reportIndex + 15];
                entry.Delete();
                using Stream destination = archive.CreateEntry(name).Open();
                using var writer = new BinaryWriter(destination);
                writer.Write(pickle.AsSpan(0, pickle.Length - 3));
                writer.Write((byte)'X');
                writer.Write(4);
                writer.Write("test"u8);
                if (cyclic)
                {
                    writer.Write((byte)'h');
                    writer.Write(reportMemo);
                }
                else
                {
                    writer.Write((byte)']');
                    writer.Write((byte)'(');
                    writer.Write((byte)'X');
                    writer.Write(100_000);
                    writer.Write(new byte[100_000]);
                    writer.Write((byte)'q');
                    writer.Write((byte)250);
                    for (int i = 0; i < 42; i++) { writer.Write((byte)'h'); writer.Write((byte)250); }
                    writer.Write((byte)'e');
                }
                writer.Write(pickle.AsSpan(pickle.Length - 3));
            }
            Assert.Throws<InvalidDataException>(() => BilinearOutcomeFamily.Load(path));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [SkippableFact]
    public void UpstreamLoadsAndScoresADotNetTrainedFamily()
    {
        string? checkout = Environment.GetEnvironmentVariable("VENN_UPSTREAM_DIR");
        string? python = Environment.GetEnvironmentVariable("VENN_ORACLE_PYTHON");
        Skip.If(string.IsNullOrEmpty(checkout) || string.IsNullOrEmpty(python),
            "Set VENN_UPSTREAM_DIR and VENN_ORACLE_PYTHON to run the upstream interoperability test.");
        string directory = TemporaryDirectory();
        try
        {
            var tag = new VectorTag("experimental:interop", new string('a', 40), "test-2", 2, "state");
            var store = new OutcomeStore(tag);
            for (int i = 0; i < 320; i++)
            {
                bool first = i % 2 == 0;
                store.Add(first ? "account" : "billing", $"case-{i}",
                    first ? [1f, 0.1f] : [0.1f, 1f], first ? 0.8 : 0.3);
            }
            OutcomeHeadTrainingResult training = store.FitHead(["account", "billing"],
                OutcomeTrainingObjective.AdvantageWeightedRegression, k: 3, rank: 2, maxEpochs: 2);
            var family = new BilinearOutcomeFamily(training.Head, tag, training.Report.Objective,
                k: 3, unsupportedValue: -0.5, report: training.Report);
            string familyPath = Path.Combine(directory, "family.pt");
            family.Save(familyPath);
            BilinearOutcomeFamily imported = BilinearOutcomeFamily.Load(familyPath);
            float[][] states = [[1, 0], [0, 1], [0.2f, 0.8f]];
            foreach (float[] state in states)
            {
                double[] before = family.Scores(state, tag), after = imported.Scores(state, tag);
                for (int i = 0; i < before.Length; i++) AssertClose(before[i], after[i]);
            }
            var payload = new
            {
                options = family.Head.Labels,
                tag = new { profile = tag.Profile, revision = tag.Revision, representation = tag.Representation, dimensions = tag.Dimensions, fields = tag.Fields },
                objective = "awr",
                goal = "maximize",
                memory_question = new { k = 3, exact_match = false, unsupported_value = -0.5 },
                total = training.Report.TotalRecords,
                cases = states.Select(state => new { state, scores = family.Scores(state, tag), answer = family.Decide(state, tag) })
            };
            string casesPath = Path.Combine(directory, "cases.json");
            File.WriteAllText(casesPath, JsonSerializer.Serialize(payload));
            var start = new ProcessStartInfo(python!) { RedirectStandardOutput = true, RedirectStandardError = true };
            foreach (string argument in new[] { Fixture("gen_outcome_family_oracle.py"), "verify", checkout!, familyPath, casesPath })
                start.ArgumentList.Add(argument);
            using Process process = Process.Start(start)!;
            string output = process.StandardOutput.ReadToEnd();
            string error = process.StandardError.ReadToEnd();
            process.WaitForExit();
            Assert.True(process.ExitCode == 0, output + Environment.NewLine + error);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private static void MakeBigEndian(string path)
    {
        using var archive = ZipFile.Open(path, ZipArchiveMode.Update);
        ZipArchiveEntry[] entries = archive.Entries.Where(entry => entry.FullName.Contains("/data/", StringComparison.Ordinal)).ToArray();
        foreach (ZipArchiveEntry entry in entries)
        {
            string name = entry.FullName;
            using var buffer = new MemoryStream();
            using (Stream source = entry.Open()) source.CopyTo(buffer);
            byte[] data = buffer.ToArray();
            for (int i = 0; i < data.Length; i += sizeof(float)) Array.Reverse(data, i, sizeof(float));
            entry.Delete();
            using Stream destination = archive.CreateEntry(name).Open();
            destination.Write(data);
        }
        ZipArchiveEntry byteOrder = archive.Entries.Single(entry => entry.FullName.EndsWith("/byteorder", StringComparison.Ordinal));
        string orderName = byteOrder.FullName;
        byteOrder.Delete();
        using Stream order = archive.CreateEntry(orderName).Open();
        order.Write("big"u8);
    }

    private static float[] Floats(JsonElement element) => element.EnumerateArray().Select(value => value.GetSingle()).ToArray();
    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(expected - actual) < 2e-5, $"Expected {expected}, got {actual}");
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, name);
    private static string TemporaryDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "venn-outcome-family-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
