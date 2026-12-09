using System.Text.Json.Nodes;
using VennNet;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennDemosTests
{
    [Fact]
    public async Task HelpDoesNotRequireModelFiles()
    {
        using var output = new StringWriter();

        await VennDemos.RunAsync(["--help"], output);

        Assert.Contains("demos --output PATH", output.ToString());
    }

    [Fact]
    public async Task RejectsRowsOutsideTheSupportedRange()
    {
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            VennDemos.RunAsync(["--output", "demo-output", "--rows", "0"], TextWriter.Null));
    }

    [Fact]
    public async Task TrainedSweepConsumesTheFinalPartialIndexApplyBatch()
    {
        VennModel model = VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1"));

        JsonObject report = await VennDemos.MillionSweepAsync(5, 2, model, CancellationToken.None);

        Assert.Equal(5, report["counts"]!.AsObject().Sum(pair => pair.Value!.GetValue<int>()));
        Assert.True(report["index_registration_seconds"]!.GetValue<double>() > 0);
        Assert.True(report["serialized_bytes"]!.GetValue<long>() > 5 * 100);
        Assert.Contains("IndexApply NDJSON", report["scope"]!.GetValue<string>());
    }
}
