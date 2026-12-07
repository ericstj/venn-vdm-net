using System.Text.Json.Nodes;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennCliCommandsTests
{
    [Fact]
    public void QuickstartRunsWithoutModelsOrNetwork()
    {
        using var output = new StringWriter();
        VennCliCommands.Quickstart(output);

        JsonObject result = JsonNode.Parse(output.ToString())!.AsObject();
        Assert.Equal("account", result["answer"]!.GetValue<string>());
        Assert.Equal(3, result["options"]!["account"]!["count"]!.GetValue<int>());
        Assert.Equal(3, result["options"]!["billing"]!["count"]!.GetValue<int>());
        Assert.Contains("nothing was downloaded", result["note"]!.GetValue<string>(), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void SweepReportsAllRowsAndValidatesLimits()
    {
        using var output = new StringWriter();
        VennCliCommands.Sweep(["--rows", "17", "--batch-size", "5"], output);

        JsonObject report = JsonNode.Parse(output.ToString())!.AsObject();
        Assert.Equal(17, report["rows"]!.GetValue<int>());
        Assert.Equal(5, report["batch_size"]!.GetValue<int>());
        Assert.Equal(17, report["counts"]!.AsObject().Sum(pair => pair.Value!.GetValue<int>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => VennCliCommands.Sweep(["--rows", "0"], TextWriter.Null));
        Assert.Throws<ArgumentException>(() => VennCliCommands.Sweep(["--unknown"], TextWriter.Null));
    }
}
