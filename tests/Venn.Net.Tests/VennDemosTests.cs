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
}
