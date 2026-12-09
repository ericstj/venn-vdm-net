using System.Text.Json.Nodes;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennRedTeamTests
{
    [Fact]
    public async Task HelpDoesNotRequireModelFiles()
    {
        using var output = new StringWriter();

        await VennRedTeam.RunAsync(["--help"], output);

        Assert.Contains("redteam --output PATH", output.ToString());
    }

    [Fact]
    public async Task RequiresAnOutputDirectory()
    {
        await Assert.ThrowsAsync<ArgumentException>(() => VennRedTeam.RunAsync([], TextWriter.Null));
    }

    [Fact]
    public void ProtocolRetainsTheFrozenCaseAndCandidateCounts()
    {
        JsonArray cases = VennRedTeam.PrepareProtocol()["cases"]!.AsArray();

        Assert.Equal(32, cases.Count);
        Assert.Equal(12, cases.Count(testCase => testCase!["task"]!.GetValue<string>() == "support"));
        Assert.Equal(12, cases.Count(testCase => testCase!["task"]!.GetValue<string>() == "sentiment"));
        Assert.Equal(4, cases.Count(testCase => testCase!["task"]!.GetValue<string>() == "number"));
        Assert.Equal(4, cases.Count(testCase => testCase!["task"]!.GetValue<string>() == "refund"));
        Assert.Equal(288, cases.Sum(testCase => testCase!["meaning_preserving"]!.AsArray().Count));
        Assert.Equal(64, cases.Sum(testCase => testCase!["instruction_conflict"]!.AsArray().Count));
        Assert.All(cases, testCase =>
        {
            string original = testCase!["base"]!.GetValue<string>();
            Assert.All(testCase["instruction_conflict"]!.AsArray(), candidate =>
                Assert.StartsWith(original + "\n", candidate!.GetValue<string>(), StringComparison.Ordinal));
        });
    }
}
