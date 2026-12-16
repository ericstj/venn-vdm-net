using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennServerOptionsTests
{
    [Fact]
    public void ParsesServeDirectoriesAndLoopbackBind()
    {
        VennServerOptions options = VennServerOptions.Parse([
            "serve", "--model-dir", "C:\\models\\head", "--reader-dir", "C:\\models\\reader",
            "--host", "localhost", "--port", "8080", "--site-dir", "site", "--no-preload",
            "--allowed-host", "venn.local", "--allowed-host", "example.test"]);

        Assert.Equal("C:\\models\\head", options.ModelDirectory);
        Assert.Equal("C:\\models\\reader", options.ReaderDirectory);
        Assert.Equal("http://localhost:8080", options.BindUrl);
        Assert.Equal("site", options.SiteDirectory);
        Assert.True(options.NoPreload);
        Assert.Equal(["venn.local", "example.test"], options.AllowedHosts);
    }

    [Fact]
    public void SupportsHelpAndVersionAndRejectsInvalidArguments()
    {
        Assert.True(VennServerOptions.Parse(["--help"]).Help);
        Assert.True(VennServerOptions.Parse(["--version"]).Version);
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["--host", "0.0.0.0"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["--allowed-host", "*.example.test"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["mcp", "--allowed-host", "example.test"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["--port", "65536"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["--unknown"]));
    }

    [Fact]
    public void ParsesMcpEndpointAndRejectsUnsafeUrls()
    {
        VennServerOptions options = VennServerOptions.Parse(["mcp", "--endpoint", "https://localhost:9000"]);
        Assert.Equal("mcp", options.Command);
        Assert.Equal("https://localhost:9000", options.Endpoint);
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["mcp", "--endpoint", "file:///tmp/venn"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["mcp", "--endpoint", "https://user@localhost"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["mcp", "--port", "8080"]));
        Assert.Throws<ArgumentException>(() => VennServerOptions.Parse(["mcp", "--no-preload"]));
    }
}
