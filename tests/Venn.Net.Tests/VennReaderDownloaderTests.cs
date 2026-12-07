using System.Net;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennReaderDownloaderTests
{
    [Fact]
    public async Task HelpDoesNotAccessTheNetwork()
    {
        var handler = new StubHandler();
        using var httpClient = new HttpClient(handler);
        using var output = new StringWriter();

        await VennReaderDownloader.DownloadAsync(["--help"], httpClient, output);

        Assert.Contains("download-embedder", output.ToString());
        Assert.Empty(handler.Requests);
    }

    [Fact]
    public async Task RejectsIncompleteArtifactAndRemovesPartialDirectory()
    {
        string root = Path.Combine(Path.GetTempPath(), "venn-reader-download-" + Guid.NewGuid().ToString("N"));
        string destination = Path.Combine(root, "reader");
        var handler = new StubHandler();
        using var httpClient = new HttpClient(handler);
        try
        {
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                VennReaderDownloader.DownloadAsync(["--output", destination], httpClient, TextWriter.Null));
            Assert.False(Directory.Exists(destination));
            Assert.Single(handler.Requests);
            Assert.Empty(Directory.GetFileSystemEntries(root));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    private sealed class StubHandler : HttpMessageHandler
    {
        public List<Uri> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request.RequestUri!);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent([1, 2]) });
        }
    }
}
