using System.Net;
using VennNet;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class VennModelDownloadTests
{
    [Fact]
    public async Task DownloadsAndValidatesPinnedModelAndReusesValidDirectory()
    {
        string root = Path.Combine(Path.GetTempPath(), "venn-download-" + Guid.NewGuid().ToString("N"));
        string destination = Path.Combine(root, "model");
        var handler = new ModelHandler(corruptWeights: false);
        using var httpClient = new HttpClient(handler);
        using var output = new StringWriter();
        try
        {
            await VennCliCommands.DownloadModelAsync(["--output", destination], httpClient, output);

            Assert.Equal(Path.GetFullPath(destination), output.ToString().Trim());
            _ = VennModel.Load(destination);
            Assert.Equal(3, handler.Requests.Count);

            await VennCliCommands.DownloadModelAsync(["--output", destination], httpClient, output);
            Assert.Equal(3, handler.Requests.Count);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task RejectsAlteredPinnedWeightsWithoutLeavingPartialOutput()
    {
        string root = Path.Combine(Path.GetTempPath(), "venn-download-" + Guid.NewGuid().ToString("N"));
        string destination = Path.Combine(root, "model");
        using var httpClient = new HttpClient(new ModelHandler(corruptWeights: true));
        try
        {
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                VennCliCommands.DownloadModelAsync(["--output", destination], httpClient, TextWriter.Null));
            Assert.False(Directory.Exists(destination));
            Assert.Empty(Directory.GetFileSystemEntries(root));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    private sealed class ModelHandler(bool corruptWeights) : HttpMessageHandler
    {
        private readonly string _source = Path.Combine(AppContext.BaseDirectory, "models", "venn-1");
        public List<string> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Uri uri = request.RequestUri!;
            Requests.Add(uri.AbsolutePath);
            string name = Path.GetFileName(uri.AbsolutePath);
            byte[] content = File.ReadAllBytes(Path.Combine(_source, name));
            if (corruptWeights && name == "universal.safetensors") content[0] ^= 0xff;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(content) });
        }
    }
}
