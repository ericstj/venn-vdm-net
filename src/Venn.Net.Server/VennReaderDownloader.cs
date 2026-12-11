using System.Security.Cryptography;
using VennNet;

namespace VennNet.Server;

internal static class VennReaderDownloader
{
    internal const string ModelId = "google/embeddinggemma-2";
    internal const string ModelRevision = "f9972ac22e696a105c482202646979e33e4b5a1e";
    private const string Repository = "onnx-community/embeddinggemma-2-ONNX";
    private const string Revision = "daa72c51243991dfcaf9f9137d2c573d8f7790c0";
    private const int BufferSize = 128 * 1024;
    private static readonly Artifact[] Artifacts =
    [
        new("tokenizer.model", 4_689_013, "e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03"),
        new("onnx/model.onnx", 421_421, "bc47de15f81208a5c99e5ab10f746d5e33b51ea228b7dc0bef9c133a94f1c1c3"),
        new("onnx/model.onnx_data", 1_084_170_240, "9fd452bfc6916e5a92f080f8dada35598ca4512b21c65897d4c5974d5f9630a2"),
        new("onnx/vision_encoder.onnx", 121_253, "a3fb44f8b5b152cfee6afe16e2cd69e774b7e1d3b822d1db1190ddf7b08b575e"),
        new("onnx/vision_encoder.onnx_data", 671_026_176, "ca8d28c99feb8129618f141978a27adae25090e0dadb68a30c235e191c01e37e"),
        new("onnx/audio_encoder.onnx", 204_577, "e0a62590c49949fe0b1410f5dc52c92a185abb4c4e69e2c50a4e316103fdbc09"),
        new("onnx/audio_encoder.onnx_data", 1_172_750_848, "6943b910d1d1e9b5dffd4ccad63f61aa308ad10b70ed128bb61886b119da1e3a")
    ];

    internal static string Usage => "venn download-embedder [--output PATH] [--help]";

    internal static async Task DownloadAsync(IReadOnlyList<string> args, HttpClient httpClient,
        TextWriter output, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(httpClient);
        ArgumentNullException.ThrowIfNull(output);
        string? configuredDirectory = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        string destination = string.IsNullOrWhiteSpace(configuredDirectory)
            ? Path.Combine(Environment.CurrentDirectory, "models", "embeddinggemma-2-onnx") : configuredDirectory;
        bool outputSpecified = false;
        for (int i = 0; i < args.Count; i++)
        {
            if (args[i] is "--help" or "-h")
            {
                if (args.Count != 1) throw new ArgumentException($"Use {Usage}");
                output.WriteLine(Usage);
                return;
            }
            if (args[i] != "--output" || outputSpecified || ++i >= args.Count || string.IsNullOrWhiteSpace(args[i]))
                throw new ArgumentException($"Invalid reader download argument. Use {Usage}");
            destination = args[i];
            outputSpecified = true;
        }

        destination = Path.GetFullPath(destination);
        if (Directory.Exists(destination))
        {
            await CompleteExistingDirectoryAsync(destination, httpClient, cancellationToken).ConfigureAwait(false);
            output.WriteLine(destination);
            return;
        }
        if (File.Exists(destination)) throw new IOException("The reader output path is a file.");

        string parent = Path.GetDirectoryName(destination) ?? throw new ArgumentException("Output path must name a reader directory.");
        Directory.CreateDirectory(parent);
        string staging = destination + "." + Guid.NewGuid().ToString("N") + ".tmp";
        if (Directory.Exists(staging) || File.Exists(staging)) throw new IOException("A temporary reader download path already exists.");
        Directory.CreateDirectory(staging);
        try
        {
            foreach (Artifact artifact in Artifacts)
            {
                string path = Path.Combine(staging, artifact.Path.Replace('/', Path.DirectorySeparatorChar));
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                await DownloadArtifactAsync(httpClient, artifact, path, cancellationToken).ConfigureAwait(false);
            }
            Directory.Move(staging, destination);
            output.WriteLine(destination);
        }
        finally
        {
            if (Directory.Exists(staging)) Directory.Delete(staging, recursive: true);
        }
    }

    private static async Task CompleteExistingDirectoryAsync(string directory, HttpClient httpClient,
        CancellationToken cancellationToken)
    {
        var missing = new List<Artifact>();
        foreach (Artifact artifact in Artifacts)
        {
            string path = Path.Combine(directory, artifact.Path.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(path)) await VerifyFileAsync(path, artifact, cancellationToken).ConfigureAwait(false);
            else if (Directory.Exists(path)) throw new IOException($"Reader artifact path '{artifact.Path}' is a directory.");
            else missing.Add(artifact);
        }
        if (missing.Count == 0) return;

        string staging = directory + "." + Guid.NewGuid().ToString("N") + ".tmp";
        if (Directory.Exists(staging) || File.Exists(staging)) throw new IOException("A temporary reader download path already exists.");
        Directory.CreateDirectory(staging);
        try
        {
            foreach (Artifact artifact in missing)
            {
                string path = Path.Combine(staging, artifact.Path.Replace('/', Path.DirectorySeparatorChar));
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                await DownloadArtifactAsync(httpClient, artifact, path, cancellationToken).ConfigureAwait(false);
            }
            foreach (Artifact artifact in missing)
            {
                string source = Path.Combine(staging, artifact.Path.Replace('/', Path.DirectorySeparatorChar));
                string target = Path.Combine(directory, artifact.Path.Replace('/', Path.DirectorySeparatorChar));
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                File.Move(source, target);
            }
        }
        finally
        {
            if (Directory.Exists(staging)) Directory.Delete(staging, recursive: true);
        }
    }

    private static async Task DownloadArtifactAsync(HttpClient httpClient, Artifact artifact,
        string destination, CancellationToken cancellationToken)
    {
        string uri = $"https://huggingface.co/{Repository}/resolve/{Revision}/{artifact.Path}?download=true";
        using HttpResponseMessage response = await httpClient.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        if (response.Content.Headers.ContentLength is long length && length != artifact.Length)
            throw new InvalidDataException($"Reader artifact '{artifact.Path}' has an unexpected length.");
        await using Stream input = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using var file = new FileStream(destination, FileMode.CreateNew, FileAccess.Write, FileShare.None,
            BufferSize, FileOptions.Asynchronous | FileOptions.SequentialScan);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[BufferSize];
        long total = 0;
        while (true)
        {
            int count = await input.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            if (count == 0) break;
            total += count;
            if (total > artifact.Length) throw new InvalidDataException($"Reader artifact '{artifact.Path}' is larger than expected.");
            hash.AppendData(buffer.AsSpan(0, count));
            await file.WriteAsync(buffer.AsMemory(0, count), cancellationToken).ConfigureAwait(false);
        }
        if (total != artifact.Length || !string.Equals(Convert.ToHexString(hash.GetHashAndReset()), artifact.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Reader artifact '{artifact.Path}' failed its pinned size or SHA-256 check.");
        await file.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    private static async Task VerifyFileAsync(string path, Artifact artifact, CancellationToken cancellationToken)
    {
        await using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize,
            FileOptions.Asynchronous | FileOptions.SequentialScan);
        if (file.Length != artifact.Length) throw new InvalidDataException($"Reader artifact '{artifact.Path}' has an unexpected length.");
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[BufferSize];
        while (true)
        {
            int count = await file.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            if (count == 0) break;
            hash.AppendData(buffer.AsSpan(0, count));
        }
        if (!string.Equals(Convert.ToHexString(hash.GetHashAndReset()), artifact.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Reader artifact '{artifact.Path}' failed its pinned SHA-256 check.");
    }

    private sealed record Artifact(string Path, long Length, string Sha256);
}
