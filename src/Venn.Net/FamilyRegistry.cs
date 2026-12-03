using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VennNet;

/// <summary>Upstream's family registry layout: <c>sha256(name).json</c> naming its current weights generation.</summary>
internal static class FamilyRegistry
{
    private static readonly string[] WeightExtensions = [".npz", ".pt", ".universal.pt"];

    /// <summary>
    /// Write a new weights generation, then atomically switch the metadata to it and remove the previous generation.
    /// <paramref name="writeWeights"/> receives the generation's base path and must create files only through the
    /// supplied callback, so they are removed if the commit fails.
    /// </summary>
    public static string Commit(string directory, string name, JsonObject metadata, Action<string, Func<string, FileStream>> writeWeights)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        Directory.CreateDirectory(directory);
        string key = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(name))).ToLowerInvariant();
        string generation = key + "-" + Guid.NewGuid().ToString("N");
        string metadataPath = Path.Combine(directory, key + ".json");
        string pendingPath = Path.Combine(directory, generation + ".pending");
        string? previous = null;
        try
        {
            if (File.Exists(metadataPath) && JsonNode.Parse(File.ReadAllBytes(metadataPath))?["weights"]?.GetValue<string>() is { } old &&
                old.StartsWith(key + "-", StringComparison.Ordinal) && !old.Contains('/') && !old.Contains('\\') && !old.Contains('.'))
                previous = old;
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException)
        {
        }
        metadata = (JsonObject)metadata.DeepClone();
        metadata["weights"] = generation;
        var created = new List<string>();
        FileStream Create(string path)
        {
            var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
            created.Add(path);
            return stream;
        }
        try
        {
            writeWeights(Path.Combine(directory, generation), Create);
            using (FileStream stream = Create(pendingPath)) PythonFormat.Write(stream, metadata);
            File.Move(pendingPath, metadataPath, overwrite: true);
        }
        catch
        {
            foreach (string path in created) File.Delete(path);
            throw;
        }
        if (previous is not null && previous != generation)
            foreach (string extension in WeightExtensions)
            {
                try { File.Delete(Path.Combine(directory, previous + extension)); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        return metadataPath;
    }

    /// <summary>The weights base path a family's metadata names, rejecting names that leave the registry directory.</summary>
    public static string WeightsBase(string metadataPath, JsonObject metadata)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(metadataPath))!;
        string weights = metadata["weights"]?.GetValue<string>() ?? Path.GetFileNameWithoutExtension(metadataPath);
        if (string.IsNullOrEmpty(weights) || weights is "." or ".." ||
            weights.Contains('/') || weights.Contains('\\') || weights.Contains(':') || Path.IsPathRooted(weights))
            throw new InvalidDataException("Invalid family weights name.");
        int suffix = weights.LastIndexOf('.');
        return Path.Combine(directory, suffix > 0 ? weights[..suffix] : weights);
    }
}
