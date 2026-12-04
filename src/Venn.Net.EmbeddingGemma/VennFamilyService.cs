using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace VennNet;

internal sealed class VennFamilyService(string directory)
{
    private readonly ConcurrentDictionary<string, RegressionFamily> _regression = new(StringComparer.Ordinal);
    private readonly object _gate = new();

    internal RegressionFamily? GetRegression(string? name)
    {
        if (string.IsNullOrEmpty(name)) return null;
        lock (_gate)
        {
            if (_regression.TryGetValue(name, out RegressionFamily? found)) return found;
            string path = Path.Combine(directory, Key(name) + ".json");
            if (!File.Exists(path)) return null;
            JsonObject metadata = JsonNode.Parse(File.ReadAllBytes(path))?.AsObject()
                ?? throw new InvalidDataException("Invalid family metadata.");
            if (metadata["objective"]?.GetValue<string>() != "regress")
                throw new VennDecisionApiException("family_unsupported", "Choice family inference is not yet available", 422);
            RegressionFamily family = RegressionFamily.Load(path);
            if (family.Name != name) throw new InvalidDataException("Family name does not match its registry key.");
            _regression[name] = family;
            return family;
        }
    }

    internal void Save(RegressionFamily family)
    {
        lock (_gate)
        {
            family.Save(directory);
            _regression[family.Name] = family;
        }
    }

    internal void Delete(string name)
    {
        lock (_gate)
        {
            string key = Key(name);
            string path = Path.Combine(directory, key + ".json");
            if (!File.Exists(path)) throw new VennDecisionApiException("family_name", "Family is not registered", 404);
            File.Delete(path);
            _regression.TryRemove(name, out _);
            foreach (string file in Directory.EnumerateFiles(directory))
            {
                string filename = Path.GetFileName(file);
                if ((filename.StartsWith(key + "-", StringComparison.Ordinal) || filename.StartsWith(key + ".", StringComparison.Ordinal)) &&
                    (filename.EndsWith(".npz", StringComparison.Ordinal) || filename.EndsWith(".pt", StringComparison.Ordinal) || filename.EndsWith(".pending", StringComparison.Ordinal)))
                    File.Delete(file);
            }
        }
    }

    private static string Key(string name) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(name)));
}
