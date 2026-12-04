using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace VennNet;

internal sealed class VennFamilyService(string directory)
{
    private readonly ConcurrentDictionary<string, RegressionFamily> _regression = new(StringComparer.Ordinal);

    internal RegressionFamily? GetRegression(string? name)
    {
        if (string.IsNullOrEmpty(name)) return null;
        if (_regression.TryGetValue(name, out RegressionFamily? found)) return found;
        string key = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(name)));
        string path = Path.Combine(directory, key + ".json");
        if (!File.Exists(path)) return null;
        JsonObject metadata = JsonNode.Parse(File.ReadAllBytes(path))?.AsObject()
            ?? throw new InvalidDataException("Invalid family metadata.");
        if (metadata["objective"]?.GetValue<string>() != "regress")
            throw new VennDecisionApiException("family_unsupported", "Choice family inference is not yet available", 422);
        RegressionFamily family = RegressionFamily.Load(path);
        if (family.Name != name) throw new InvalidDataException("Family name does not match its registry key.");
        return _regression.GetOrAdd(name, family);
    }
}
