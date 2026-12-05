using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace VennNet;

internal sealed class VennFamilyService(string directory)
{
    private readonly ConcurrentDictionary<string, RegressionFamily> _regression = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ChoiceFamily> _choice = new(StringComparer.Ordinal);
    private readonly object _gate = new();

    internal RegressionFamily? GetRegression(string? name)
    {
        if (string.IsNullOrEmpty(name)) return null;
        lock (_gate)
        {
            if (_regression.TryGetValue(name, out RegressionFamily? found)) return found;
            if (_choice.ContainsKey(name)) return null;
            string path = Path.Combine(directory, Key(name) + ".json");
            if (!File.Exists(path)) return null;
            JsonObject metadata = JsonNode.Parse(File.ReadAllBytes(path))?.AsObject()
                ?? throw new InvalidDataException("Invalid family metadata.");
            if (metadata["objective"]?.GetValue<string>() != "regress") return null;
            RegressionFamily family = RegressionFamily.Load(path);
            if (family.Name != name) throw new InvalidDataException("Family name does not match its registry key.");
            _regression[name] = family;
            return family;
        }
    }

    internal ChoiceFamily? GetChoice(string? name, VennModel model)
    {
        if (string.IsNullOrEmpty(name)) return null;
        lock (_gate)
        {
            if (_choice.TryGetValue(name, out ChoiceFamily? family)) return family;
            if (_regression.ContainsKey(name)) return null;
            string path = Path.Combine(directory, Key(name) + ".json");
            if (!File.Exists(path)) return null;
            JsonObject metadata = JsonNode.Parse(File.ReadAllBytes(path))?.AsObject()
                ?? throw new InvalidDataException("Invalid family metadata.");
            if (metadata["objective"]?.GetValue<string>() == "regress") return null;
            family = metadata["form"]?.GetValue<string>() switch
            {
                "linear" => new ChoiceFamily(LinearChoiceFamily.Load(path)),
                null or "residual" => new ChoiceFamily(ResidualChoiceFamily.Load(path, model)),
                _ => throw new VennDecisionApiException("family_unsupported", "Unsupported Choice family form", 422),
            };
            if (family.Name != name) throw new InvalidDataException("Family name does not match its registry key.");
            _choice[name] = family;
            return family;
        }
    }

    internal void Save(RegressionFamily family)
    {
        lock (_gate)
        {
            family.Save(directory);
            _choice.Remove(family.Name);
            _regression[family.Name] = family;
        }
    }

    internal void Save(ResidualChoiceFamily family)
    {
        lock (_gate)
        {
            family.Save(directory);
            _regression.TryRemove(family.Name, out _);
            _choice[family.Name] = new ChoiceFamily(family);
        }
    }

    internal void Save(LinearChoiceFamily family)
    {
        lock (_gate)
        {
            family.Save(directory);
            _regression.TryRemove(family.Name, out _);
            _choice[family.Name] = new ChoiceFamily(family);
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
            _choice.Remove(name);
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

    internal sealed class ChoiceFamily
    {
        private readonly LinearChoiceFamily? _linear;
        private readonly ResidualChoiceFamily? _residual;
        private readonly IReadOnlyDictionary<string, float[]> _options;

        internal ChoiceFamily(LinearChoiceFamily linear)
        {
            _linear = linear;
            Name = linear.Name;
            _options = linear.Head.Options.ToDictionary(option => option.Label, option => option.Vector, StringComparer.Ordinal);
        }

        internal ChoiceFamily(ResidualChoiceFamily residual)
        {
            _residual = residual;
            Name = residual.Name;
            _options = residual.Options.ToDictionary(option => option.Label, option => option.Vector, StringComparer.Ordinal);
        }

        internal string Name { get; }
        internal bool Fields => _residual?.Fields == true;
        internal bool UsesFallback(int count) => count == 2 && _residual?.K2Fallback == true;

        internal Func<float[][], double?, DecisionResult[]> Bind(float[] instructions, IReadOnlyList<VennOption> options)
        {
            foreach (VennOption option in options)
            {
                if (!_options.TryGetValue(option.Label, out float[]? registered) ||
                    option.Vector.Where((value, i) => Math.Abs(value - registered[i]) > 1e-6 + 1e-5 * Math.Abs(registered[i])).Any())
                    throw new VennDecisionApiException("family_options", "Options must match the named family", 422);
            }
            string[] labels = options.Select(option => option.Label).ToArray();
            if (_linear is { } linear) return (states, threshold) => states.Select(state => linear.Decide(state, labels, threshold)).ToArray();
            ResidualChoiceFamily residual = _residual!.WithInstructions(instructions);
            return (states, threshold) => residual.Decide(states, labels, threshold);
        }

        internal DecisionResult DecideFields(float[] instructions, IReadOnlyList<VennOption> options, float[][] fields)
            => _residual!.WithInstructions(instructions).DecideFields(fields, options.Select(option => option.Label).ToArray());
    }
}
