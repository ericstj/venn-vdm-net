using System.Text.Json;

namespace VennNet;

/// <summary>Fits and persists task-specific softmax temperatures, as upstream's calibration registry does.</summary>
/// <remarks>
/// Use <see cref="GetTemperature"/> to supply the value to <see cref="PreparedQuestion.Choice(ReadOnlySpan{float}, double?, double?)"/>
/// or its matching Score/Noul methods. Calibration does not change the generic model or its calibrated-status flag.
/// </remarks>
public sealed class CalibrationRegistry
{
    private const int MinimumRows = 200;
    private const int MaximumRows = 10_000;
    private readonly object _gate = new();
    private readonly string _path;
    private readonly Dictionary<string, double> _temperatures;

    /// <summary>Load calibrations from a registry JSON file; a missing file starts an empty registry.</summary>
    public CalibrationRegistry(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        _path = Path.GetFullPath(path);
        _temperatures = Read(_path);
    }

    /// <summary>Fit and persist a softmax temperature for a family and question kind.</summary>
    /// <param name="family">The family key.</param>
    /// <param name="logits">200..10,000 rows of equal-width class logits.</param>
    /// <param name="targets">The zero-based target class for each row.</param>
    /// <param name="kind">Question kind; defaults to <c>Choice</c>.</param>
    /// <returns>The fitted temperature, constrained to [e^-5, e^5].</returns>
    public double Fit(string family, IReadOnlyList<float[]> logits, IReadOnlyList<int> targets, string kind = "Choice")
    {
        ValidateKey(family, kind);
        ArgumentNullException.ThrowIfNull(logits);
        ArgumentNullException.ThrowIfNull(targets);
        if (logits.Count is < MinimumRows or > MaximumRows || targets.Count != logits.Count)
            throw new ArgumentException($"Register {MinimumRows}..{MaximumRows} labeled logits.", nameof(logits));
        int width = logits[0]?.Length ?? 0;
        if (width < 1) throw new ArgumentException("Logit rows need at least one class.", nameof(logits));
        var values = new double[logits.Count][];
        for (int row = 0; row < logits.Count; row++)
        {
            float[] current = logits[row] ?? throw new ArgumentException("Logit rows cannot be null.", nameof(logits));
            if (current.Length != width || current.Any(value => !float.IsFinite(value)))
                throw new ArgumentException("Logit rows must have equal width and finite values.", nameof(logits));
            if ((uint)targets[row] >= (uint)width)
                throw new ArgumentException("Targets must identify a class in each logit row.", nameof(targets));
            values[row] = current.Select(value => (double)value).ToArray();
        }

        double temperature = Calibration.FitTemperature(values, targets);
        lock (_gate)
        {
            string key = Key(family, kind);
            bool existed = _temperatures.TryGetValue(key, out double previous);
            _temperatures[key] = temperature;
            try { Write(); }
            catch
            {
                if (existed) _temperatures[key] = previous;
                else _temperatures.Remove(key);
                throw;
            }
        }
        return temperature;
    }

    /// <summary>Return the fitted temperature or <paramref name="fallback"/> when the key is not registered.</summary>
    public double GetTemperature(string family, string kind = "Choice", double fallback = 1)
    {
        ValidateKey(family, kind);
        if (!double.IsFinite(fallback) || fallback <= 0) throw new ArgumentOutOfRangeException(nameof(fallback));
        lock (_gate) return _temperatures.TryGetValue(Key(family, kind), out double temperature) ? temperature : fallback;
    }

    /// <summary>Remove and persist a calibration; returns whether the key existed.</summary>
    public bool Delete(string family, string kind = "Choice")
    {
        ValidateKey(family, kind);
        lock (_gate)
        {
            string key = Key(family, kind);
            bool removed = _temperatures.Remove(key, out double previous);
            try { Write(); }
            catch
            {
                if (removed) _temperatures.Add(key, previous);
                throw;
            }
            return removed;
        }
    }

    /// <summary>A snapshot of registered temperatures, keyed as <c>family/kind</c>.</summary>
    public IReadOnlyDictionary<string, double> Temperatures
    {
        get { lock (_gate) return new Dictionary<string, double>(_temperatures, StringComparer.Ordinal); }
    }

    private void Write()
    {
        string directory = Path.GetDirectoryName(_path)!;
        Directory.CreateDirectory(directory);
        string pending = _path + "." + Guid.NewGuid().ToString("N") + ".pending";
        try
        {
            using (var stream = new FileStream(pending, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                JsonSerializer.Serialize(stream, _temperatures, new JsonSerializerOptions { WriteIndented = true });
                stream.WriteByte((byte)'\n');
                stream.Flush(flushToDisk: true);
            }
            File.Move(pending, _path, overwrite: true);
        }
        finally
        {
            if (File.Exists(pending)) File.Delete(pending);
        }
    }

    private static Dictionary<string, double> Read(string path)
    {
        if (!File.Exists(path)) return new Dictionary<string, double>(StringComparer.Ordinal);
        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(path));
            if (document.RootElement.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException("Calibration registry must be a JSON object.");
            var result = new Dictionary<string, double>(StringComparer.Ordinal);
            foreach (JsonProperty property in document.RootElement.EnumerateObject())
            {
                double temperature = property.Value.GetDouble();
                if (string.IsNullOrEmpty(property.Name) || !double.IsFinite(temperature) || temperature <= 0)
                    throw new InvalidDataException("Calibration keys and temperatures must be valid.");
                if (!result.TryAdd(property.Name, temperature))
                    throw new InvalidDataException("Calibration registry keys must be unique.");
            }
            return result;
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException or OverflowException)
        {
            throw new InvalidDataException("Invalid calibration registry JSON.", error);
        }
    }

    private static void ValidateKey(string family, string kind)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(family);
        ArgumentException.ThrowIfNullOrWhiteSpace(kind);
    }

    private static string Key(string family, string kind) => family + "/" + kind;
}
