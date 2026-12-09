using BenchmarkDotNet.Running;
using VennNet.Benchmarks;

var types = new List<Type> { typeof(TrainingBenchmarks), typeof(OutcomeBenchmarks), typeof(GeometricBenchmarks) };
if (Paths.Model is not null) types.AddRange([typeof(HeadBenchmarks), typeof(ResidualBenchmarks)]);
else Console.WriteLine("VENN_MODEL_DIR is not set; skipping universal-head and residual benchmarks.");
if (Paths.Reader is not null) types.Add(typeof(ReaderBenchmarks));
else Console.WriteLine("VENN_READER_MODEL_DIR is not set; skipping reader benchmarks.");
BenchmarkSwitcher.FromTypes([.. types]).Run(args);

internal static class Paths
{
    public static string? Model => Existing("VENN_MODEL_DIR", "config.json");
    public static string? Reader => Existing("VENN_READER_MODEL_DIR", "tokenizer.model");

    private static string? Existing(string variable, string file)
    {
        string? path = Environment.GetEnvironmentVariable(variable);
        return !string.IsNullOrEmpty(path) && File.Exists(Path.Combine(path, file)) ? path : null;
    }
}
