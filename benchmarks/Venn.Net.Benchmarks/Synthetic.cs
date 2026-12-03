namespace VennNet.Benchmarks;

/// <summary>Deterministic data shared with benchmarks\python\bench.py.</summary>
internal static class Synthetic
{
    private const string Sentence = "the customer reported that the invoice total did not match the quoted price after the " +
        "upgrade and asked whether a refund or credit would apply to the next billing period";

    public static float Uniform(uint seed, uint index)
    {
        uint x = unchecked(seed * 0x9E3779B9u + index * 0x85EBCA6Bu);
        x ^= x >> 16;
        x = unchecked(x * 0x7FEB352Du);
        x ^= x >> 15;
        x = unchecked(x * 0x846CA68Bu);
        x ^= x >> 16;
        return (float)(x / 4294967296.0 * 2 - 1);
    }

    public static float[][] Matrix(uint seed, int rows, int columns)
    {
        var result = new float[rows][];
        for (int row = 0; row < rows; row++)
        {
            result[row] = new float[columns];
            for (int column = 0; column < columns; column++)
                result[row][column] = Uniform(seed, (uint)(row * columns + column));
        }
        return result;
    }

    /// <summary>Rows are <c>center[row % classes] + noise * uniform</c>; labels are <c>row % classes</c>.</summary>
    public static (float[][] States, int[] Labels) Clusters(uint seed, int rows, int classes, int dimensions, float noise = 0.8f)
    {
        float[][] centers = Matrix(seed, classes, dimensions);
        float[][] states = Matrix(seed + 1, rows, dimensions);
        var labels = new int[rows];
        for (int row = 0; row < rows; row++)
        {
            labels[row] = row % classes;
            for (int column = 0; column < dimensions; column++)
                states[row][column] = centers[labels[row]][column] + noise * states[row][column];
        }
        return (states, labels);
    }

    public static string[] Texts(int count)
    {
        string[] words = string.Join(' ', Enumerable.Repeat(Sentence, 20)).Split(' ');
        return Enumerable.Range(0, count).Select(i => string.Join(' ', words.Take(4 + i * i / 4))).ToArray();
    }
}
