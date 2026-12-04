namespace VennNet;

internal sealed record ImagePatches(float[] Pixels, long[] Positions, int MaxPatches, int SoftTokens);

internal static class ImagePreprocessor
{
    private const int PatchSize = 16;
    private const int PoolSize = 3;

    internal static ImagePatches Prepare(ReadOnlySpan<byte> rgb, int height, int width, int left, int right, int budget)
    {
        int sourceWidth = right - left;
        int maximum = budget * PoolSize * PoolSize;
        double factor = Math.Sqrt((double)maximum * PatchSize * PatchSize / (height * (double)sourceWidth));
        const int multiple = PatchSize * PoolSize;
        int targetHeight = (int)Math.Floor(factor * height / multiple) * multiple;
        int targetWidth = (int)Math.Floor(factor * sourceWidth / multiple) * multiple;
        if (targetHeight == 0)
        {
            targetHeight = multiple;
            targetWidth = Math.Min(sourceWidth / height * multiple, budget * multiple);
        }
        else if (targetWidth == 0)
        {
            targetWidth = multiple;
            targetHeight = Math.Min(height / sourceWidth * multiple, budget * multiple);
        }
        float[] resized = Resize(rgb, height, width, left, sourceWidth, targetHeight, targetWidth);
        int gridHeight = targetHeight / PatchSize, gridWidth = targetWidth / PatchSize;
        int realPatches = gridHeight * gridWidth;
        var pixels = new float[maximum * PatchSize * PatchSize * 3];
        var positions = new long[maximum * 2];
        Array.Fill(positions, -1);
        for (int py = 0; py < gridHeight; py++)
            for (int px = 0; px < gridWidth; px++)
            {
                int patch = py * gridWidth + px;
                positions[2 * patch] = px;
                positions[2 * patch + 1] = py;
                int destination = patch * 768;
                for (int y = 0; y < PatchSize; y++)
                    for (int x = 0; x < PatchSize; x++)
                        for (int c = 0; c < 3; c++)
                            pixels[destination++] = resized[((py * PatchSize + y) * targetWidth + px * PatchSize + x) * 3 + c] * (1f / 255f);
            }
        return new ImagePatches(pixels, positions, maximum, realPatches / (PoolSize * PoolSize));
    }

    private static float[] Resize(ReadOnlySpan<byte> rgb, int height, int width, int left, int sourceWidth, int targetHeight, int targetWidth)
    {
        Weights[] horizontal = CreateWeights(sourceWidth, targetWidth);
        Weights[] vertical = CreateWeights(height, targetHeight);
        bool horizontalFirst = (long)height * targetWidth <= (long)targetHeight * sourceWidth;
        var output = new float[targetHeight * targetWidth * 3];
        if (horizontalFirst)
        {
            var intermediate = new float[height * targetWidth * 3];
            for (int y = 0; y < height; y++)
                for (int x = 0; x < targetWidth; x++)
                    for (int c = 0; c < 3; c++)
                    {
                        Weights weights = horizontal[x];
                        float value = 0;
                        for (int i = 0; i < weights.Values.Length; i++)
                            value += rgb[(y * width + left + weights.Start + i) * 3 + c] * weights.Values[i];
                        intermediate[(y * targetWidth + x) * 3 + c] = value;
                    }
            for (int y = 0; y < targetHeight; y++)
                for (int x = 0; x < targetWidth; x++)
                    for (int c = 0; c < 3; c++)
                    {
                        Weights weights = vertical[y];
                        float value = 0;
                        for (int i = 0; i < weights.Values.Length; i++)
                            value += intermediate[((weights.Start + i) * targetWidth + x) * 3 + c] * weights.Values[i];
                        output[(y * targetWidth + x) * 3 + c] = MathF.Round(Math.Clamp(value, 0, 255));
                    }
        }
        else
        {
            var intermediate = new float[targetHeight * sourceWidth * 3];
            for (int y = 0; y < targetHeight; y++)
                for (int x = 0; x < sourceWidth; x++)
                    for (int c = 0; c < 3; c++)
                    {
                        Weights weights = vertical[y];
                        float value = 0;
                        for (int i = 0; i < weights.Values.Length; i++)
                            value += rgb[((weights.Start + i) * width + left + x) * 3 + c] * weights.Values[i];
                        intermediate[(y * sourceWidth + x) * 3 + c] = value;
                    }
            for (int y = 0; y < targetHeight; y++)
                for (int x = 0; x < targetWidth; x++)
                    for (int c = 0; c < 3; c++)
                    {
                        Weights weights = horizontal[x];
                        float value = 0;
                        for (int i = 0; i < weights.Values.Length; i++)
                            value += intermediate[(y * sourceWidth + weights.Start + i) * 3 + c] * weights.Values[i];
                        output[(y * targetWidth + x) * 3 + c] = MathF.Round(Math.Clamp(value, 0, 255));
                    }
        }
        return output;
    }

    private static Weights[] CreateWeights(int source, int target)
    {
        var result = new Weights[target];
        float scale = (float)source / target;
        float filterScale = Math.Max(scale, 1);
        float support = 2 * filterScale;
        for (int x = 0; x < target; x++)
        {
            float center = (x + .5f) * scale;
            int start = Math.Max(0, (int)MathF.Floor(center - support + .5f));
            int end = Math.Min(source, (int)MathF.Floor(center + support + .5f));
            var values = new float[end - start];
            float sum = 0;
            for (int i = 0; i < values.Length; i++)
            {
                float distance = MathF.Abs((start + i + .5f - center) / filterScale);
                float weight = distance < 1 ? ((1.5f * distance - 2.5f) * distance * distance + 1) :
                    distance < 2 ? (((-.5f * distance + 2.5f) * distance - 4) * distance + 2) : 0;
                values[i] = weight;
                sum += weight;
            }
            for (int i = 0; i < values.Length; i++) values[i] /= sum;
            result[x] = new Weights(start, values);
        }
        return result;
    }

    private sealed record Weights(int Start, float[] Values);
}
