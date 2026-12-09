using System.Buffers.Binary;
using System.Text.Json;
using VennNet;

namespace VennNet.Server;

internal sealed class VennSpaceEmbeddingCache(string directory)
{
    private const int Dimensions = 768;
    private const int BytesPerVector = Dimensions * sizeof(ushort);

    internal sealed record Result(IReadOnlyDictionary<string, float[]> Vectors, int Hits, int Misses, long Bytes);

    internal async Task<Result> EncodeAsync(EmbeddingGemmaReader reader, IReadOnlyList<VennSpaceDatasetLoader.Row> rows,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(reader);
        string cacheDirectory = Path.Combine(directory, "f9972ac22e696a105c482202646979e33e4b5a1e", "Classification");
        Directory.CreateDirectory(cacheDirectory);
        string dataPath = Path.Combine(cacheDirectory, "vectors.f16");
        string indexPath = Path.Combine(cacheDirectory, "index.json");
        Dictionary<string, long> index = File.Exists(indexPath)
            ? JsonSerializer.Deserialize<Dictionary<string, long>>(await File.ReadAllBytesAsync(indexPath, cancellationToken).ConfigureAwait(false))
                ?? throw new InvalidDataException("Invalid embedding cache index.")
            : new Dictionary<string, long>(StringComparer.Ordinal);
        if (index.Count > 0 && !File.Exists(dataPath)) throw new InvalidDataException("Embedding cache data file is missing.");
        var unique = new List<VennSpaceDatasetLoader.Row>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (VennSpaceDatasetLoader.Row row in rows)
            if (seen.Add(row.Sha256)) unique.Add(row);
        var vectors = new Dictionary<string, float[]>(unique.Count, StringComparer.Ordinal);
        int hits = 0;
        using (var data = new FileStream(dataPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read, 81920, FileOptions.RandomAccess))
        {
            var bytes = new byte[BytesPerVector];
            foreach (VennSpaceDatasetLoader.Row row in unique)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!index.TryGetValue(row.Sha256, out long offset)) continue;
                if (offset < 0 || offset > data.Length - BytesPerVector)
                    throw new InvalidDataException("Embedding cache index points outside its vector file.");
                data.Position = offset;
                await data.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);
                var vector = new float[Dimensions];
                for (int i = 0; i < vector.Length; i++)
                    vector[i] = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2, 2)));
                VectorMath.ValidateAndNormalize(vector, vector, Dimensions, nameof(index));
                vectors.Add(row.Sha256, vector);
                hits++;
            }
            VennSpaceDatasetLoader.Row[] missing = unique.Where(row => !vectors.ContainsKey(row.Sha256)).ToArray();
            int misses = missing.Length;
            for (int start = 0; start < missing.Length; start += EmbeddingGemmaReader.DefaultBatchSize)
            {
                cancellationToken.ThrowIfCancellationRequested();
                VennSpaceDatasetLoader.Row[] batch = missing.Skip(start).Take(EmbeddingGemmaReader.DefaultBatchSize).ToArray();
                float[][] encoded = reader.EncodeBatch(batch.Select(row => row.Text).ToArray());
                foreach ((VennSpaceDatasetLoader.Row row, float[] vector) in batch.Zip(encoded))
                {
                    long offset = data.Length;
                    data.Position = offset;
                    for (int i = 0; i < vector.Length; i++)
                        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2, 2), BitConverter.HalfToUInt16Bits((Half)vector[i]));
                    await data.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
                    index[row.Sha256] = offset;
                    var replay = new float[Dimensions];
                    for (int i = 0; i < replay.Length; i++)
                        replay[i] = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2, 2)));
                    VectorMath.ValidateAndNormalize(replay, replay, Dimensions, nameof(index));
                    vectors.Add(row.Sha256, replay);
                }
                await data.FlushAsync(cancellationToken).ConfigureAwait(false);
                await WriteIndexAsync(indexPath, index, cancellationToken).ConfigureAwait(false);
            }
        }
        return new Result(vectors, hits, unique.Count - hits, checked((long)vectors.Count * BytesPerVector));
    }

    private static async Task WriteIndexAsync(string path, Dictionary<string, long> index, CancellationToken cancellationToken)
    {
        string temporary = path + ".tmp-" + Guid.NewGuid().ToString("N");
        try
        {
            await File.WriteAllBytesAsync(temporary, JsonSerializer.SerializeToUtf8Bytes(index), cancellationToken).ConfigureAwait(false);
            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    File.Move(temporary, path, overwrite: true);
                    break;
                }
                catch (Exception error) when (OperatingSystem.IsWindows() && attempt < 3 &&
                    (error.HResult & 0xffff) is 5 or 32 or 33)
                {
                    await Task.Delay(25 << attempt, cancellationToken).ConfigureAwait(false);
                }
            }
        }
        finally
        {
            if (File.Exists(temporary)) File.Delete(temporary);
        }
    }
}
