using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Microsoft.Data.Sqlite;
using VennNet;

namespace VennNet.Server;

internal sealed class VennServingEmbeddingCache
{
    private const int TextDimensions = 768;
    private static readonly Lazy<bool> SqliteProvider = new(() =>
    {
        if (OperatingSystem.IsWindows()) SQLitePCL.raw.SetProvider(new SQLitePCL.SQLite3Provider_winsqlite3());
        else if (OperatingSystem.IsLinux())
        {
            System.Reflection.Assembly provider = typeof(SQLitePCL.SQLite3Provider_sqlite3).Assembly;
            System.Runtime.InteropServices.NativeLibrary.SetDllImportResolver(provider,
                (name, _, _) => name == "sqlite3"
                    ? System.Runtime.InteropServices.NativeLibrary.Load("libsqlite3.so.0")
                    : IntPtr.Zero);
            SQLitePCL.raw.SetProvider(new SQLitePCL.SQLite3Provider_sqlite3());
        }
        else SQLitePCL.raw.SetProvider(new SQLitePCL.SQLite3Provider_sqlite3());
        return true;
    });
    private readonly string _connectionString;
    private readonly object _gate = new();

    internal VennServingEmbeddingCache(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        _ = SqliteProvider.Value;
        string fullPath = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        _connectionString = new SqliteConnectionStringBuilder
        {
            DataSource = fullPath,
            DefaultTimeout = 120,
            Pooling = false
        }.ToString();

        using SqliteConnection connection = OpenConnection();
        using SqliteCommand command = connection.CreateCommand();
        command.CommandText = "CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, value BLOB)";
        command.ExecuteNonQuery();
    }

    internal static string TextKey(string text, EmbeddingPrompt prompt)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (prompt is not (EmbeddingPrompt.Classification or EmbeddingPrompt.SentenceSimilarity or EmbeddingPrompt.Clustering))
            throw new ArgumentOutOfRangeException(nameof(prompt));
        string jsonText = JsonString(text);
        string payload = $"[\"{VennReaderDownloader.ModelId}\", \"{VennReaderDownloader.ModelRevision}\", \"text-only\", \"{prompt}\", {TextDimensions}, {jsonText}]";
        return Hash(Encoding.UTF8.GetBytes(payload));
    }

    internal static string MediaKey(string kind, ReadOnlySpan<byte> content)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kind);
        string metadata = $"[\"{VennReaderDownloader.ModelId}\", \"{VennReaderDownloader.ModelRevision}\", \"full\", \"{kind}\"]";
        return HashWithContent(metadata, content);
    }

    internal static string FrameKey(int height, int width, string representation, ReadOnlySpan<byte> content)
    {
        string metadata = FormattableString.Invariant(
            $"[\"{VennReaderDownloader.ModelId}\", \"{VennReaderDownloader.ModelRevision}\", \"frames\", \"{representation}\", {height}, {width}]");
        return HashWithContent(metadata, content);
    }

    internal float[][] Encode<T>(IReadOnlyList<T> items, IReadOnlyList<string> keys,
        Func<IReadOnlyList<T>, float[][]> encode, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(items);
        ArgumentNullException.ThrowIfNull(keys);
        ArgumentNullException.ThrowIfNull(encode);
        if (items.Count != keys.Count) throw new ArgumentException("Cache key count must match item count.", nameof(keys));
        if (items.Count == 0) return [];

        lock (_gate)
        {
            var uniqueItems = new List<T>(items.Count);
            var uniqueKeys = new List<string>(items.Count);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            for (int i = 0; i < items.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                string key = keys[i] ?? throw new ArgumentException("Cache keys cannot be null.", nameof(keys));
                if (seen.Add(key))
                {
                    uniqueItems.Add(items[i]);
                    uniqueKeys.Add(key);
                }
            }

            var vectors = new Dictionary<string, float[]>(uniqueKeys.Count, StringComparer.Ordinal);
            using (SqliteConnection connection = OpenConnection())
            using (SqliteCommand select = connection.CreateCommand())
            {
                select.CommandText = "SELECT value FROM vectors WHERE key = $key";
                SqliteParameter keyParameter = select.Parameters.Add("$key", SqliteType.Text);
                foreach (string key in uniqueKeys)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    keyParameter.Value = key;
                    using SqliteDataReader reader = select.ExecuteReader();
                    if (reader.Read()) vectors.Add(key, Decode(reader.GetFieldValue<byte[]>(0)));
                }
            }

            var missingItems = new List<T>();
            var missingKeys = new List<string>();
            for (int i = 0; i < uniqueKeys.Count; i++)
            {
                if (!vectors.ContainsKey(uniqueKeys[i]))
                {
                    missingItems.Add(uniqueItems[i]);
                    missingKeys.Add(uniqueKeys[i]);
                }
            }

            if (missingItems.Count > 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float[][] encoded = encode(missingItems);
                if (encoded.Length != missingItems.Count)
                    throw new InvalidDataException("Embedding reader returned an invalid batch.");

                var blobs = new byte[encoded.Length][];
                for (int i = 0; i < encoded.Length; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    blobs[i] = EncodeVector(encoded[i]);
                    vectors.Add(missingKeys[i], Decode(blobs[i]));
                }

                using SqliteConnection connection = OpenConnection();
                using SqliteTransaction transaction = connection.BeginTransaction();
                using SqliteCommand insert = connection.CreateCommand();
                insert.Transaction = transaction;
                insert.CommandText = "INSERT OR IGNORE INTO vectors(key, value) VALUES ($key, $value)";
                SqliteParameter insertKey = insert.Parameters.Add("$key", SqliteType.Text);
                SqliteParameter insertValue = insert.Parameters.Add("$value", SqliteType.Blob);
                for (int i = 0; i < missingKeys.Count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    insertKey.Value = missingKeys[i];
                    insertValue.Value = blobs[i];
                    insert.ExecuteNonQuery();
                }
                transaction.Commit();
            }

            var result = new float[items.Count][];
            for (int i = 0; i < result.Length; i++) result[i] = (float[])vectors[keys[i]].Clone();
            return result;
        }
    }

    private SqliteConnection OpenConnection()
    {
        var connection = new SqliteConnection(_connectionString);
        connection.Open();
        return connection;
    }

    private static byte[] EncodeVector(float[]? vector)
    {
        if (vector is null || vector.Length == 0)
            throw new InvalidDataException("Embedding reader must return a non-empty vector.");
        double squaredNorm = 0;
        foreach (float value in vector)
        {
            if (!float.IsFinite(value)) throw new InvalidDataException("Embedding reader returned a non-finite vector.");
            squaredNorm += (double)value * value;
        }
        if (squaredNorm <= 1e-24) throw new InvalidDataException("Embedding reader returned a zero vector.");

        double norm = Math.Sqrt(squaredNorm);
        var bytes = new byte[checked(vector.Length * sizeof(ushort))];
        for (int i = 0; i < vector.Length; i++)
        {
            Half value = (Half)(vector[i] / norm);
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * sizeof(ushort)), BitConverter.HalfToUInt16Bits(value));
        }
        return bytes;
    }

    private static float[] Decode(byte[] bytes)
    {
        if (bytes.Length == 0 || bytes.Length % sizeof(ushort) != 0)
            throw new InvalidDataException("Embedding cache vector has an invalid length.");
        var vector = new float[bytes.Length / sizeof(ushort)];
        double squaredNorm = 0;
        for (int i = 0; i < vector.Length; i++)
        {
            vector[i] = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * sizeof(ushort))));
            if (!float.IsFinite(vector[i])) throw new InvalidDataException("Embedding cache contains a non-finite vector.");
            squaredNorm += (double)vector[i] * vector[i];
        }
        if (squaredNorm <= 1e-24) throw new InvalidDataException("Embedding cache contains a zero vector.");
        double norm = Math.Sqrt(squaredNorm);
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
        return vector;
    }

    private static string HashWithContent(string metadata, ReadOnlySpan<byte> content)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(Encoding.UTF8.GetBytes(metadata));
        hash.AppendData(content);
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    private static string JsonString(string value)
    {
        var json = new StringBuilder(value.Length + 2).Append('"');
        for (int i = 0; i < value.Length; i++)
        {
            char character = value[i];
            switch (character)
            {
                case '"': json.Append("\\\""); break;
                case '\\': json.Append("\\\\"); break;
                case '\b': json.Append("\\b"); break;
                case '\f': json.Append("\\f"); break;
                case '\n': json.Append("\\n"); break;
                case '\r': json.Append("\\r"); break;
                case '\t': json.Append("\\t"); break;
                default:
                    if (character < ' ' || char.IsSurrogate(character) &&
                        !(char.IsHighSurrogate(character) && i + 1 < value.Length && char.IsLowSurrogate(value[i + 1])))
                        json.Append("\\u").Append(((int)character).ToString("x4", CultureInfo.InvariantCulture));
                    else
                    {
                        json.Append(character);
                        if (char.IsHighSurrogate(character)) json.Append(value[++i]);
                    }
                    break;
            }
        }
        return json.Append('"').ToString();
    }

    private static string Hash(byte[] value) => Convert.ToHexString(SHA256.HashData(value)).ToLowerInvariant();
}
