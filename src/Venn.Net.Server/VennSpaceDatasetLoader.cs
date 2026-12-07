using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Parquet;
using Parquet.Data;
using Parquet.Schema;

namespace VennNet.Server;

internal static class VennSpaceDatasetLoader
{
    internal sealed record Row(string Text, int Label, int SourceRow, string Sha256);
    internal sealed record Source(string Name, string Repository, string Revision, string Config, string LabelField,
        IReadOnlyList<Row> Train, IReadOnlyList<Row> Test, int Duplicates, int OutOfScope);

    internal static async Task<Source> LoadAsync(HttpClient client, string cacheDirectory, string name, string repository,
        string revision, string config, string labelField, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(client);
        ArgumentException.ThrowIfNullOrWhiteSpace(cacheDirectory);
        if (string.IsNullOrWhiteSpace(name) || string.IsNullOrWhiteSpace(repository) || revision.Length != 40 ||
            revision.Any(character => !Uri.IsHexDigit(character)) || string.IsNullOrWhiteSpace(config) || string.IsNullOrWhiteSpace(labelField))
            throw new ArgumentException("The pinned dataset source is invalid.");

        string[] labels = [];
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var train = new List<Row>();
        var test = new List<Row>();
        int duplicates = 0, outOfScope = 0;
        foreach (string split in new[] { "train", "test" })
        {
            string path = await DownloadAsync(client, cacheDirectory, repository, revision, config, split, cancellationToken).ConfigureAwait(false);
            await using ParquetReader reader = await ParquetReader.CreateAsync(path, cancellationToken: cancellationToken).ConfigureAwait(false);
            if (labels.Length == 0) labels = ReadClassLabels(reader, labelField);
            DataField textField = reader.Schema.FindDataField("text");
            DataField label = reader.Schema.FindDataField(labelField);
            if (textField.ClrType != typeof(ReadOnlyMemory<char>) || label.ClrType != typeof(long))
                throw new InvalidDataException($"Unexpected Parquet schema for {repository} {split}.");
            List<Row> destination = split == "train" ? train : test;
            int rowNumber = 0;
            for (int groupIndex = 0; groupIndex < reader.RowGroupCount; groupIndex++)
            {
                using ParquetRowGroupReader group = reader.OpenRowGroupReader(groupIndex);
                int count = checked((int)group.RowCount);
                var texts = new string?[count];
                using RawColumnData<long> targetData = (RawColumnData<long>)await group
                    .ReadRawColumnDataBaseAsync(label, cancellationToken).ConfigureAwait(false);
                long?[] target = targetData.NullableValues.ToArray();
                await group.ReadAsync(textField, texts.AsMemory(), cancellationToken: cancellationToken).ConfigureAwait(false);
                for (int i = 0; i < count; i++, rowNumber++)
                {
                    if (texts[i] is not { } text || target[i] is not long labelIndex || labelIndex < 0 || labelIndex >= labels.Length)
                        throw new InvalidDataException($"Invalid row {rowNumber} in {repository} {split}.");
                    string labelName = labels[labelIndex];
                    if (labelName.Equals("oos", StringComparison.OrdinalIgnoreCase) ||
                        labelName.Equals("out_of_scope", StringComparison.OrdinalIgnoreCase))
                    {
                        outOfScope++;
                        continue;
                    }
                    string hash = TextHash(text);
                    if (!seen.Add(hash))
                    {
                        duplicates++;
                        continue;
                    }
                    destination.Add(new Row(text, checked((int)labelIndex), rowNumber, hash));
                }
            }
        }
        return new Source(name, repository, revision, config, labelField, train, test, duplicates, outOfScope);
    }

    internal static string TextHash(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        string normalized = string.Join(' ', value.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).ToLowerInvariant();
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(normalized)));
    }

    private static string[] ReadClassLabels(ParquetReader reader, string labelField)
    {
        if (!reader.CustomMetadata.TryGetValue("huggingface", out string? metadata))
            throw new InvalidDataException("Pinned Parquet file is missing Hugging Face feature metadata.");
        using JsonDocument document = JsonDocument.Parse(metadata);
        if (!document.RootElement.TryGetProperty("info", out JsonElement info) ||
            !info.TryGetProperty("features", out JsonElement features) ||
            !features.TryGetProperty(labelField, out JsonElement field) ||
            !field.TryGetProperty("names", out JsonElement names) || names.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"Parquet feature metadata does not define ClassLabel '{labelField}'.");
        string[] labels = names.EnumerateArray().Select(value => value.GetString() ??
            throw new InvalidDataException("ClassLabel names must be strings.")).ToArray();
        if (labels.Length == 0) throw new InvalidDataException("ClassLabel metadata is empty.");
        return labels;
    }

    private static async Task<string> DownloadAsync(HttpClient client, string cacheDirectory, string repository,
        string revision, string config, string split, CancellationToken cancellationToken)
    {
        string directory = Path.Combine(cacheDirectory, repository.Replace('/', Path.DirectorySeparatorChar), revision, config, split);
        Directory.CreateDirectory(directory);
        string destination = Path.Combine(directory, "0000.parquet");
        if (File.Exists(destination)) return destination;
        string temporary = destination + ".partial-" + Guid.NewGuid().ToString("N");
        string url = $"https://huggingface.co/datasets/{repository}/resolve/{revision}/{config}/{split}/0000.parquet?download=true";
        try
        {
            using HttpResponseMessage response = await client.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            if (response.Content.Headers.ContentLength is > 16 * 1024 * 1024)
                throw new InvalidDataException("Pinned Parquet source exceeds the download size limit.");
            await using (Stream input = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false))
            await using (var output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                byte[] buffer = new byte[81920];
                long total = 0;
                int read;
                while ((read = await input.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
                {
                    total += read;
                    if (total > 16 * 1024 * 1024) throw new InvalidDataException("Pinned Parquet source exceeds the download size limit.");
                    await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                }
            }
            File.Move(temporary, destination);
            return destination;
        }
        finally
        {
            if (File.Exists(temporary)) File.Delete(temporary);
        }
    }
}
