using System.Text.Json;
using Microsoft.Extensions.AI;
using VennNet;
using Xunit;

namespace VennNetTests;

public class ReaderTests
{
    [Fact]
    public void TokenizerMatchesHuggingFace()
    {
        var tokenizer = new GemmaTokenizer(Path.Combine(AppContext.BaseDirectory, "models", "embeddinggemma-2", "tokenizer.model"));
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "reader_oracle.json")));
        foreach (JsonElement row in oracle.RootElement.GetProperty("cases").EnumerateArray())
        {
            string text = row.GetProperty("text").GetString()!;
            int[] expected = row.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            string prompt = row.GetProperty("prompt").GetString() switch
            {
                "Classification" => "task: classification | query: ",
                "SentenceSimilarity" => "task: sentence similarity | query: ",
                "Clustering" => "task: clustering | query: ",
                _ => throw new InvalidDataException()
            };
            int[] actual = tokenizer.Encode(text, prompt);
            Assert.True(expected.SequenceEqual(actual), $"{text}: expected [{string.Join(", ", expected)}], got [{string.Join(", ", actual)}]");
        }
    }

    [SkippableFact]
    public void BatchEncodingMatchesSingleTexts()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path), "Set VENN_READER_MODEL_DIR to the ONNX model directory to run the reader test.");
        using var reader = EmbeddingGemmaReader.Load(path!);
        string[] texts = ["I cannot sign in", "Refund my last invoice because the total did not match the quote", "ok",
            "The upgrade failed halfway and now the dashboard shows an error every time I open the reports page", "ok"];
        float[][] batch = reader.EncodeBatch(texts, batchSize: 3);
        Assert.Equal(texts.Length, batch.Length);
        for (int i = 0; i < texts.Length; i++)
        {
            float[] single = reader.Encode(texts[i]);
            for (int j = 0; j < single.Length; j++)
                Assert.True(Math.Abs(single[j] - batch[i][j]) < 2e-5, $"text {i}, index {j}: expected {single[j]}, got {batch[i][j]}");
        }
        Assert.Empty(reader.EncodeBatch([]));
        Assert.Throws<ArgumentOutOfRangeException>(() => reader.EncodeBatch(texts, 0));
    }

    [SkippableFact]
    public async Task OnnxReaderMatchesExport()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path), "Set VENN_READER_MODEL_DIR to the ONNX model directory to run the reader test.");
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "reader_oracle.json")));
        using var reader = EmbeddingGemmaReader.Load(path!);
        foreach (JsonElement row in oracle.RootElement.GetProperty("embeddings").EnumerateArray())
        {
            EmbeddingPrompt prompt = Enum.Parse<EmbeddingPrompt>(row.GetProperty("prompt").GetString()!);
            string text = row.GetProperty("text").GetString()!;
            float[] vector = reader.EncodeBatch([text], prompt)[0];
            float[] expected = row.GetProperty("vector").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            Assert.Equal(expected.Length, vector.Length);
            for (int i = 0; i < vector.Length; i++)
                Assert.True(Math.Abs(expected[i] - vector[i]) < 2e-5, $"{prompt}, index {i}: expected {expected[i]}, got {vector[i]}");
            if (prompt == EmbeddingPrompt.Classification)
            {
                IEmbeddingGenerator<string, Embedding<float>> generator = reader;
                var result = await generator.GenerateAsync([text]);
                Assert.Equal(vector, result[0].Vector.ToArray());
                using var cancelled = new CancellationTokenSource();
                cancelled.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await generator.GenerateAsync([], cancellationToken: cancelled.Token));
            }
        }
        var service = new VennTextService(VennModel.Load(Path.Combine(AppContext.BaseDirectory, "models", "venn-1")), reader);
        using JsonDocument decisionOracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "text_decision_oracle.json")));
        JsonElement request = decisionOracle.RootElement.GetProperty("request"), expectedDecision = decisionOracle.RootElement.GetProperty("answer");
        VennTextOption[] options = request.GetProperty("options").EnumerateArray().Select(item =>
            new VennTextOption(item.GetProperty("label").GetString()!, item.GetProperty("text").GetString()!)).ToArray();
        DecisionResult decision = await service.ChoiceAsync(request.GetProperty("state").GetString()!,
            request.GetProperty("instructions").GetString()!, options);
        Assert.Equal(expectedDecision.GetProperty("answer").GetString(), decision.Answer);
        Assert.Equal(expectedDecision.GetProperty("calibrated").GetBoolean(), decision.Calibrated);
        foreach (JsonProperty probability in expectedDecision.GetProperty("probabilities").EnumerateObject())
            Assert.True(Math.Abs(probability.Value.GetDouble() - decision.Probabilities[probability.Name]) < 2e-5,
                $"{probability.Name}: expected {probability.Value.GetDouble()}, got {decision.Probabilities[probability.Name]}");
        Assert.True(Math.Abs(expectedDecision.GetProperty("confidence").GetDouble() - decision.Confidence) < 2e-5);
    }

    [SkippableFact]
    public void OnnxTextVectorsMatchPinnedPyTorch()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path), "Set VENN_READER_MODEL_DIR to the ONNX model directory to run the reader test.");
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "pytorch_reader_oracle.json")));
        using var reader = EmbeddingGemmaReader.Load(path!);
        foreach (JsonElement row in oracle.RootElement.GetProperty("texts").EnumerateArray())
        {
            EmbeddingPrompt prompt = Enum.Parse<EmbeddingPrompt>(row.GetProperty("prompt").GetString()!);
            float[] vector = reader.EncodeBatch([row.GetProperty("text").GetString()!], prompt)[0];
            ReaderParityAssertions.Matches(row.GetProperty("vector"), vector, 0.9997, 0.004,
                $"{prompt} {row.GetProperty("text").GetString()}");
        }
    }
}
