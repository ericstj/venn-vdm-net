using Microsoft.ML.Tokenizers;

namespace VennNet;

internal sealed class GemmaTokenizer
{
    private static readonly Dictionary<string, int> SpecialTokens = new(StringComparer.Ordinal)
    {
        ["<pad>"] = 0,
        ["<eos>"] = 1,
        ["<bos>"] = 2,
        ["<unk>"] = 3,
        ["<mask>"] = 4,
        ["<|tool>"] = 46,
        ["<tool|>"] = 47,
        ["<|tool_call>"] = 48,
        ["<tool_call|>"] = 49,
        ["<|tool_response>"] = 50,
        ["<tool_response|>"] = 51,
        ["<|\"|>"] = 52,
        ["<|think|>"] = 98,
        ["<|channel>"] = 100,
        ["<channel|>"] = 101,
        ["<|turn>"] = 105,
        ["<turn|>"] = 106,
        ["<|image>"] = 255999,
        ["<|audio>"] = 256000,
        ["<|image|>"] = 258880,
        ["<|audio|>"] = 258881,
        ["<image|>"] = 258882,
        ["<audio|>"] = 258883,
        ["<|video|>"] = 258884
    };
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly object _gate = new();

    public GemmaTokenizer(string path)
    {
        using FileStream stream = File.OpenRead(path);
        _tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: true, addEndOfSentence: true, SpecialTokens);
    }

    public int[] Encode(string text, string prompt)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length is < 1 or > 32768) throw new ArgumentException("Text must contain 1 to 32768 characters.", nameof(text));
        lock (_gate)
        {
            int[] ids = _tokenizer.EncodeToIds(prompt + text).ToArray();
            if (ids.Length > 8192) throw new ArgumentException("The text exceeds the reader's 8192-token context window.", nameof(text));
            return ids;
        }
    }
}
