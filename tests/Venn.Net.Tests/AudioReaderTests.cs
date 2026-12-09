using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using VennNet;
using Xunit;

namespace VennNetTests;

public class AudioReaderTests
{
    [Fact]
    public void DecodesPcmWavAndRejectsUnsupportedAudioFormats()
    {
        byte[] wav = Pcm16Wav([-32768, 0, 32767]);

        float[] samples = WavAudioDecoder.DecodeMono16Khz(wav);

        Assert.Equal([-1f, 0f, 32767 / 32768f], samples);
        Assert.Equal([-1f, 0.25f, 1f], WavAudioDecoder.DecodeMono16Khz(Float32Wav([-1f, 0.25f, 1f])));
        Assert.Throws<InvalidDataException>(() => WavAudioDecoder.DecodeMono16Khz(Pcm16Wav([1], sampleRate: 8000)));
        Assert.Throws<InvalidDataException>(() => WavAudioDecoder.DecodeMono16Khz([1, 2, 3]));
    }

    [Fact]
    public void LogMelFeaturesUsePaddedFrameMaskAndAudioTokenCount()
    {
        GemmaAudioFeatures oneSecond = GemmaAudioFeatureExtractor.Extract(new float[16_000]);
        Assert.Equal(99, oneSecond.FrameCount);
        Assert.Equal(25, oneSecond.SoftTokenCount);
        Assert.All(oneSecond.Mask, Assert.True);
        Assert.All(oneSecond.Values, value => Assert.Equal((float)Math.Log(0.001), value, 5));

        GemmaAudioFeatures shortClip = GemmaAudioFeatureExtractor.Extract(new float[320]);
        Assert.Equal(2, shortClip.FrameCount);
        Assert.Equal([true, false], shortClip.Mask);
        Assert.Equal(1, shortClip.SoftTokenCount);
        Assert.All(shortClip.Values.Skip(128), value => Assert.Equal(0, value));
        Assert.Throws<InvalidDataException>(() => GemmaAudioFeatureExtractor.Extract(new float[1]));
    }

    [Fact]
    public void LogMelFeaturesPreserveSignalEnergy()
    {
        var samples = new float[16_000];
        for (int i = 0; i < samples.Length; i++) samples[i] = (float)(0.5 * Math.Sin(2 * Math.PI * 440 * i / 16_000));

        GemmaAudioFeatures features = GemmaAudioFeatureExtractor.Extract(samples);

        Assert.Contains(features.Values, value => value > (float)Math.Log(0.001) + 1);
        Assert.All(features.Values, value => Assert.True(float.IsFinite(value)));
        (int Frame, int Mel, float Expected)[] reference =
        [
            (0, 0, -6.9077554f), (0, 1, 0.8085560f), (0, 32, 0.8714927f), (0, 64, -1.2412595f),
            (1, 1, -4.0190868f), (1, 32, -1.7934264f), (1, 64, -6.3975534f), (49, 10, -3.9142549f),
            (49, 127, -6.9017811f), (98, 1, -4.8617549f), (98, 32, -1.7889657f), (98, 127, -6.9026623f),
        ];
        foreach ((int frame, int mel, float expected) in reference)
        {
            float actual = features.Values[frame * 128 + mel];
            Assert.True(Math.Abs(actual - expected) <= 0.0002f, $"frame {frame}, mel {mel}: expected {expected}, got {actual}");
        }
    }

    [SkippableFact]
    public void AudioVectorsAreNormalizedWhenOnnxWeightsAreConfigured()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path) || !File.Exists(Path.Combine(path, "onnx", "audio_encoder.onnx_data")),
            "Set VENN_READER_MODEL_DIR to the ONNX model including audio weights.");
        using var reader = EmbeddingGemmaAudioReader.Load(path!);

        float[] vector = reader.EncodeWav(Pcm16Wav(Enumerable.Range(0, 16_000)
            .Select(i => (short)(Math.Sin(2 * Math.PI * 440 * i / 16_000) * short.MaxValue)).ToArray()));

        Assert.Equal(768, vector.Length);
        Assert.All(vector, value => Assert.True(float.IsFinite(value)));
        Assert.InRange(Math.Sqrt(vector.Sum(value => (double)value * value)), 0.99999, 1.00001);
        Assert.Equal("audio-default", EmbeddingGemmaAudioReader.Tag().Representation);
    }

    [SkippableFact]
    public void OnnxAudioMatchesPinnedPyTorch()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path) || !File.Exists(Path.Combine(path, "onnx", "audio_encoder.onnx_data")),
            "Set VENN_READER_MODEL_DIR to the ONNX model including audio weights.");
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "pytorch_reader_oracle.json")));
        using var reader = EmbeddingGemmaAudioReader.Load(path!);
        short[] samples = Enumerable.Range(0, 16_000)
            .Select(i => (short)(Math.Sin(2 * Math.PI * 440 * i / 16_000) * short.MaxValue)).ToArray();
        float[] vector = reader.EncodeWav(Pcm16Wav(samples));
        ReaderParityAssertions.Matches(oracle.RootElement.GetProperty("audio").GetProperty("vector"), vector,
            0.999, 0.01, "audio");
    }

    private static byte[] Pcm16Wav(short[] samples, int sampleRate = 16_000)
    {
        byte[] wav = new byte[44 + samples.Length * 2];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(wav, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(4), (uint)(wav.Length - 8));
        Encoding.ASCII.GetBytes("WAVEfmt ").CopyTo(wav, 8);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(16), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(20), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(22), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(24), (uint)sampleRate);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(28), (uint)(sampleRate * 2));
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(32), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(34), 16);
        Encoding.ASCII.GetBytes("data").CopyTo(wav, 36);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(40), (uint)(samples.Length * 2));
        for (int i = 0; i < samples.Length; i++) BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(44 + i * 2), samples[i]);
        return wav;
    }

    private static byte[] Float32Wav(float[] samples)
    {
        byte[] wav = new byte[44 + samples.Length * 4];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(wav, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(4), (uint)(wav.Length - 8));
        Encoding.ASCII.GetBytes("WAVEfmt ").CopyTo(wav, 8);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(16), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(20), 3);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(22), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(24), 16_000);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(28), 64_000);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(32), 4);
        BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(34), 32);
        Encoding.ASCII.GetBytes("data").CopyTo(wav, 36);
        BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(40), (uint)(samples.Length * 4));
        for (int i = 0; i < samples.Length; i++)
            BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(44 + i * 4), BitConverter.SingleToInt32Bits(samples[i]));
        return wav;
    }
}
