using System.Buffers.Binary;
using Microsoft.ML.OnnxRuntime;

namespace VennNet;

/// <summary>Encodes mono WAV audio with the pinned EmbeddingGemma 2 ONNX export.</summary>
public sealed class EmbeddingGemmaAudioReader : IDisposable
{
    private static readonly string[] AudioInputs = ["input_features", "input_features_mask"];
    private static readonly string[] AudioOutputs = ["audio_features"];
    private static readonly string[] TextInputs = ["input_ids", "attention_mask", "image_features", "video_features", "audio_features"];
    private static readonly string[] TextOutputs = ["sentence_embedding"];
    private readonly InferenceSession _audio;
    private readonly InferenceSession _text;
    private readonly bool _ownsText;
    private readonly RunOptions _runOptions = new();
    private readonly OrtValue _emptyFeatures = OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [0, 512]);
    private bool _disposed;

    private EmbeddingGemmaAudioReader(InferenceSession audio, InferenceSession text, bool ownsText)
    {
        _audio = audio;
        _text = text;
        _ownsText = ownsText;
    }

    /// <summary>Load the full-precision audio and language ONNX models from a local model directory.</summary>
    public static EmbeddingGemmaAudioReader Load(string directory, SessionOptions? sessionOptions = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        if (sessionOptions is null)
        {
            using SessionOptions defaults = EmbeddingGemmaReader.CreateSessionOptions();
            return Load(directory, defaults);
        }
        var audio = new InferenceSession(Path.Combine(directory, "onnx", "audio_encoder.onnx"), sessionOptions);
        try
        {
            var text = new InferenceSession(Path.Combine(directory, "onnx", "model.onnx"), sessionOptions);
            return new EmbeddingGemmaAudioReader(audio, text, ownsText: true);
        }
        catch
        {
            audio.Dispose();
            throw;
        }
    }

    internal static EmbeddingGemmaAudioReader Load(string directory, InferenceSession sharedTextSession)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(sharedTextSession);
        using SessionOptions defaults = EmbeddingGemmaReader.CreateSessionOptions();
        var audio = new InferenceSession(Path.Combine(directory, "onnx", "audio_encoder.onnx"), defaults);
        return new EmbeddingGemmaAudioReader(audio, sharedTextSession, ownsText: false);
    }

    /// <summary>Return the upstream vector tag for 40 ms audio-token embeddings.</summary>
    public static VectorTag Tag() => new("venn-1", VectorTag.Venn1Revision, "audio-default", 768, "audio");

    /// <summary>Decode and embed one mono 16 kHz WAV payload.</summary>
    public float[] EncodeWav(ReadOnlyMemory<byte> wav, CancellationToken cancellationToken = default)
        => EncodeWavs([wav], cancellationToken)[0];

    /// <summary>Decode and embed 1..512 mono 16 kHz WAV payloads, each at most 30 seconds.</summary>
    public float[][] EncodeWavs(IReadOnlyList<ReadOnlyMemory<byte>> wavs, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(wavs);
        if (wavs.Count is < 1 or > 512 || wavs.Any(wav => wav.IsEmpty) ||
            wavs.Sum(wav => (long)wav.Length) > 6_000_000)
            throw new ArgumentException("Provide 1..512 nonempty WAV payloads totaling at most 6 MB.", nameof(wavs));

        var vectors = new float[wavs.Count][];
        for (int i = 0; i < wavs.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            vectors[i] = EncodeOne(wavs[i].Span, cancellationToken);
        }
        return vectors;
    }

    private float[] EncodeOne(ReadOnlySpan<byte> wav, CancellationToken cancellationToken)
    {
        float[] samples = WavAudioDecoder.DecodeMono16Khz(wav);
        GemmaAudioFeatures features = GemmaAudioFeatureExtractor.Extract(samples, cancellationToken);
        long[] featureShape = [1, features.FrameCount, 128];
        long[] maskShape = [1, features.FrameCount];
        using OrtValue featureInput = OrtValue.CreateTensorValueFromMemory(features.Values, featureShape);
        using OrtValue maskInput = OrtValue.CreateTensorValueFromMemory(features.Mask, maskShape);
        using IDisposableReadOnlyCollection<OrtValue> audioOutput = _audio.Run(_runOptions, AudioInputs,
            [featureInput, maskInput], AudioOutputs);
        float[] audioFeatures = audioOutput[0].GetTensorDataAsSpan<float>().ToArray();
        if (audioFeatures.Length != features.SoftTokenCount * 512)
            throw new InvalidDataException("Invalid audio embedding output from the ONNX model.");

        var ids = new long[features.SoftTokenCount + 4];
        ids[0] = 2;
        ids[1] = 256000;
        Array.Fill(ids, 258881, 2, features.SoftTokenCount);
        ids[^2] = 258883;
        ids[^1] = 1;
        var attentionMask = new long[ids.Length];
        Array.Fill(attentionMask, 1);
        using OrtValue inputIds = OrtValue.CreateTensorValueFromMemory(ids, [1, ids.Length]);
        using OrtValue textMask = OrtValue.CreateTensorValueFromMemory(attentionMask, [1, ids.Length]);
        using OrtValue audioFeatureValue = OrtValue.CreateTensorValueFromMemory(audioFeatures, [features.SoftTokenCount, 512]);
        using IDisposableReadOnlyCollection<OrtValue> result = _text.Run(_runOptions, TextInputs,
            [inputIds, textMask, _emptyFeatures, _emptyFeatures, audioFeatureValue], TextOutputs);
        float[] vector = result[0].GetTensorDataAsSpan<float>().ToArray();
        if (vector.Length != 768) throw new InvalidDataException("Invalid embedding output from the ONNX model.");
        Normalize(vector);
        return vector;
    }

    private static void Normalize(Span<float> vector)
    {
        double squared = 0;
        foreach (float value in vector)
        {
            if (!float.IsFinite(value)) throw new InvalidDataException("Invalid embedding output from the ONNX model.");
            squared += (double)value * value;
        }
        double norm = Math.Sqrt(squared);
        if (norm <= 1e-12) throw new InvalidDataException("The ONNX model returned a zero embedding.");
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(vector[i] / norm);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _audio.Dispose();
        if (_ownsText) _text.Dispose();
        _runOptions.Dispose();
        _emptyFeatures.Dispose();
        _disposed = true;
    }
}

internal readonly record struct GemmaAudioFeatures(float[] Values, bool[] Mask, int FrameCount, int SoftTokenCount);

internal static class GemmaAudioFeatureExtractor
{
    private const int SampleRate = 16_000;
    private const int FeatureSize = 128;
    private const int FrameLength = 320;
    private const int HopLength = 160;
    private const int FftLength = 512;
    private const int PadMultiple = 128;
    private const int MaxSamples = 480_000;
    private const double MelFloor = 0.001;
    private static readonly float[] Window = CreateWindow();
    private static readonly double[,] MelFilters = CreateMelFilters();

    internal static GemmaAudioFeatures Extract(ReadOnlySpan<float> samples, CancellationToken cancellationToken = default)
    {
        if (samples.Length is < 1 or > MaxSamples || ContainsNonFinite(samples))
            throw new InvalidDataException("Audio must contain 1..480000 finite samples at 16 kHz.");
        int paddedLength = checked((samples.Length + PadMultiple - 1) / PadMultiple * PadMultiple);
        int frameExtent = paddedLength + FrameLength / 2 - (FrameLength + 1);
        int frameCount = frameExtent < 0 ? 0 : frameExtent / HopLength + 1;
        if (frameCount == 0) throw new InvalidDataException("Audio is too short to produce an audio token.");
        var values = new float[checked(frameCount * FeatureSize)];
        var mask = new bool[frameCount];
        var real = new double[FftLength];
        var imaginary = new double[FftLength];
        var magnitudes = new double[FftLength / 2 + 1];
        int padLeft = FrameLength / 2;
        for (int frame = 0; frame < frameCount; frame++)
        {
            if ((frame & 31) == 0) cancellationToken.ThrowIfCancellationRequested();
            int frameStart = frame * HopLength;
            for (int i = 0; i < FrameLength; i++)
            {
                int sampleIndex = frameStart + i - padLeft;
                real[i] = (uint)sampleIndex < (uint)samples.Length ? samples[sampleIndex] * Window[i] : 0;
            }
            Array.Clear(real, FrameLength, FftLength - FrameLength);
            Array.Clear(imaginary);
            Transform(real, imaginary);
            for (int bin = 0; bin < magnitudes.Length; bin++)
                magnitudes[bin] = Math.Sqrt(real[bin] * real[bin] + imaginary[bin] * imaginary[bin]);
            int lastSample = frameStart + FrameLength;
            mask[frame] = lastSample >= padLeft && lastSample < padLeft + samples.Length;
            for (int mel = 0; mel < FeatureSize; mel++)
            {
                double energy = 0;
                for (int bin = 0; bin < magnitudes.Length; bin++) energy += magnitudes[bin] * MelFilters[bin, mel];
                values[frame * FeatureSize + mel] = mask[frame] ? (float)Math.Log(energy + MelFloor) : 0;
            }
        }
        int softTokenCount = 0;
        for (int i = 0; i < mask.Length; i += 4)
            if (mask[i]) softTokenCount++;
        if (softTokenCount == 0) throw new InvalidDataException("Audio is too short to produce an audio token.");
        return new GemmaAudioFeatures(values, mask, frameCount, softTokenCount);
    }

    private static bool ContainsNonFinite(ReadOnlySpan<float> samples)
    {
        foreach (float sample in samples)
            if (!float.IsFinite(sample)) return true;
        return false;
    }

    private static float[] CreateWindow()
    {
        var result = new float[FrameLength];
        for (int i = 0; i < result.Length; i++) result[i] = (float)(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / FrameLength));
        return result;
    }

    private static double[,] CreateMelFilters()
    {
        int bins = FftLength / 2 + 1;
        var filters = new double[bins, FeatureSize];
        static double ToMel(double frequency) => 2595 * Math.Log10(1 + frequency / 700);
        static double ToHz(double mel) => 700 * (Math.Pow(10, mel / 2595) - 1);
        double minMel = ToMel(0), maxMel = ToMel(SampleRate / 2.0);
        var edges = new double[FeatureSize + 2];
        for (int i = 0; i < edges.Length; i++) edges[i] = ToHz(minMel + (maxMel - minMel) * i / (FeatureSize + 1));
        for (int bin = 0; bin < bins; bin++)
        {
            double frequency = (double)bin * SampleRate / FftLength;
            for (int mel = 0; mel < FeatureSize; mel++)
            {
                double rising = (frequency - edges[mel]) / (edges[mel + 1] - edges[mel]);
                double falling = (edges[mel + 2] - frequency) / (edges[mel + 2] - edges[mel + 1]);
                filters[bin, mel] = Math.Max(0, Math.Min(rising, falling));
            }
        }
        return filters;
    }

    private static void Transform(double[] real, double[] imaginary)
    {
        int n = real.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imaginary[i], imaginary[j]) = (imaginary[j], imaginary[i]);
            }
        }
        for (int size = 2; size <= n; size <<= 1)
        {
            double angle = -2 * Math.PI / size;
            double stepReal = Math.Cos(angle), stepImaginary = Math.Sin(angle);
            for (int start = 0; start < n; start += size)
            {
                double factorReal = 1, factorImaginary = 0;
                int half = size / 2;
                for (int offset = 0; offset < half; offset++)
                {
                    int even = start + offset, odd = even + half;
                    double oddReal = real[odd] * factorReal - imaginary[odd] * factorImaginary;
                    double oddImaginary = real[odd] * factorImaginary + imaginary[odd] * factorReal;
                    real[odd] = real[even] - oddReal;
                    imaginary[odd] = imaginary[even] - oddImaginary;
                    real[even] += oddReal;
                    imaginary[even] += oddImaginary;
                    (factorReal, factorImaginary) = (factorReal * stepReal - factorImaginary * stepImaginary,
                        factorReal * stepImaginary + factorImaginary * stepReal);
                }
            }
        }
    }
}

internal static class WavAudioDecoder
{
    private const int MaximumBytes = 6_000_000;
    private const int SampleRate = 16_000;
    private const int MaximumFrames = 480_000;

    internal static float[] DecodeMono16Khz(ReadOnlySpan<byte> wav)
    {
        if (wav.Length is < 44 or > MaximumBytes || !FourCc(wav, 0, "RIFF") || !FourCc(wav, 8, "WAVE"))
            throw new InvalidDataException("Audio must be a valid WAV file no larger than 6 MB.");
        uint riffSize = BinaryPrimitives.ReadUInt32LittleEndian(wav[4..]);
        long containerEnd = 8L + riffSize;
        if (containerEnd < 12 || containerEnd > wav.Length)
            throw new InvalidDataException("The WAV container has an invalid size.");

        int format = 0, channels = 0, sampleRate = 0, byteRate = 0, blockAlign = 0, bitsPerSample = 0;
        ReadOnlySpan<byte> data = default;
        bool haveFormat = false, haveData = false;
        long offset = 12;
        while (offset + 8 <= containerEnd)
        {
            int chunkOffset = checked((int)offset);
            uint chunkLength = BinaryPrimitives.ReadUInt32LittleEndian(wav[(chunkOffset + 4)..]);
            long chunkStart = offset + 8, chunkEnd = chunkStart + chunkLength;
            if (chunkEnd > containerEnd || chunkEnd > wav.Length)
                throw new InvalidDataException("A WAV chunk has an invalid size.");
            ReadOnlySpan<byte> chunk = wav.Slice(checked((int)chunkStart), checked((int)chunkLength));
            if (FourCc(wav, chunkOffset, "fmt "))
            {
                if (haveFormat || chunk.Length < 16) throw new InvalidDataException("The WAV format chunk is invalid.");
                format = BinaryPrimitives.ReadUInt16LittleEndian(chunk);
                channels = BinaryPrimitives.ReadUInt16LittleEndian(chunk[2..]);
                uint rate = BinaryPrimitives.ReadUInt32LittleEndian(chunk[4..]);
                sampleRate = rate <= int.MaxValue ? (int)rate : 0;
                uint ratePerSecond = BinaryPrimitives.ReadUInt32LittleEndian(chunk[8..]);
                byteRate = ratePerSecond <= int.MaxValue ? (int)ratePerSecond : 0;
                blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(chunk[12..]);
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(chunk[14..]);
                if (format == 0xfffe)
                {
                    ReadOnlySpan<byte> pcmGuidTail = [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
                    if (chunk.Length < 40 || !chunk[26..40].SequenceEqual(pcmGuidTail))
                        throw new InvalidDataException("The WAV extensible subtype is unsupported.");
                    format = BinaryPrimitives.ReadUInt16LittleEndian(chunk[24..]);
                    ushort validBits = BinaryPrimitives.ReadUInt16LittleEndian(chunk[18..]);
                    if (validBits != 0 && validBits != bitsPerSample)
                        throw new InvalidDataException("The WAV valid-bit depth is unsupported.");
                }
                haveFormat = true;
            }
            else if (FourCc(wav, chunkOffset, "data"))
            {
                if (haveData) throw new InvalidDataException("The WAV has multiple data chunks.");
                data = chunk;
                haveData = true;
            }
            offset = chunkEnd + (chunkLength & 1);
        }

        int bytesPerSample = bitsPerSample / 8;
        bool supportedPcm = format == 1 && bitsPerSample is 8 or 16 or 24 or 32;
        bool supportedFloat = format == 3 && bitsPerSample is 32 or 64;
        if (!haveFormat || !haveData || channels != 1 || sampleRate != SampleRate || byteRate != SampleRate * blockAlign ||
            (!supportedPcm && !supportedFloat) || bitsPerSample % 8 != 0 || blockAlign != bytesPerSample ||
            data.Length % blockAlign != 0)
            throw new InvalidDataException("Audio must be mono 16 kHz PCM or IEEE float WAV.");
        int frames = data.Length / blockAlign;
        if (frames is < 1 or > MaximumFrames) throw new InvalidDataException("Audio must contain 1..480000 frames.");

        var samples = new float[frames];
        for (int i = 0, offsetInData = 0; i < frames; i++, offsetInData += bytesPerSample)
        {
            ReadOnlySpan<byte> sample = data.Slice(offsetInData, bytesPerSample);
            float value = format == 3 ? ReadFloat(sample) : ReadPcm(sample, bitsPerSample);
            if (!float.IsFinite(value)) throw new InvalidDataException("WAV samples must be finite.");
            samples[i] = value;
        }
        return samples;
    }

    private static float ReadPcm(ReadOnlySpan<byte> sample, int bits) => bits switch
    {
        8 => (sample[0] - 128) / 128f,
        16 => BinaryPrimitives.ReadInt16LittleEndian(sample) / 32768f,
        24 => ReadInt24(sample) / 8388608f,
        32 => BinaryPrimitives.ReadInt32LittleEndian(sample) / 2147483648f,
        _ => throw new InvalidDataException("The WAV PCM depth is unsupported.")
    };

    private static int ReadInt24(ReadOnlySpan<byte> sample)
    {
        int value = sample[0] | sample[1] << 8 | sample[2] << 16;
        return (value & 0x800000) != 0 ? value | unchecked((int)0xff000000) : value;
    }

    private static float ReadFloat(ReadOnlySpan<byte> sample) => sample.Length switch
    {
        4 => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(sample)),
        8 => (float)BitConverter.Int64BitsToDouble(BinaryPrimitives.ReadInt64LittleEndian(sample)),
        _ => throw new InvalidDataException("The WAV floating-point depth is unsupported.")
    };

    private static bool FourCc(ReadOnlySpan<byte> value, int offset, string code)
        => value.Length >= offset + 4 && value[offset] == code[0] && value[offset + 1] == code[1] &&
            value[offset + 2] == code[2] && value[offset + 3] == code[3];
}
