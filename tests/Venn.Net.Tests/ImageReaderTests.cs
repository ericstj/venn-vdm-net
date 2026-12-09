using System.Text.Json;
using StbImageNext;
using StbImageNext.Encoders;
using VennNet;
using VennNet.Server;
using Xunit;

namespace VennNetTests;

public class ImageReaderTests
{
    [Fact]
    public void DecodesEncodedRgbImagesWithinPixelLimit()
    {
        byte[] rgb = Image(3, 3);
        byte[] bitmap = BmpEncoder.EncodeToByteArray(rgb, 3, 3, ColorComponents.RedGreenBlue);

        (byte[] decoded, int height, int width) = EmbeddingGemmaImageReader.DecodeRgbImage(bitmap);

        Assert.Equal(3, width);
        Assert.Equal(3, height);
        Assert.Equal(rgb, decoded);
        Assert.Throws<InvalidDataException>(() => EmbeddingGemmaImageReader.DecodeRgbImage([1, 2, 3]));
    }

    [Fact]
    public void PreprocessingMatchesCudaResize()
    {
        foreach (JsonElement row in Oracle().EnumerateArray())
        {
            int height = row.GetProperty("height").GetInt32(), width = row.GetProperty("width").GetInt32();
            string representation = row.GetProperty("representation").GetString()!;
            int right = representation == "image-thirds-70" ? width / 3 : width;
            ImagePatches patches = ImagePreprocessor.Prepare(Image(height, width), height, width, 0, right,
                representation == "image-280" ? 280 : 70);
            int targetWidth = row.GetProperty("resized_width").GetInt32();
            int targetHeight = row.GetProperty("resized_height").GetInt32();
            int gridWidth = targetWidth / 16;
            Assert.Equal(targetHeight / 16 * gridWidth / 9, patches.SoftTokens);
            foreach (JsonElement sample in row.GetProperty("pixel_samples").EnumerateArray())
            {
                int index = sample[0].GetInt32(), expected = sample[1].GetInt32();
                int c = index % 3, x = index / 3 % targetWidth, y = index / (3 * targetWidth);
                int patch = (y / 16 * gridWidth + x / 16) * 768 + (y % 16 * 16 + x % 16) * 3 + c;
                float actual = patches.Pixels[patch] * 255;
                Assert.True(Math.Abs(actual - expected) <= 1.01, $"{representation} {height}x{width}: pixel {index}, expected {expected}, got {actual}");
            }
            int realPatches = patches.SoftTokens * 9;
            if (realPatches < patches.MaxPatches) Assert.Equal(-1, patches.Positions[realPatches * 2]);
        }
    }

    [SkippableFact]
    public void ImageVectorsMatchCudaReference()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path) || !File.Exists(Path.Combine(path, "onnx", "vision_encoder.onnx_data")),
            "Set VENN_READER_MODEL_DIR to the ONNX model including vision weights.");
        using var reader = EmbeddingGemmaImageReader.Load(path!);
        foreach (JsonElement row in Oracle().EnumerateArray())
        {
            int height = row.GetProperty("height").GetInt32(), width = row.GetProperty("width").GetInt32();
            string name = row.GetProperty("representation").GetString()!;
            ImageRepresentation representation = name switch
            {
                "image-70" => ImageRepresentation.Image70,
                "image-280" => ImageRepresentation.Image280,
                _ => ImageRepresentation.Thirds70,
            };
            float[] vector = reader.EncodeFrames(Image(height, width), 1, height, width, representation)[0];
            float[] expected = row.GetProperty("vector").EnumerateArray().Select(value => value.GetSingle()).ToArray();
            Assert.Equal(expected.Length, vector.Length);
            Assert.Equal(name, EmbeddingGemmaImageReader.Tag(representation).Representation);
            double dot = 0;
            for (int i = 0; i < vector.Length; i++)
            {
                dot += (double)vector[i] * expected[i];
                Assert.True(Math.Abs(vector[i] - expected[i]) < 0.004, $"{name} {height}x{width}: element {i}");
            }
            Assert.True(dot > 0.9998, $"{name} {height}x{width}: cosine {dot}");
        }
        byte[] image = Image(3, 3);
        byte[] other = image.Select(value => (byte)(255 - value)).ToArray();
        byte[] inputs = [.. image, .. other];
        float[][] batch = reader.EncodeFrames(inputs, 2, 3, 3, ImageRepresentation.Image70);
        Assert.Equal(reader.EncodeFrames(image, 1, 3, 3, ImageRepresentation.Image70)[0], batch[0]);
        Assert.Equal(reader.EncodeFrames(other, 1, 3, 3, ImageRepresentation.Image70)[0], batch[1]);
        Assert.NotEqual(batch[0], batch[1]);
        VectorTag tag = EmbeddingGemmaImageReader.Tag(ImageRepresentation.Image70);
        var store = new OutcomeStore(tag);
        store.Add("route-a", "a", batch[0], 1);
        store.Add("route-b", "b", batch[1], 0);
        Assert.Equal("route-a", new OutcomeAdapterService(store).Decide(batch[0], tag, ["route-a", "route-b"]).Answer);
        Assert.Throws<ArgumentException>(() => reader.EncodeFrames(image, 0, 3, 3));
        Assert.Throws<ArgumentException>(() => reader.EncodeFrames(image, 129, 3, 3));
        Assert.Throws<ArgumentException>(() => reader.EncodeFrames(image, 1, 2, 3));
        Assert.Throws<ArgumentException>(() => reader.EncodeFrames(image, 2, 3, 3));
        Assert.Throws<ArgumentException>(() => reader.EncodeFrames(Array.Empty<byte>(), 1, 2001, 2000));
        Assert.Throws<ArgumentException>(() => reader.EncodeFrames(Array.Empty<byte>(), 6, 2000, 2000));
        Assert.Throws<ArgumentOutOfRangeException>(() => reader.EncodeFrames(image, 1, 3, 3, (ImageRepresentation)99));
    }

    [SkippableFact]
    public void ServerDefaultImageMatchesPinnedPyTorch()
    {
        string? path = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR");
        Skip.If(string.IsNullOrEmpty(path) || !File.Exists(Path.Combine(path, "onnx", "vision_encoder.onnx_data")),
            "Set VENN_READER_MODEL_DIR to the ONNX model including vision weights.");
        using JsonDocument oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "pytorch_reader_oracle.json")));
        using var readers = new VennServerReaders(path!);
        byte[] bmp = BmpEncoder.EncodeToByteArray(Image(48, 96), 96, 48, ColorComponents.RedGreenBlue);
        float[] vector = readers.EncodeImages([bmp], CancellationToken.None)[0];
        ReaderParityAssertions.Matches(oracle.RootElement.GetProperty("image").GetProperty("vector"), vector,
            0.999, 0.008, "image-default");
        Assert.Equal("image-default", EmbeddingGemmaImageReader.DefaultTag.Representation);
    }

    private static JsonElement Oracle()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "image_reader_oracle.json")));
        return document.RootElement.Clone();
    }

    private static byte[] Image(int height, int width)
    {
        var image = new byte[height * width * 3];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int c = 0; c < 3; c++)
                    image[(y * width + x) * 3 + c] = (byte)((x * 37 + y * 17 + c * 53 + x * y % 251) % 256);
        return image;
    }
}
