using System.Security.Cryptography;
using System.Text;
using VennNet;
using Xunit;

namespace VennNetTests;

public class NumpyRandomTests
{
    [Theory]
    [InlineData(0UL, 85, new[] { 50, 21, 1, 6, 25, 3, 40 }, new[] { 16, 12, 10, 9, 9, 15, 4, 13, 11 }, new[] { 6, 4, 2, 5, 1, 3, 7, 0 }, 0.8631789223498866)]
    [InlineData(7UL, 94, new[] { 64, 19, 72, 47, 70, 54, 49 }, new[] { 8, 13, 2, 13, 2, 7, 13, 5, 5 }, new[] { 6, 3, 4, 5, 1, 7, 0, 2 }, 0.9955002834343927)]
    [InlineData(1099511627781UL, 1, new[] { 35, 83, 12, 75, 48, 30, 0 }, new[] { 2, 0, 2, 12, 9, 2, 9, 7, 2 }, new[] { 1, 0, 5, 7, 3, 6, 4, 2 }, 0.0697455444775067)]
    public void MixedSamplingMatchesNumpy(ulong seed, int scalar, int[] choice, int[] integers, int[] permutation, double next)
    {
        var random = new NumpyRandom(seed);
        Assert.Equal(0, random.NextInt32(1));
        Assert.Equal(scalar, random.NextInt32(100));
        Assert.Equal(choice, random.Choice(85, 7));
        Assert.Equal(integers, Enumerable.Range(0, 9).Select(_ => random.NextInt32(17)).ToArray());
        Assert.Equal(permutation, random.Permutation(8));
        Assert.Equal(next, random.NextDouble());
    }

    [Theory]
    [InlineData(20, 20, "863e5a2d578b6ea96a620ce6f12b49fc988df3e0edc955d6054328136be7e7cd", 0.6316643991220648)]
    [InlineData(10000, 300, "2630c989fcecfde8d2fa718b1bd22d849159eff9175bce0b3d3c7f0344df0cea", 0.778996354578129)]
    [InlineData(10001, 200, "6132d26ff995efb8abc11b9fc21ed8c007e012df07d67a76f18dacaf1a27a0de", 0.7774048382411776)]
    [InlineData(10001, 201, "ac45175d35acf72e4eabd70e581fcc451fbab4920eabf5ba68ca92ebe3703bff", 0.6997071338107496)]
    public void ChoiceMatchesNumpyAcrossAlgorithms(int population, int count, string hash, double next)
    {
        var random = new NumpyRandom(42);
        int[] values = random.Choice(population, count);
        string actualHash = Convert.ToHexStringLower(SHA256.HashData(Encoding.ASCII.GetBytes(string.Join(',', values))));
        Assert.Equal(hash, actualHash);
        Assert.Equal(count, values.Distinct().Count());
        Assert.Equal(next, random.NextDouble());
    }

    [Fact]
    public void IntegerRejectionMatchesNumpy()
    {
        var random = new NumpyRandom(42);
        int[] actual = Enumerable.Range(0, 15).Select(_ => random.NextInt32(1073741825)).ToArray();
        Assert.Equal(new[] { 702840816, 471242136, 464946569, 921912497, 92283427, 216326266, 101122157, 565302499, 790008092, 817267532, 770385360, 844030121, 551072837, 137560965, 901672796 }, actual);
        Assert.Equal(0.37079802423258124, random.NextDouble());
    }

    [Fact]
    public void EmptyAndSingletonChoicesDoNotConsumeRandomValues()
    {
        var random = new NumpyRandom(42);
        Assert.Empty(random.Choice(0, 0));
        Assert.Empty(random.Choice(20, 0));
        Assert.Equal(new[] { 0 }, random.Choice(1, 1));
        Assert.Equal(0.7739560485559633, random.NextDouble());
        Assert.Throws<ArgumentOutOfRangeException>(() => random.Choice(2, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => random.NextInt32(0));
    }
}
