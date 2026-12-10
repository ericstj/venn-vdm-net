using System.Text.Json;
using Xunit;

namespace VennNetTests;

internal static class ReaderParityAssertions
{
    internal static void Matches(JsonElement expected, float[] actual, double minimumCosine, double maximumAbsoluteError, string label)
    {
        Assert.Equal(expected.GetArrayLength(), actual.Length);
        double dot = 0, expectedSquared = 0, actualSquared = 0, maximumError = 0;
        int index = 0;
        foreach (JsonElement item in expected.EnumerateArray())
        {
            double expectedValue = item.GetDouble(), actualValue = actual[index++];
            dot += expectedValue * actualValue;
            expectedSquared += expectedValue * expectedValue;
            actualSquared += actualValue * actualValue;
            maximumError = Math.Max(maximumError, Math.Abs(expectedValue - actualValue));
        }
        double cosine = dot / Math.Sqrt(expectedSquared * actualSquared);
        Assert.True(cosine >= minimumCosine, $"{label}: cosine {cosine:G9} is below {minimumCosine:G9}");
        Assert.True(maximumError <= maximumAbsoluteError,
            $"{label}: max absolute error {maximumError:G7} exceeds {maximumAbsoluteError:G7}");
    }
}
