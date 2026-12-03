using VennNet;
using Xunit;

namespace VennNetTests;

public class GeometricDecisionTests
{
    [Fact]
    public void NearestReferenceUsesPerLabelMaximumAndCalibratedMargin()
    {
        NearestReferenceResult result = GeometricDecisions.NearestReference([1, 0],
            [[1, 0], [0.8f, 0.6f], [0.7f, 0.71414286f]],
            ["account", "billing", "account"], ["a1", "b1", "a2"], temperature: 1, k: 2);
        Assert.Equal("account", result.Answer);
        Assert.Equal("account", result.PredictedLabel);
        AssertClose(1 - 0.8, result.Margin);
        AssertClose(1 / (1 + Math.Exp(-0.2)), result.Probability);
        Assert.Equal(new[] { "a1", "b1" }, result.EvidenceIds);
        Assert.Equal("none", GeometricDecisions.NearestReference([1, 0],
            [[1, 0], [0.8f, 0.6f]], ["account", "billing"], ["a", "b"], temperature: 1, threshold: 0.6).Answer);
    }

    [Fact]
    public void SetMembershipUsesLinearNinetyFifthPercentile()
    {
        float[][] members = [[1, 0], [0.99f, 0.1f], [0.98f, -0.1f], [0.97f, 0.2f]];
        SetMembershipResult inside = GeometricDecisions.SetMembership([1, 0], members);
        SetMembershipResult outside = GeometricDecisions.SetMembership([-1, 0], members);
        Assert.True(inside.IsMember);
        Assert.False(outside.IsMember);
        Assert.Equal(3, inside.Neighbors);
        Assert.True(inside.Distance <= inside.ReferenceCutoff);
        Assert.True(outside.Distance > outside.ReferenceCutoff);
    }

    [Fact]
    public void CentroidAndKnnOutliersReturnMostIsolatedRows()
    {
        float[][] vectors = [[1, 0], [1, 0.1f], [1, -0.1f], [-1, 0]];
        OddOneOutResult centroid = GeometricDecisions.CentroidOutliers(vectors);
        Assert.Equal(3, centroid.Indices[0]);
        Assert.Equal(vectors.Length, centroid.Probabilities.Count);
        AssertClose(1, centroid.Probabilities.Sum());
        KnnOutlierResult knn = GeometricDecisions.KnnOutliers(vectors, count: 1, k: 1);
        Assert.Equal(new[] { 3 }, knn.Indices);
        Assert.Throws<ArgumentOutOfRangeException>(() => GeometricDecisions.KnnOutliers(vectors, k: vectors.Length));
    }

    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(expected - actual) < 1e-6, $"Expected {expected}, got {actual}");
}
