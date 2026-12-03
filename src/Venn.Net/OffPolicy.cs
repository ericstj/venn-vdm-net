namespace VennNet;

/// <summary>Logged-action importance-sampling diagnostics; estimates depend on exchangeability and overlap assumptions.</summary>
public static class OffPolicy
{
    /// <summary>
    /// Estimate IPS, self-normalized IPS, and effective sample size for logged actions. Probability values must describe
    /// each observed action under the behavior and target policies respectively.
    /// </summary>
    public static LoggedPolicyEstimate EstimateLoggedPolicy(IReadOnlyList<double> rewards,
        IReadOnlyList<double> loggingProbabilities, IReadOnlyList<double> targetProbabilities)
    {
        ValidateColumn(rewards, nameof(rewards));
        ValidateColumn(loggingProbabilities, nameof(loggingProbabilities));
        ValidateColumn(targetProbabilities, nameof(targetProbabilities));
        int count = rewards.Count;
        if (loggingProbabilities.Count != count || targetProbabilities.Count != count)
            throw new ArgumentException("Inputs must have one record per logged action.");

        var weights = new double[count];
        double minimumLoggingProbability = 1;
        double maximumWeight = 0;
        for (int i = 0; i < count; i++)
        {
            double logging = loggingProbabilities[i], target = targetProbabilities[i];
            if (!(logging > 0 && logging <= 1) || !(target >= 0 && target <= 1))
                throw new ArgumentException("Action propensities must be valid probabilities; logged ones must be positive.");
            weights[i] = target / logging;
            if (!double.IsFinite(weights[i]))
                throw new ArgumentException("Nonfinite importance weights; logging support is too small.");
            maximumWeight = Math.Max(maximumWeight, weights[i]);
            minimumLoggingProbability = Math.Min(minimumLoggingProbability, logging);
        }
        if (maximumWeight <= 0) throw new ArgumentException("No logged actions have target support; estimate is undefined.");

        double scaledTotal = 0, scaledSquares = 0;
        int nonzeroWeights = 0;
        for (int i = 0; i < count; i++)
        {
            double scaled = weights[i] / maximumWeight;
            scaledTotal += scaled;
            scaledSquares += scaled * scaled;
            if (weights[i] != 0) nonzeroWeights++;
        }

        double ips = RewardMean(rewards, weights, count, 0);
        (double maximumMantissa, int maximumExponent) = Frexp(maximumWeight);
        double snips = RewardMean(rewards, weights, maximumMantissa * scaledTotal, maximumExponent);
        double observedMean = 0;
        for (int i = 0; i < count; i++) observedMean += rewards[i] / count;
        return new LoggedPolicyEstimate(count, ips, snips, Math.Pow(scaledTotal / Math.Sqrt(scaledSquares), 2),
            nonzeroWeights, maximumWeight, minimumLoggingProbability, observedMean);
    }

    private static double RewardMean(IReadOnlyList<double> rewards, IReadOnlyList<double> weights,
        double denominator, int denominatorExponent)
    {
        int count = rewards.Count;
        var products = new double[count];
        var exponents = new int[count];
        int peak = int.MinValue;
        bool positive = false, negative = false;
        for (int i = 0; i < count; i++)
        {
            (double weightMantissa, int weightExponent) = Frexp(weights[i]);
            (double rewardMantissa, int rewardExponent) = Frexp(rewards[i]);
            products[i] = weightMantissa * rewardMantissa;
            if (products[i] == 0) continue;
            exponents[i] = weightExponent + rewardExponent - denominatorExponent;
            peak = Math.Max(peak, exponents[i]);
            positive |= products[i] > 0;
            negative |= products[i] < 0;
        }
        if (peak == int.MinValue) return 0;

        var terms = new double[count];
        bool underflowed = false;
        for (int i = 0; i < count; i++)
        {
            if (products[i] == 0) continue;
            terms[i] = Math.ScaleB(products[i] / denominator, exponents[i] - peak);
            underflowed |= terms[i] == 0;
        }
        if (underflowed && positive && negative)
            throw new ArgumentException("Importance-weighted reward dynamic range is too large for signed cancellation.");
        double sum = AccurateSum(terms);
        double value = Math.ScaleB(sum, peak);
        if (!double.IsFinite(value) || (value == 0 && sum != 0))
            throw new ArgumentException("Importance-weighted rewards overflowed or cannot be represented.");
        return value;
    }

    private static double RewardMean(IReadOnlyList<double> rewards, IReadOnlyList<double> weights, int denominator,
        int denominatorExponent) => RewardMean(rewards, weights, (double)denominator, denominatorExponent);

    private static (double Mantissa, int Exponent) Frexp(double value)
    {
        if (value == 0) return (0, 0);
        int exponent = Math.ILogB(Math.Abs(value)) + 1;
        return (Math.ScaleB(value, -exponent), exponent);
    }

    private static double AccurateSum(ReadOnlySpan<double> values)
    {
        double sum = 0, correction = 0;
        foreach (double value in values)
        {
            double next = sum + value;
            correction += Math.Abs(sum) >= Math.Abs(value) ? (sum - next) + value : (value - next) + sum;
            sum = next;
        }
        return sum + correction;
    }

    private static void ValidateColumn(IReadOnlyList<double> values, string name)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (values.Count == 0) throw new ArgumentException($"{name} must be a nonempty finite vector.", name);
        for (int i = 0; i < values.Count; i++)
            if (!double.IsFinite(values[i])) throw new ArgumentException($"{name} must be a nonempty finite vector.", name);
    }
}

/// <summary>IPS and self-normalized IPS reward estimates with their importance-weight diagnostics.</summary>
public sealed record LoggedPolicyEstimate(int N, double Ips, double Snips, double EffectiveSampleSize,
    int NonzeroWeightRows, double MaxWeight, double MinLoggingProbability, double ObservedRewardMean);
