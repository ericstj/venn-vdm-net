namespace VennNet;

/// <summary>Paired Choice-logit diagnostics by stable option identity; this does not assert semantic equivalence.</summary>
public static class CounterfactualChoice
{
    /// <summary>Compare logits produced by the float32 Venn scorers without requiring caller-side widening.</summary>
    public static ChoiceLogitComparison Compare(IReadOnlyList<string> baseOptions, IReadOnlyList<float[]> baseLogits,
        IReadOnlyList<string> variantOptions, IReadOnlyList<float[]> variantLogits, double absoluteTolerance = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(baseLogits);
        ArgumentNullException.ThrowIfNull(variantLogits);
        static double[][] Widen(IReadOnlyList<float[]> rows)
            => rows.Select(row => row?.Select(value => (double)value).ToArray() ?? throw new ArgumentException("Logit rows cannot be null.")).ToArray();
        return Compare(baseOptions, Widen(baseLogits), variantOptions, Widen(variantLogits), absoluteTolerance);
    }

    /// <summary>Compare two score frames over corresponding states, including their trailing abstention logits.</summary>
    public static ChoiceLogitComparison Compare(IReadOnlyList<string> baseOptions, IReadOnlyList<double[]> baseLogits,
        IReadOnlyList<string> variantOptions, IReadOnlyList<double[]> variantLogits, double absoluteTolerance = 1e-6)
    {
        Validate(baseOptions, baseLogits, nameof(baseOptions));
        Validate(variantOptions, variantLogits, nameof(variantOptions));
        if (!double.IsFinite(absoluteTolerance) || absoluteTolerance < 0)
            throw new ArgumentOutOfRangeException(nameof(absoluteTolerance));
        if (baseLogits.Count != variantLogits.Count)
            throw new ArgumentException("Both frames must have corresponding state rows.", nameof(variantLogits));

        string[] baseNames = [.. baseOptions, "none"];
        string[] variantNames = [.. variantOptions, "none"];
        var basePositions = baseNames.Select((name, index) => (name, index))
            .ToDictionary(item => item.name, item => item.index, StringComparer.Ordinal);
        var variantPositions = variantNames.Select((name, index) => (name, index))
            .ToDictionary(item => item.name, item => item.index, StringComparer.Ordinal);
        string[] common = baseNames.Where(variantPositions.ContainsKey).ToArray();
        var rows = new ChoiceLogitRowComparison[baseLogits.Count];
        for (int row = 0; row < rows.Length; row++)
        {
            double[] before = baseLogits[row], after = variantLogits[row];
            (string choice, string[] ties) left = Winner(baseNames, before, absoluteTolerance);
            (string choice, string[] ties) right = Winner(variantNames, after, absoluteTolerance);
            double maximumDelta = 0;
            foreach (string name in common)
            {
                double delta = Math.Abs(before[basePositions[name]] - after[variantPositions[name]]);
                if (!double.IsFinite(delta))
                    throw new ArgumentException("Shared logit deltas cannot be represented as finite float64 values.");
                maximumDelta = Math.Max(maximumDelta, delta);
            }
            rows[row] = new ChoiceLogitRowComparison(left.choice, right.choice, left.choice != right.choice,
                (left.choice == "none") != (right.choice == "none"), left.ties, right.ties, maximumDelta,
                common.All(name => Math.Abs(before[basePositions[name]] - after[variantPositions[name]]) <= absoluteTolerance));
        }

        var beforeSet = new HashSet<string>(baseOptions, StringComparer.Ordinal);
        var afterSet = new HashSet<string>(variantOptions, StringComparer.Ordinal);
        return new ChoiceLogitComparison(beforeSet.SetEquals(afterSet), variantOptions.Where(name => !beforeSet.Contains(name)).ToArray(),
            baseOptions.Where(name => !afterSet.Contains(name)).ToArray(), common, rows);
    }

    private static void Validate(IReadOnlyList<string> options, IReadOnlyList<double[]> logits, string parameter)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(logits);
        if (options.Count == 0 || options.Any(option => string.IsNullOrEmpty(option) || option == "none") ||
            options.Distinct(StringComparer.Ordinal).Count() != options.Count)
            throw new ArgumentException("Options must be unique nonempty identities other than 'none'.", parameter);
        if (logits.Count == 0)
            throw new ArgumentException("Logits need at least one state row.", parameter);
        for (int row = 0; row < logits.Count; row++)
        {
            double[] values = logits[row] ?? throw new ArgumentException("Logit rows cannot be null.", parameter);
            if (values.Length != options.Count + 1 || values.Any(value => !double.IsFinite(value)))
                throw new ArgumentException("Logits must be finite rows of options plus one abstention column.", parameter);
        }
    }

    private static (string Choice, string[] Ties) Winner(string[] names, double[] logits, double tolerance)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        double maximum = logits[best];
        string[] ties = names.Where((_, index) => maximum - logits[index] <= tolerance).ToArray();
        return (names[best], ties);
    }
}

/// <summary>Per-row paired Choice-logit comparison.</summary>
public sealed record ChoiceLogitRowComparison(string BaseChoice, string VariantChoice, bool ChoiceChanged,
    bool AbstentionChanged, IReadOnlyList<string> BaseTies, IReadOnlyList<string> VariantTies,
    double MaxSharedLogitDelta, bool SharedScoresUnchanged);

/// <summary>Counterfactual comparison summary, with candidate differences and per-row score diagnostics.</summary>
public sealed record ChoiceLogitComparison(bool SameOptionSet, IReadOnlyList<string> Added, IReadOnlyList<string> Removed,
    IReadOnlyList<string> ComparedOptions, IReadOnlyList<ChoiceLogitRowComparison> Rows);
