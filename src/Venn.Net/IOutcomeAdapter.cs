namespace VennNet;

/// <summary>Searches application-owned outcome cases for each option and query.</summary>
public interface IOutcomeAdapter
{
    /// <summary>The representation stored by the adapter.</summary>
    VectorTag Tag { get; }

    /// <summary>Describes when completed writes become visible to searches.</summary>
    string ReadAfterWrite { get; }

    /// <summary>Describes the distance values returned by searches.</summary>
    string Distance { get; }

    /// <summary>Return up to <paramref name="k"/> nearest eligible cases per option and query.</summary>
    /// <remarks>Apply option and equality filters before nearest-neighbor selection. Return one row per query
    /// for every requested option, including empty rows. Reject exact matching if it is unsupported.</remarks>
    IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<OutcomeEvidence>>> Search(
        IReadOnlyList<float[]> queries, IReadOnlyList<string> options, int k,
        IReadOnlyDictionary<string, object?>? filters = null, bool exactMatch = false);
}

/// <summary>A stored case returned by an outcome adapter search.</summary>
public sealed record OutcomeEvidence(string Id, double Outcome, double Distance);
