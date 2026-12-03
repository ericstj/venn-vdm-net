namespace VennNet;

/// <summary>Identifies the representation and ordered fields of vectors in an outcome store.</summary>
public sealed class VectorTag
{
    /// <summary>The pinned revision of the venn-1 text reader.</summary>
    public const string Venn1Revision = "f9972ac22e696a105c482202646979e33e4b5a1e";

    /// <summary>The standard venn-1 text classification representation.</summary>
    public static VectorTag Text { get; } = new("venn-1", Venn1Revision, "text-classification", 768);

    /// <summary>Create a tag for venn-1 or an experimental reader pinned to a commit.</summary>
    public VectorTag(string profile, string revision, string representation, int dimensions, params string[] fields)
    {
        ArgumentNullException.ThrowIfNull(fields);
        bool experimental = profile is not null && profile.StartsWith("experimental:", StringComparison.Ordinal);
        if (experimental)
        {
            if (profile!.Length is < 14 or > 128 || revision is null || revision.Length != 40 ||
                revision.Any(c => !(c is >= '0' and <= '9' or >= 'a' and <= 'f')))
                throw new ArgumentException("Experimental profiles require a name and a 40-character lowercase commit revision.");
        }
        else if (profile != "venn-1" || revision != Venn1Revision)
            throw new ArgumentException("Unknown profile or revision.");
        if (string.IsNullOrEmpty(representation) || representation.Length > 128 || dimensions is < 1 or > 16384 ||
            fields.Any(string.IsNullOrEmpty) || fields.Distinct(StringComparer.Ordinal).Count() != fields.Length)
            throw new ArgumentException("Invalid vector representation.");
        Profile = profile!;
        Revision = revision;
        Representation = representation;
        Dimensions = dimensions;
        Fields = Array.AsReadOnly((string[])fields.Clone());
    }

    /// <summary>The reader profile.</summary>
    public string Profile { get; }
    /// <summary>The reader revision.</summary>
    public string Revision { get; }
    /// <summary>The representation name.</summary>
    public string Representation { get; }
    /// <summary>The vector length.</summary>
    public int Dimensions { get; }
    /// <summary>The ordered vector fields.</summary>
    public IReadOnlyList<string> Fields { get; }

    internal bool Matches(VectorTag other) => Profile == other.Profile && Revision == other.Revision &&
        Representation == other.Representation && Dimensions == other.Dimensions && Fields.SequenceEqual(other.Fields);
}
