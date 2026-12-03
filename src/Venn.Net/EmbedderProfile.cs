namespace VennNet;

/// <summary>A pinned embedding reader, including its dimension and prompt protocol.</summary>
public sealed class EmbedderProfile
{
    /// <summary>The standard published Venn reader profile.</summary>
    public static EmbedderProfile Venn1 { get; } = new("venn-1", "google/embeddinggemma-2",
        VectorTag.Venn1Revision, VennModel.Dimensions, "Classification");

    /// <summary>Repository containing the published universal head.</summary>
    public const string HeadRepositoryId = "markrussinovich/venn-1";
    /// <summary>Immutable head repository revision.</summary>
    public const string HeadRevision = "e618a6919e5a15c6ced46c9874424363c2955283";
    /// <summary>SHA-256 of the published universal head weights.</summary>
    public const string HeadSha256 = "03c62c7fbc5f5d6b49e171084c9b64291a1201b4cf967b5abbc9ebcfa3137aa9";
    /// <summary>SHA-256 of the published head configuration.</summary>
    public const string HeadConfigSha256 = "537db9925208d18fd6ae1ff13ab417315e2f0313646a48ddc3010200b103cf95";

    /// <summary>Create an immutable reader profile.</summary>
    public EmbedderProfile(string id, string reader, string revision, int dimensions, string prompt)
    {
        if (string.IsNullOrEmpty(id) || string.IsNullOrEmpty(reader) || string.IsNullOrEmpty(revision) ||
            dimensions is < 1 or > 16_384 || string.IsNullOrEmpty(prompt))
            throw new ArgumentException("Invalid embedding profile.");
        Id = id;
        Reader = reader;
        Revision = revision;
        Dimensions = dimensions;
        Prompt = prompt;
    }

    /// <summary>Profile identifier.</summary>
    public string Id { get; }
    /// <summary>Reader or model identifier.</summary>
    public string Reader { get; }
    /// <summary>Immutable reader revision.</summary>
    public string Revision { get; }
    /// <summary>Vector dimensionality.</summary>
    public int Dimensions { get; }
    /// <summary>Prompt protocol used to create its vectors.</summary>
    public string Prompt { get; }

    /// <summary>Require an exact profile ID and reader revision match; profiles are not vector alignments.</summary>
    public void Check(string profile, string revision)
    {
        if (!string.Equals(profile, Id, StringComparison.Ordinal) || !string.Equals(revision, Revision, StringComparison.Ordinal))
            throw new ArgumentException("Profile mismatch: re-embed and re-register; profiles are not alignments.");
    }
}
