using BenchmarkDotNet.Attributes;

namespace VennNet.Benchmarks;

[MemoryDiagnoser]
public class HeadBenchmarks
{
    private PreparedQuestion _question = null!;
    private float[][] _states = null!;
    private float[] _flatStates = null!, _logits = null!;

    [Params(1, 64, 10_000)]
    public int Count { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        VennModel model = VennModel.Load(Paths.Model!);
        float[][] vectors = Synthetic.Matrix(1, 4, VennModel.Dimensions);
        _question = model.Prepare(vectors[0], [new("account", vectors[1]), new("billing", vectors[2]), new("support", vectors[3])]);
        _states = Synthetic.Matrix(2, Count, VennModel.Dimensions);
        _flatStates = _states.SelectMany(state => state).ToArray();
        _logits = new float[Count * (_question.Labels.Count + 1)];
    }

    [Benchmark]
    public float LogitsLoop()
    {
        float sum = 0;
        foreach (float[] state in _states) sum += _question.Logits(state)[^1];
        return sum;
    }

    [Benchmark]
    public int ChoiceLoop()
    {
        int sum = 0;
        foreach (float[] state in _states) sum += _question.Choice(state).Answer.Length;
        return sum;
    }

    [Benchmark]
    public float LogitsBatch()
    {
        _question.Logits(_flatStates, _logits);
        return _logits[^1];
    }

    [Benchmark]
    public int ChoiceBatch()
    {
        int sum = 0;
        foreach (DecisionResult result in _question.Choice(_states)) sum += result.Answer.Length;
        return sum;
    }
}

[MemoryDiagnoser]
public class ReaderBenchmarks
{
    private EmbeddingGemmaReader _reader = null!;
    private string[] _texts = null!;

    [GlobalSetup]
    public void Setup()
    {
        _reader = EmbeddingGemmaReader.Load(Paths.Reader!);
        _texts = Synthetic.Texts(32);
    }

    [GlobalCleanup]
    public void Cleanup() => _reader.Dispose();

    [Benchmark]
    public float[] EncodeShort() => _reader.Encode("I cannot sign in");

    [Benchmark]
    public int Encode32Loop()
    {
        int count = 0;
        foreach (string text in _texts) count += _reader.Encode(text).Length;
        return count;
    }

    [Benchmark]
    public int EncodeBatch32() => _reader.EncodeBatch(_texts).Length;
}

public class TrainingBenchmarks
{
    private float[][] _linearStates = null!, _bilinearStates = null!;
    private int[] _linearLabels = null!, _bilinearLabels = null!;
    private VennOption[] _linearOptions = null!;
    private string[] _bilinearLabelNames = null!;

    [GlobalSetup]
    public void Setup()
    {
        (_linearStates, _linearLabels) = Synthetic.Clusters(10, 2000, 8, VennModel.Dimensions);
        _linearOptions = Synthetic.Matrix(12, 8, VennModel.Dimensions).Select((v, i) => new VennOption($"o{i}", v)).ToArray();
        (_bilinearStates, _bilinearLabels) = Synthetic.Clusters(20, 20_000, 8, VennModel.Dimensions);
        _bilinearLabelNames = Enumerable.Range(0, 8).Select(i => $"o{i}").ToArray();
    }

    /// <summary>2,000 x 768 rows, 8 classes, C = 1.</summary>
    [Benchmark]
    public int LinearFit() => LinearChoiceHead.Fit(_linearStates, _linearLabels, _linearOptions, c: 1).Iterations;

    /// <summary>20,000 x 768 rows, 8 one-hot options, rank 16, 5 epochs of 4,096-row batches.</summary>
    [Benchmark]
    public double BilinearFit() => BilinearOutcomeHead.Fit(_bilinearStates, _bilinearLabels, _bilinearLabelNames,
        rank: 16, epochs: 5, batchSize: 4096).TrainingLosses[^1];
}

public class ResidualBenchmarks
{
    private VennModel _model = null!;
    private float[] _question = null!;
    private VennOption[] _options = null!;
    private FamilyExample[] _examples = null!;
    private ResidualChoiceFamily _family = null!;
    private float[][] _states = null!;

    [GlobalSetup]
    public void Setup()
    {
        _model = VennModel.Load(Paths.Model!);
        _question = Synthetic.Matrix(30, 1, VennModel.Dimensions)[0];
        _options = Synthetic.Matrix(31, 8, VennModel.Dimensions).Select((v, i) => new VennOption($"o{i}", v)).ToArray();
        (float[][] states, int[] labels) = Synthetic.Clusters(32, 512, 8, VennModel.Dimensions);
        _examples = states.Select((state, i) => new FamilyExample($"o{labels[i]}", state)).ToArray();
        _family = ResidualChoiceFamily.Fit(_model, "bench", _question, _options, _examples, Settings);
        _states = states[..256];
    }

    private static ResidualFamilyOptions Settings => new() { Folds = 2, MaxEpochs = 4 };

    /// <summary>512 rows, 8 options, rank 16, 2 folds x 3 weight decays plus refit, 4 epochs.</summary>
    [Benchmark]
    public int ResidualFit() => ResidualChoiceFamily.Fit(_model, "bench", _question, _options, _examples, Settings).Labels.Count;

    /// <summary>256 single-vector decisions over all 8 labels.</summary>
    [Benchmark]
    public int ResidualDecideBatch() => _family.Decide(_states).Length;
}

[MemoryDiagnoser]
public class OutcomeBenchmarks
{
    private static readonly VectorTag Tag = new("experimental:bench", new string('a', 40), "bench", VennModel.Dimensions);
    private static readonly string[] Options = ["a", "b", "c", "d"];
    private OutcomeStore _store = null!;
    private float[] _query = null!;

    [Params(10_000, 100_000)]
    public int Cases { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        _store = new OutcomeStore(Tag);
        float[][] vectors = Synthetic.Matrix(40, Cases, VennModel.Dimensions);
        for (int i = 0; i < Cases; i++)
            _store.Add(Options[i % Options.Length], $"case-{i}", vectors[i], Synthetic.Uniform(41, (uint)i));
        _query = Synthetic.Matrix(42, 1, VennModel.Dimensions)[0];
    }

    /// <summary>One query, 4 options, k = 11 over all stored cases.</summary>
    [Benchmark]
    public string Decide() => _store.Decide(_query, Tag, Options, k: 11, random: new Random(0)).Answer;
}

[MemoryDiagnoser]
public class GeometricBenchmarks
{
    private float[][] _references = null!, _members = null!;
    private string[] _labels = null!, _ids = null!;
    private float[] _query = null!;

    [GlobalSetup]
    public void Setup()
    {
        _references = Synthetic.Matrix(50, 10_000, VennModel.Dimensions);
        _labels = Enumerable.Range(0, _references.Length).Select(i => $"label-{i % 20}").ToArray();
        _ids = Enumerable.Range(0, _references.Length).Select(i => $"ref-{i}").ToArray();
        _query = Synthetic.Matrix(51, 1, VennModel.Dimensions)[0];
        _members = Synthetic.Matrix(52, 1000, VennModel.Dimensions);
    }

    /// <summary>10,000 references with 20 labels, k = 5.</summary>
    [Benchmark]
    public string NearestReference() => GeometricDecisions.NearestReference(_query, _references, _labels, _ids).Answer;

    /// <summary>1,000 members.</summary>
    [Benchmark]
    public bool SetMembership() => GeometricDecisions.SetMembership(_query, _members).IsMember;

    /// <summary>1,000 rows, k = 5.</summary>
    [Benchmark]
    public int KnnOutliers() => GeometricDecisions.KnnOutliers(_members, count: 5).Indices[0];
}
