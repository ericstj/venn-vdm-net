using VennNet;

if (args.Length != 0 && args.Length != 2)
{
    Console.Error.WriteLine("Usage: Venn.Net.Quickstart [<venn-1-directory> <embeddinggemma-directory>]");
    return 1;
}

var store = new OutcomeStore(VectorTag.Text);
store.Add("account", "acct-101", Vector(1, 0.02f), 0.9);
store.Add("account", "acct-102", Vector(1, -0.01f), 0.8);
store.Add("account", "acct-103", Vector(1.02f, 0.03f), 1.0);
store.Add("billing", "bill-201", Vector(1, 0.05f), 0.4);
store.Add("billing", "bill-202", Vector(0.98f, -0.02f), 0.5);
store.Add("billing", "bill-203", Vector(1.01f, -0.04f), 0.3);
OutcomeResult result = store.Decide(Vector(1, 0), VectorTag.Text, ["account", "billing"], k: 3);
Console.WriteLine($"Outcome decision: {result.Answer}");
foreach ((string option, OutcomeStatistics stats) in result.Options)
    Console.WriteLine($"  {option}: mean={stats.Mean:F2}, cases={stats.Count}, evidence={string.Join(", ", stats.EvidenceIds)}");

if (args.Length == 2)
{
    using var reader = EmbeddingGemmaReader.Load(args[1]);
    var service = new VennTextService(VennModel.Load(args[0]), reader);
    DecisionResult choice = await service.ChoiceAsync("I cannot sign in after changing my password.",
        "Which team should handle this customer support request?",
        [new("account", "Login, account access, and password issues"), new("billing", "Payments, invoices, and refunds")]);
    Console.WriteLine($"Text decision: {choice.Answer} (uncalibrated)");
    foreach ((string label, double probability) in choice.Probabilities)
        Console.WriteLine($"  {label}: {probability:P1}");
}
else Console.WriteLine("Pass both model directories to also run a text decision.");
return 0;

static float[] Vector(float first, float second)
{
    var result = new float[VennModel.Dimensions];
    result[0] = first;
    result[1] = second;
    return result;
}
