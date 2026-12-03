using VennNet;
using VennNet.Server;

string modelDirectory = Environment.GetEnvironmentVariable("VENN_MODEL_DIR") ??
    Path.Combine(Environment.CurrentDirectory, "models", "venn-1");
string readerDirectory = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR") ??
    Path.Combine(Environment.CurrentDirectory, "models", "embeddinggemma-2-onnx");
VennModel model = VennModel.Load(modelDirectory);
using EmbeddingGemmaReader reader = EmbeddingGemmaReader.Load(readerDirectory);
var textService = new VennTextService(model, reader);
WebApplication app = VennServer.CreateApp(new VennDecisionsApi(textService), args: args);
await app.RunAsync();
