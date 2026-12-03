using System.Reflection;
using VennNet;
using VennNet.Server;

VennServerOptions options;
try
{
    options = VennServerOptions.Parse(args);
}
catch (ArgumentException error)
{
    Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennServerOptions.Usage}");
    Environment.ExitCode = 2;
    return;
}
if (options.Help)
{
    Console.WriteLine(VennServerOptions.Usage);
    return;
}
if (options.Version)
{
    Console.WriteLine(typeof(VennServer).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown");
    return;
}

VennModel model = VennModel.Load(options.ModelDirectory);
using EmbeddingGemmaReader reader = EmbeddingGemmaReader.Load(options.ReaderDirectory);
var textService = new VennTextService(model, reader);
WebApplication app = VennServer.CreateApp(new VennDecisionsApi(textService), options.BindUrl);
await app.RunAsync();
