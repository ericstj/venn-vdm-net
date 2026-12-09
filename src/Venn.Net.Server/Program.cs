using System.Reflection;
using System.Text.Json;
using VennNet;
using VennNet.Server;

if (args.Length > 0 && args[0] == "quickstart")
{
    if (args.Length == 2 && args[1] is "--help" or "-h")
    {
        Console.WriteLine(VennCliCommands.QuickstartUsage);
        return;
    }
    if (args.Length != 1)
    {
        Console.Error.WriteLine($"Quickstart takes no arguments.{Environment.NewLine}{VennCliCommands.QuickstartUsage}");
        Environment.ExitCode = 2;
        return;
    }
    VennCliCommands.Quickstart(Console.Out);
    return;
}
if (args.Length > 0 && args[0] == "demos")
{
    using var cancellation = new CancellationTokenSource();
    ConsoleCancelEventHandler cancelHandler = (_, eventArgs) =>
    {
        eventArgs.Cancel = true;
        cancellation.Cancel();
    };
    Console.CancelKeyPress += cancelHandler;
    try { await VennDemos.RunAsync(args.Skip(1).ToArray(), Console.Out, cancellation.Token); }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennDemos.Usage}");
        Environment.ExitCode = 2;
    }
    catch (Exception error) when (error is IOException or InvalidDataException)
    {
        Console.Error.WriteLine(error.Message);
        Environment.ExitCode = 1;
    }
    catch (OperationCanceledException)
    {
        Console.Error.WriteLine("Demos cancelled.");
        Environment.ExitCode = 130;
    }
    finally { Console.CancelKeyPress -= cancelHandler; }
    return;
}
if (args.Length > 0 && args[0] == "redteam")
{
    using var cancellation = new CancellationTokenSource();
    ConsoleCancelEventHandler cancelHandler = (_, eventArgs) =>
    {
        eventArgs.Cancel = true;
        cancellation.Cancel();
    };
    Console.CancelKeyPress += cancelHandler;
    try { await VennRedTeam.RunAsync(args.Skip(1).ToArray(), Console.Out, cancellation.Token); }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennRedTeam.Usage}");
        Environment.ExitCode = 2;
    }
    catch (Exception error) when (error is IOException or InvalidDataException or JsonException)
    {
        Console.Error.WriteLine(error.Message);
        Environment.ExitCode = 1;
    }
    catch (OperationCanceledException)
    {
        Console.Error.WriteLine("Red-team evaluation cancelled.");
        Environment.ExitCode = 130;
    }
    finally { Console.CancelKeyPress -= cancelHandler; }
    return;
}
if (args.Length > 0 && args[0] == "sweep")
{
    try { VennCliCommands.Sweep(args.Skip(1).ToArray(), Console.Out); }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennCliCommands.SweepUsage}");
        Environment.ExitCode = 2;
    }
    return;
}
if (args.Length > 0 && args[0] == "download-model")
{
    using var httpClient = new HttpClient();
    using var cancellation = new CancellationTokenSource();
    ConsoleCancelEventHandler cancelHandler = (_, eventArgs) =>
    {
        eventArgs.Cancel = true;
        cancellation.Cancel();
    };
    Console.CancelKeyPress += cancelHandler;
    try { await VennCliCommands.DownloadModelAsync(args.Skip(1).ToArray(), httpClient, Console.Out, cancellation.Token); }
    catch (OperationCanceledException)
    {
        Console.Error.WriteLine("Model download cancelled.");
        Environment.ExitCode = 130;
    }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennCliCommands.DownloadModelUsage}");
        Environment.ExitCode = 2;
    }
    catch (Exception error) when (error is HttpRequestException or IOException or JsonException)
    {
        Console.Error.WriteLine($"Could not download the pinned Venn model: {error.Message}");
        Environment.ExitCode = 1;
    }
    finally { Console.CancelKeyPress -= cancelHandler; }
    return;
}
if (args.Length > 0 && args[0] == "download-embedder")
{
    using var httpClient = new HttpClient();
    using var cancellation = new CancellationTokenSource();
    ConsoleCancelEventHandler cancelHandler = (_, eventArgs) =>
    {
        eventArgs.Cancel = true;
        cancellation.Cancel();
    };
    Console.CancelKeyPress += cancelHandler;
    try { await VennReaderDownloader.DownloadAsync(args.Skip(1).ToArray(), httpClient, Console.Out, cancellation.Token); }
    catch (OperationCanceledException)
    {
        Console.Error.WriteLine("Reader download cancelled.");
        Environment.ExitCode = 130;
    }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennReaderDownloader.Usage}");
        Environment.ExitCode = 2;
    }
    catch (Exception error) when (error is HttpRequestException or IOException or InvalidDataException)
    {
        Console.Error.WriteLine($"Could not download the pinned EmbeddingGemma ONNX reader: {error.Message}");
        Environment.ExitCode = 1;
    }
    finally { Console.CancelKeyPress -= cancelHandler; }
    return;
}
if (args.Length > 0 && args[0] == "benchmark")
{
    try
    {
        await VennSpaceBenchmark.RunAsync(args.Skip(1).ToArray());
    }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"{error.Message}{Environment.NewLine}{VennSpaceBenchmark.Usage}");
        Environment.ExitCode = 2;
    }
    catch (InvalidDataException error)
    {
        Console.Error.WriteLine(error.Message);
        Environment.ExitCode = 1;
    }
    catch (IOException error)
    {
        Console.Error.WriteLine(error.Message);
        Environment.ExitCode = 1;
    }
    catch (Microsoft.ML.OnnxRuntime.OnnxRuntimeException error)
    {
        Console.Error.WriteLine($"ONNX benchmark inference failed: {error.Message}");
        Environment.ExitCode = 1;
    }
    return;
}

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
if (options.Command == "mcp")
{
    using var httpClient = new HttpClient();
    var client = new VennClient(httpClient, options.Endpoint);
    using var cancellation = new CancellationTokenSource();
    Console.CancelKeyPress += (_, eventArgs) =>
    {
        eventArgs.Cancel = true;
        cancellation.Cancel();
    };
    await VennMcpBridge.RunAsync(client, Console.In, Console.Out, cancellation.Token);
    return;
}

if (options.SiteDirectory is { } siteDirectory && !Directory.Exists(siteDirectory))
{
    Console.Error.WriteLine($"Documentation directory not found: {siteDirectory}");
    Environment.ExitCode = 2;
    return;
}
VennModel model = VennModel.Load(options.ModelDirectory);
using var readers = new VennServerReaders(options.ReaderDirectory);
string stateDirectory = Environment.GetEnvironmentVariable("VENN_NET_HOME") ??
    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Venn.Net");
var calibrations = new CalibrationRegistry(Path.Combine(stateDirectory, "calibrations.json"));
var decisionsApi = new VennDecisionsApi(model,
    (texts, token) => Task.FromResult(readers.EncodeText(texts, EmbeddingPrompt.Classification, token)),
    (texts, prompt, token) => Task.FromResult(readers.EncodeText(texts, prompt, token)), calibrations,
    readers.HasImage ? (images, token) => Task.FromResult(readers.EncodeImages(images, token)) : null,
    readers.HasAudio ? (audio, token) => Task.FromResult(readers.EncodeAudio(audio, token)) : null);
WebApplication app = VennServer.CreateApp(decisionsApi, options.BindUrl, null, null,
    readers.HasImage ? readers.EncodeFrames : null, null, options.SiteDirectory, () => readers.State);
Task? preload = null;
if (!options.NoPreload)
    app.Lifetime.ApplicationStarted.Register(() => preload = Task.Run(() => readers.Preload(app.Logger)));
try { await app.RunAsync(); }
finally { if (preload is not null) await preload; }
