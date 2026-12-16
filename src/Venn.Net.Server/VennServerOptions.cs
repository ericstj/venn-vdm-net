using System.Globalization;
using System.Net;

namespace VennNet.Server;

/// <summary>Command-line options for the local Venn server.</summary>
public sealed class VennServerOptions
{
    private VennServerOptions(string command, string modelDirectory, string readerDirectory,
        string host, int port, string endpoint, bool help, bool version, string? siteDirectory, bool noPreload,
        string[]? allowedHosts)
    {
        Command = command;
        ModelDirectory = modelDirectory;
        ReaderDirectory = readerDirectory;
        Host = host;
        Port = port;
        Endpoint = endpoint;
        Help = help;
        Version = version;
        SiteDirectory = siteDirectory;
        NoPreload = noPreload;
        AllowedHosts = allowedHosts;
    }

    /// <summary>Selected command.</summary>
    public string Command { get; }
    /// <summary>Venn head assets directory.</summary>
    public string ModelDirectory { get; }
    /// <summary>EmbeddingGemma ONNX reader directory.</summary>
    public string ReaderDirectory { get; }
    /// <summary>Loopback host name or address.</summary>
    public string Host { get; }
    /// <summary>TCP port.</summary>
    public int Port { get; }
    /// <summary>Local HTTP endpoint used by the MCP bridge.</summary>
    public string Endpoint { get; }
    /// <summary>Whether help was requested.</summary>
    public bool Help { get; }
    /// <summary>Whether version output was requested.</summary>
    public bool Version { get; }
    /// <summary>Optional built documentation directory to serve under /guide.</summary>
    public string? SiteDirectory { get; }
    /// <summary>Whether to defer loading the reader until it is needed.</summary>
    public bool NoPreload { get; }
    /// <summary>Optional exact hostnames accepted by the HTTP request guard.</summary>
    public IReadOnlyList<string>? AllowedHosts { get; }

    /// <summary>Parse the serve command and its options.</summary>
    public static VennServerOptions Parse(IReadOnlyList<string> args)
    {
        ArgumentNullException.ThrowIfNull(args);
        string modelDirectory = Environment.GetEnvironmentVariable("VENN_MODEL_DIR") ??
            Path.Combine(Environment.CurrentDirectory, "models", "venn-1");
        string readerDirectory = Environment.GetEnvironmentVariable("VENN_READER_MODEL_DIR") ??
            Path.Combine(Environment.CurrentDirectory, "models", "embeddinggemma-2-onnx");
        string host = "127.0.0.1";
        int port = 8000;
        string endpoint = "http://127.0.0.1:8000";
        string? siteDirectory = null;
        List<string>? allowedHosts = null;
        bool help = false, version = false, noPreload = false;
        string command = args.Count > 0 && args[0] is "serve" or "mcp" ? args[0] : "serve";
        int index = command != "serve" || args.Count > 0 && args[0] == "serve" ? 1 : 0;
        while (index < args.Count)
        {
            string option = args[index++];
            if (option is "--help" or "-h") help = true;
            else if (option == "--version") version = true;
            else if (option == "--no-preload" && command == "serve") noPreload = true;
            else if (option is "--model-dir" or "--reader-dir" or "--site-dir" or "--host" or "--port" or "--endpoint" or "--allowed-host")
            {
                if ((command == "mcp" && option != "--endpoint") || (command == "serve" && option == "--endpoint"))
                    throw new ArgumentException($"{option} is not valid for the {command} command.");
                if (index >= args.Count || string.IsNullOrWhiteSpace(args[index]))
                    throw new ArgumentException($"{option} requires a value.");
                string value = args[index++];
                switch (option)
                {
                    case "--model-dir": modelDirectory = value; break;
                    case "--reader-dir": readerDirectory = value; break;
                    case "--site-dir": siteDirectory = value; break;
                    case "--allowed-host": (allowedHosts ??= []).Add(value); break;
                    case "--host": host = value; break;
                    case "--endpoint": endpoint = value; break;
                    case "--port":
                        if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out port) || port is < 1 or > 65535)
                            throw new ArgumentException("--port must be in 1..65535.");
                        break;
                }
            }
            else throw new ArgumentException($"Unknown argument '{option}'.");
        }
        if (command == "serve" && !IsLoopbackHost(host)) throw new ArgumentException("--host must be localhost or a loopback IP address.");
        string[]? allowedHostArray = allowedHosts is null ? null : VennServer.ValidateAllowedHosts(allowedHosts);
        if (command == "mcp" && (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0))
            throw new ArgumentException("--endpoint must be an HTTP(S) URL without query or fragment.");
        return new VennServerOptions(command, modelDirectory, readerDirectory, host, port, endpoint, help, version,
            siteDirectory, noPreload, allowedHostArray);
    }

    /// <summary>The absolute HTTP URL used for binding the server.</summary>
    public string BindUrl => new UriBuilder(Uri.UriSchemeHttp, Host, Port).Uri.GetLeftPart(UriPartial.Authority);

    /// <summary>Command-line help text.</summary>
    public static string Usage => "Usage: venn [serve] [--model-dir PATH] [--reader-dir PATH] [--site-dir PATH] [--no-preload] [--host LOOPBACK] [--allowed-host HOST]... [--port PORT] [--help] [--version]" +
        Environment.NewLine + "       " + VennCliCommands.QuickstartUsage +
        Environment.NewLine + "       " + VennDemos.Usage +
        Environment.NewLine + "       " + VennRedTeam.Usage +
        Environment.NewLine + "       " + VennCliCommands.SweepUsage +
        Environment.NewLine + "       " + VennCliCommands.DownloadModelUsage +
        Environment.NewLine + "       " + VennReaderDownloader.Usage +
        Environment.NewLine + "       venn mcp [--endpoint HTTP_URL] [--help] [--version]" +
        Environment.NewLine + "       " + VennSpaceBenchmark.Usage;

    private static bool IsLoopbackHost(string host)
        => string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase) ||
           IPAddress.TryParse(host, out IPAddress? address) && IPAddress.IsLoopback(address);
}
