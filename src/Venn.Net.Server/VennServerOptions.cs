using System.Globalization;
using System.Net;

namespace VennNet.Server;

/// <summary>Command-line options for the local Venn server.</summary>
public sealed class VennServerOptions
{
    private VennServerOptions(string modelDirectory, string readerDirectory, string host, int port, bool help, bool version)
    {
        ModelDirectory = modelDirectory;
        ReaderDirectory = readerDirectory;
        Host = host;
        Port = port;
        Help = help;
        Version = version;
    }

    /// <summary>Venn head assets directory.</summary>
    public string ModelDirectory { get; }
    /// <summary>EmbeddingGemma ONNX reader directory.</summary>
    public string ReaderDirectory { get; }
    /// <summary>Loopback host name or address.</summary>
    public string Host { get; }
    /// <summary>TCP port.</summary>
    public int Port { get; }
    /// <summary>Whether help was requested.</summary>
    public bool Help { get; }
    /// <summary>Whether version output was requested.</summary>
    public bool Version { get; }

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
        bool help = false, version = false;
        int index = args.Count > 0 && args[0] == "serve" ? 1 : 0;
        while (index < args.Count)
        {
            string option = args[index++];
            if (option is "--help" or "-h") help = true;
            else if (option == "--version") version = true;
            else if (option is "--model-dir" or "--reader-dir" or "--host" or "--port")
            {
                if (index >= args.Count || string.IsNullOrWhiteSpace(args[index]))
                    throw new ArgumentException($"{option} requires a value.");
                string value = args[index++];
                switch (option)
                {
                    case "--model-dir": modelDirectory = value; break;
                    case "--reader-dir": readerDirectory = value; break;
                    case "--host": host = value; break;
                    case "--port":
                        if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out port) || port is < 1 or > 65535)
                            throw new ArgumentException("--port must be in 1..65535.");
                        break;
                }
            }
            else throw new ArgumentException($"Unknown argument '{option}'.");
        }
        if (!IsLoopbackHost(host)) throw new ArgumentException("--host must be localhost or a loopback IP address.");
        return new VennServerOptions(modelDirectory, readerDirectory, host, port, help, version);
    }

    /// <summary>The absolute HTTP URL used for binding the server.</summary>
    public string BindUrl => new UriBuilder(Uri.UriSchemeHttp, Host, Port).Uri.GetLeftPart(UriPartial.Authority);

    /// <summary>Command-line help text.</summary>
    public static string Usage => "Usage: Venn.Net.Server [serve] [--model-dir PATH] [--reader-dir PATH] [--host LOOPBACK] [--port PORT] [--help] [--version]";

    private static bool IsLoopbackHost(string host)
        => string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase) ||
           IPAddress.TryParse(host, out IPAddress? address) && IPAddress.IsLoopback(address);
}
