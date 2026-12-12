# Venn.Net.Server

The `venn` .NET tool: a local, upstream-compatible Decisions API server for
[Venn.Net](https://www.nuget.org/packages/Venn.Net), plus an MCP bridge, browser playground,
demos, red-team suite and the VennSpace-1 benchmark.

> Unofficial community port. See the [project repository](https://github.com/ericstj/venn-vdm-net)
> for attribution.

## Installation

```pwsh
dotnet tool install -g Venn.Net.Server
```

## Requirements

- .NET 10 on win-x64, win-arm64, linux-x64, linux-arm64 or osx-arm64 (the platforms ONNX
  Runtime ships for).
- The `venn-1` head and EmbeddingGemma 2 reader for text decisions, about 1.1 GB for text and
  2.9 GB with the image and audio encoders. `quickstart` and `sweep` need no models.
- `benchmark --cuda` also needs the ONNX Runtime CUDA provider (`onnxruntime_providers_cuda`, from
  `Microsoft.ML.OnnxRuntime.Gpu`) and a matching CUDA and cuDNN install; the tool ships the CPU
  runtime only.

## Commands

| Command | Description |
| --- | --- |
| `venn download-model` | Download the hash-verified `venn-1` head to `models\venn-1`. |
| `venn download-embedder` | Download the pinned EmbeddingGemma 2 ONNX reader (~2.9 GB) to `models\embeddinggemma-2-onnx`. |
| `venn serve` | Run the HTTP server on `127.0.0.1:8000` (the default command). |
| `venn mcp --endpoint URL` | Run a stdio MCP bridge exposing one `decide` tool. |
| `venn quickstart` | Outcome-store quickstart with authored vectors; no models or network. |
| `venn sweep` | Synthetic centered-cosine sweep; no models or network. |
| `venn demos --output PATH` | Authored retrieval, drift and sweep demos using the text reader. |
| `venn redteam --output PATH` | 32 authored paraphrase, formatting and instruction-conflict cases. |
| `venn benchmark --output PATH --cache PATH` | The frozen geometric VennSpace-1 protocol; `--cuda` for GPU. |

Each command accepts `--help`. Model directories default to the current directory's `models`
folder, or `VENN_MODEL_DIR` and `VENN_READER_MODEL_DIR`, or `--model-dir` and `--reader-dir`.

## Server

```pwsh
venn serve --port 8000
```

- Serves all 12 upstream routes: health, Decisions, outcome batches, indexes, prewarmed questions,
  and `PUT`/`DELETE` for calibrations and trained families. Upstream's clients work unchanged.
- `/playground` is an interactive request editor; `--site-dir PATH` serves trusted static
  documentation under `/guide/`.
- The text reader loads in the background; `--no-preload` defers it to the first request that
  needs it. Image and audio encoders load on first use with `X-Venn-Experimental: media`.
- Binds to loopback only and accepts loopback Host headers by default. Repeat `--allowed-host HOST`
  to replace the default allowlist with exact hostnames; wildcards are not supported. Cross-origin
  browser requests are rejected. This is not an authorization boundary.
- Calibrations persist to `calibrations.json` and embeddings to `cache.sqlite` under `VENN_NET_HOME`
  (default: local application data `Venn.Net`). Indexes and prewarmed questions are in-memory.
  The cache uses the platform SQLite library (`winsqlite3` on Windows, `libsqlite3` on Linux/macOS).
- Requests are limited to 8 MB of JSON, 6 MB of decoded WAV and 64 MB of raw RGB.

## Embedding the server

Applications can host the same endpoints and register their own outcome stores and families:

```csharp
var outcomes = new VennOutcomeApi();
string storeHandle = outcomes.RegisterStore(myOutcomeAdapter);
WebApplication app = VennNet.Server.VennServer.CreateApp(decisionsApi, null, null, outcomes);
```

Use the returned handle as `store` in a `nearest_outcome` question. Outcome stores are not
registered over HTTP.

## VennSpace-1 benchmark

`venn benchmark` downloads the pinned Banking77 and CLINC Parquet revisions, embeds them with the
local reader and writes numeric predictions with row and hash manifests (no source text or vectors).
It freezes the protocol in the output directory and refuses to reuse it if the protocol changes.
A full Windows CUDA run passed all ten of upstream's reference-interval checks; this is a
consistency check, not a claim of model equivalence.

`demos` and `redteam` are authored, CPU-only reproductions rather than upstream's exact GPU pipeline
and cases.
