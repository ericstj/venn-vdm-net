<p align="center">
  <img src="https://raw.githubusercontent.com/ericstj/venn-vdm-net/main/eng/icon.png" alt="Venn.Net logo" width="128" height="128">
</p>

# Venn.Net

A C# (`net10.0`) port of [Venn](https://github.com/markrussinovich/venn-vdm)
**vector decision models**. A frozen reader turns content into an embedding
once; a small decision layer then answers typed questions over those vectors in
microseconds, without calling a language model per decision.

Ported from upstream commit [`f10c2c9`](https://github.com/markrussinovich/venn-vdm/tree/f10c2c9)
and validated against upstream outputs. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)
for attribution.

> **Unofficial.** This is an independent community port. It is not affiliated with or
> endorsed by the upstream authors.

## Packages

| Package | Description |
| --- | --- |
| [`Venn.Net`](src/Venn.Net/README.md) | The decision layer: the `venn-1` head, calibration, outcome stores and adapters, trainable families, geometric decisions and the HTTP client. |
| [`Venn.Net.EmbeddingGemma`](src/Venn.Net.EmbeddingGemma/README.md) | EmbeddingGemma 2 text, image and audio readers on ONNX Runtime, with a `Microsoft.Extensions.AI` embedding generator. |
| [`Venn.Net.Faiss`](src/Venn.Net.Faiss/README.md) | FAISS outcome and vector-reader adapters. |
| [`Venn.Net.LanceDB`](src/Venn.Net.LanceDB/README.md) | LanceDB outcome and vector-reader adapters. |
| [`Venn.Net.Server`](src/Venn.Net.Server/README.md) | The `venn` .NET tool: Decisions API server, MCP bridge, playground, demos and the VennSpace-1 benchmark. |

## Requirements

All packages target .NET 10. Native runtimes come with their NuGet dependencies:

| Package | Native runtime | Platforms |
| --- | --- | --- |
| `Venn.Net` | None | Anywhere .NET 10 runs |
| `Venn.Net.EmbeddingGemma`, `Venn.Net.Server` | ONNX Runtime (CPU) | win-x64, win-arm64, linux-x64, linux-arm64, osx-arm64 |
| `Venn.Net.Faiss` | FAISS (`Faiss.NET.Native`); Linux also needs `libopenblas0` and `libgomp1` | Windows, Linux and macOS on x64 and arm64 |
| `Venn.Net.LanceDB` | LanceDB | win-x64, linux-x64, osx-arm64 |

Text decisions need the `venn-1` head and the EmbeddingGemma 2 reader (about 1.1 GB for text,
2.9 GB with the image and audio encoders). Everything runs on CPU; `venn benchmark --cuda` also
needs the ONNX Runtime CUDA provider and a matching CUDA install.

## Features

- The published `venn-1` cosine-abstention head with Choice, Score and Noul questions,
  per-family temperature calibration and batched, multithreaded scoring.
- Nearest-outcome decisions over an in-memory store or caller-owned pgvector, Qdrant,
  Weaviate, Azure AI Search, FAISS and LanceDB collections.
- Trainable families that exchange files with upstream in both directions: linear Choice,
  residual Choice, ridge/kernel-ridge regression and bilinear outcome heads (AdamW or Muon).
- Geometric decisions with no head: nearest reference, set membership, outliers,
  population shift and counterfactual comparison, plus off-policy IPS/SNIPS estimates.
- Content-addressed event history and pinned embedding profiles with vector tags.
- An upstream-compatible HTTP server (all 12 upstream routes), a stdio MCP bridge and a
  browser playground.
- SIMD-accelerated math via `System.Numerics.Tensors`.

## Usage

```csharp
using VennNet;

VennModel model = VennModel.Load(@"C:\models\venn-1");
using var reader = EmbeddingGemmaReader.Load(@"C:\models\embeddinggemma-2-onnx");
var venn = new VennTextService(model, reader);

DecisionResult answer = await venn.ChoiceAsync("I cannot sign in", "Who owns this ticket?",
[
    new VennTextOption("account", "Login or access issues"),
    new VennTextOption("billing", "Payments and invoices"),
]);
Console.WriteLine($"{answer.Answer}: {answer.Confidence:P1}");
```

The decision layer also works directly on vectors you already have:

```csharp
PreparedQuestion question = model.Prepare(instructionsVector,
[
    new VennOption("account", accountVector),
    new VennOption("billing", billingVector),
]);
DecisionResult answer = question.Choice(ticketVector);
```

Or run the server and call it from any language:

```pwsh
dotnet tool install -g Venn.Net.Server
venn download-model
venn download-embedder
venn serve                      # http://127.0.0.1:8000, playground at /playground
```

The generic head's probabilities are not calibrated for a particular task; see
[Venn's limitations](https://github.com/markrussinovich/venn-vdm/blob/f10c2c9/docs/limitations.md).

### Getting models

Models are not bundled. `venn download-model` fetches the hash-verified
[`venn-1`](https://huggingface.co/markrussinovich/venn-1) head and
`venn download-embedder` fetches the pinned
[EmbeddingGemma 2 ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)
reader (about 2.9 GB including the image and audio encoders).

## Scope

This is a port of upstream's runtime, training and serving features. Known differences:

- **Reader runtime.** The reader runs a pinned ONNX export through ONNX Runtime. Text, image and
  audio outputs are numerically close to the pinned PyTorch reader.
- **Training randomness.** Linear, residual and outcome training follow upstream's procedures
  but use .NET random number generators, so weights differ for the same seed. Regression
  training reproduces upstream's NumPy streams exactly.
- **Demos and red-team.** `venn demos` and `venn redteam` are authored, CPU-only
  reproductions, not upstream's exact GPU pipeline or red-team cases.
- **State.** Event history and HTTP index handles are in-memory; calibrations and serving
  embeddings persist under `VENN_NET_HOME` (local application data by default). Prewarmed questions
  are also in-memory.

## Layout

| Path | Description |
| --- | --- |
| `src/` | The packages listed above. |
| `tests/Venn.Net.Tests/` | xUnit tests, including oracle fixtures generated from upstream. |
| `bench/` | BenchmarkDotNet suite, upstream timing script and the VennSpace-1 protocol. |
| `examples/Venn.Net.Quickstart/` | A runnable outcome and text decision example. |

## Building & testing

```pwsh
dotnet build -c Release
dotnet test  -c Release
```

The tests download the pinned head and tokenizer. Optional suites are enabled by environment
variables:

| Variable | Enables |
| --- | --- |
| `VENN_READER_MODEL_DIR` | Reader ONNX and end-to-end text parity tests. |
| `VENN_UPSTREAM_DIR`, `VENN_ORACLE_PYTHON` | Upstream loading .NET-saved families. |
| `VENN_RUN_DATASET_TESTS=1` | Dataset-backed tests. |
| `VENN_PGVECTOR_CONNECTION_STRING`, `VENN_QDRANT_ENDPOINT`, `VENN_WEAVIATE_ENDPOINT` | Live adapter tests. |

Regenerating the oracle fixtures (`tests/Venn.Net.Tests/gen_*.py`) and the upstream
interoperability tests need Python with upstream's dependencies.

## Benchmarks

```pwsh
dotnet run -c Release --project bench/Venn.Net.Benchmarks -- --filter '*'
```

Set `VENN_MODEL_DIR` and `VENN_READER_MODEL_DIR` first. See [bench/results.md](bench/results.md)
for results.

## License

MIT — see [LICENSE](LICENSE). Derived from Venn (MIT); see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
