# Port progress

Checkpoint: 2026-12-11. The .NET port targets upstream
[`f10c2c9`](https://github.com/markrussinovich/venn-vdm/commit/f10c2c91bafb763283d7ceee6bc5c3e2e1f7dcc3),
which was still upstream `main` at the last fetch.
This is a working port, not a claim of exact upstream equivalence.

## Implemented and verified

- Published head and prepared Choice, Score and Noul questions.
- Linear, residual Choice, regression and bilinear outcome families, including portable family files,
  behavior cloning, advantage-weighted regression and opt-in Muon/AdamW optimization.
- Calibration, geometric decisions, IndexApply streaming, history, profiles and off-policy diagnostics.
- Text, image and WAV audio ONNX inference; HTTP API, .NET client and stdio MCP bridge.
- All 12 upstream HTTP routes, playground, optional `/guide` and deferred/background reader loading.
- Persistent SQLite caching for text, image, audio and frame embeddings, stored under `VENN_NET_HOME`.
- Optional exact-host allowlist for the loopback-bound HTTP server.
- PostgreSQL/pgvector, Qdrant, Weaviate, FAISS, LanceDB and Azure AI Search adapters.
- Quickstart, sweep, authored demos/red-team suite and VennSpace benchmark.

Validation evidence:

- Full Release test suite with reader assets and PyTorch reference vectors: 187 passed, 12 skipped
  (six live adapter tests, two datasets and four upstream-family interop checks not configured).
- Serving-cache tests verified upstream-compatible keys, float16 persistence and reuse across server instances.
- GitHub Actions passed live pgvector, Qdrant and Weaviate adapter tests using hosted service containers.
- Latest server suite with real reader assets: 26 passed, none skipped.
- Both demo modes consumed one million rows; red-team evaluated 352 candidates across 32 cases.
- Full CUDA VennSpace run embedded 32,565 distinct texts and passed all ten upstream reference-interval
  checks. This establishes benchmark consistency, not reader equivalence.
- Four upstream family interoperability tests passed.
- Upstream JavaScript client exercised Choice, Noul and Score against the .NET server.
- Formatting and diff checks were verified before the implementation commits.

## Remaining work

### Validation to finish when external services are available

- [x] Run the six live pgvector, Qdrant and Weaviate tests using GitHub-hosted service containers.
- [ ] Validate Azure AI Search against a configured live service.
- [x] GitHub CI passed on the initial publication, including Linux native adapter dependencies and packing.

See [Building & testing](README.md#building--testing) for the live adapter environment variables.
Do not commit service credentials, model downloads or caches.

### Optional upstream parity and operational improvements

- [x] Add persistent serving-time embedding caching equivalent to upstream's SQLite cache.
- [ ] Match upstream demo/red-team fixtures and GPU/memmap behavior if exact evaluation parity is needed.
- [x] Compare ONNX inference with the original PyTorch reader across text, image and audio.
- [x] Support explicit allowed-host configuration while keeping the server bound to loopback.
- [ ] Decide whether `serve` should automatically download missing head assets; currently use
  `download-model` first or supply a local model directory.

The playground is authored for this port rather than a copy of upstream's uploaded-store UI.
Managed training need not be bitwise identical to PyTorch, and Muon uses doubles rather than bfloat16.

## Resuming

Model weights, local datasets, validation outputs and virtual environments are ignored and are not
included in the GitHub source repository.
