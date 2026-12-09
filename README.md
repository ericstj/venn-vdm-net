# Venn.Net

An in-progress .NET port of [Venn](https://github.com/markrussinovich/venn-vdm)
at upstream commit `f10c2c9`. It runs without a Python dependency.

See [port progress and remaining work](PROGRESS.md) for the latest checkpoint and validation limits.

Currently implemented:

- The published venn-1 cosine-abstention head, with prepared Choice, Score and Noul questions.
- Persistent global temperature calibration per family and question kind.
- An in-memory nearest-outcome store implementing the provider-neutral `IOutcomeAdapter` search contract,
  with vector tags, filtering and epsilon-greedy actions.
- Single and batched nearest-outcome decisions over application-owned `IOutcomeAdapter` implementations.
- A PostgreSQL/pgvector outcome adapter using a caller-owned `DbConnection` and parameterized filters.
- A pgvector batch reader for pinned text vectors in ID order.
- A Qdrant outcome adapter using a caller-owned `HttpClient`, with prefiltered indexed or exact search.
- A Qdrant batch reader for pinned text vectors, including named vectors.
- Weaviate outcome search and a text-vector batch reader for unnamed or named vectors.
- FAISS outcome search and a pinned text-vector batch reader for sequential-ID indexes, in the optional
  `Venn.Net.Faiss` project using the prerelease community `Faiss.NET` binding.
- LanceDB outcome search and a pinned text-vector batch reader in the optional `Venn.Net.LanceDB`
  project using the community LanceDB binding.
- Azure AI Search outcome search and a keyset-paginated pinned text-vector batch reader.
- EmbeddingGemma 2 text, RGB image and WAV audio inference through ONNX Runtime in the separate
  `Venn.Net.EmbeddingGemma` project; the text reader implements `IEmbeddingGenerator<string, Embedding<float>>`.
- Trainable multinomial linear Choice heads with L-BFGS, stratified cross-validation
  over the upstream C grid, out-of-fold temperature fitting, and upstream-compatible
  linear-family JSON/NumPy interchange.
- Residual Choice families (rank-16 bilinear, or the hidden-64 MLP above 1,000 examples,
  with single-vector or attention-pooled multi-field states) trained with upstream's
  episodic cross-validation, weight-decay selection, temperature fitting, debiased ECE
  report and k=2 fallback, and exchanged with upstream as `.pt` families.
- Regression families (ridge or RBF kernel ridge, optional text-length inputs) with
  upstream's cross-validated penalty choice and seeded 80% prediction intervals,
  numerically matching upstream training and exchanged as JSON/NumPy families.
- Trainable low-rank bilinear outcome heads with behavior-cloning and
  advantage-weighted regression objectives, held-out chunk splits, early stopping,
  and upstream-compatible outcome-family `.pt` interchange.
- Nearest-reference decisions, k-NN set membership, and centroid/k-NN outlier ranking.
- Prepared-question batches, permutation-calibrated population-shift tests, paired
  counterfactual logit diagnostics, and logged-policy IPS/SNIPS estimates.
- Content-addressed in-memory event history, external-reference history packets, and
  pinned embedding profiles with vector-tag JSON interchange.
- An HTTP client for the Decisions and tagged-vector batch endpoints.
- A Decisions API translator for standard text and encoded-image/audio Choice, Score and Noul questions
  and geometric set-membership and population-shift questions over vectors, text or media.
- In-memory index registration, indexed geometric and nearest-reference Decisions, and inline or streamed
  generic-head IndexApply questions over HTTP, including reusable prewarmed questions.
- Tagged nearest-outcome Decisions backed by registered application-owned stores or compiled outcome families.
- Score and IndexApply Decisions using persisted regression families, including text-derived inputs and reader prompts.
- HTTP registration and deletion of regression families from examples or registered indexes, and linear or residual Choice families from examples.
- Choice, Score, Noul and inline, streamed or prewarmed IndexApply inference with persisted linear and residual Choice families,
  including multi-field residual states for standard Decisions.

The CPU-only `demos` and `redteam` commands are bounded authored reproductions, not exact
reproductions of the upstream GPU/memmap demo pipeline or the exact upstream red-team cases. The
.NET red-team suite has 32 cases and evaluates nine intent-preserving/format variants and two
instruction-conflict variants per case. Outcome stores are registered by the embedding application
through `VennOutcomeApi`; the HTTP API does not expose outcome-store registration. The stdio MCP
bridge exposes one `decide` tool. History is in-memory only, and the optional Trasgo-shaped packet
stores references rather than event payloads.
The reader uses a pinned ONNX Community export rather than upstream's PyTorch reader;
equivalence to the original PyTorch reader has not been established. The .NET runtime downloads
and uses its text, vision and audio ONNX graphs.

FAISS adapters support reconstructable sequential-ID indexes without an explicit-ID
interface; caller-owned indexes, IDs, outcomes and metadata must stay aligned and callers
must serialize reads and writes. Outcome filters rebuild an exact eligible subset before
search; float16 exact-key overrides use caller-supplied key-to-position maps.

LanceDB outcome searches use prefiltered L2 queries and check out the latest version before
reading. The caller owns the table and must serialize searches with writes and checkout operations.
The synchronous adapter blocks on the binding's async API and does not support exact-key overrides.
The vector reader streams Arrow batches with float32 or float64 list vectors and string, Boolean,
or numeric scalar outcomes; its synchronous enumeration also blocks on the binding's async API.
The binding includes native libraries for Windows x64, Linux x64 and macOS arm64.

Azure AI Search adapters use a caller-authenticated `HttpClient` and REST API version `2024-07-01`.
Outcome filters must be filterable, result fields retrievable, and `k` at most 1,000. Vector
scores are converted using `(1 - score) / score`; the index configures the metric. Searches are
eventually consistent and do not support exact-key overrides. The scan requires a sortable and
filterable string key and is not snapshot isolated. Azure integration has been tested with HTTP
fixtures, not a live service.

HTTP index and prewarmed-question handles are process-local. Index streaming supports generic, Choice-family
and regression-family questions with text or pinned text vectors; other index extensions remain unimplemented.

The generic head's probabilities are not calibrated for a particular task; see
[Venn's limitations](https://github.com/markrussinovich/venn-vdm/blob/f10c2c9/docs/limitations.md).

## Quickstart

Run the example with .NET 10 to choose an option from a small in-memory outcome store:

```powershell
dotnet run -c Release --project examples\Venn.Net.Quickstart
```

It prints `Outcome decision: account`, each option's mean and the evidence IDs.
To also run a text Choice question, download the model files described below and pass
both directories:

```powershell
dotnet run -c Release --project examples\Venn.Net.Quickstart -- C:\models\venn-1 C:\models\embeddinggemma-2-onnx
```

For the included ticket the example prints `Text decision: account (uncalibrated)`
and the option/abstention probabilities. The example uses no Python at runtime.

## Local CLI demos

The server project includes a CPU-only outcome-store quickstart and a synthetic centered-cosine sweep;
neither loads models nor accesses the network. The authored retrieval, drift and sweep demos use the
downloaded text reader and write `protocol.json` and `results.json` to the required output directory.
Pass `--model-dir` to register the synthetic vectors in memory and consume the same trained-head
IndexApply NDJSON as the server, without HTTP transport. Allow several GB of RAM at one million rows.
The red-team command runs a fixed authored set of paraphrase, formatting and instruction-conflict checks:

```powershell
dotnet run -c Release --project src\Venn.Net.Server -- quickstart
dotnet run -c Release --project src\Venn.Net.Server -- sweep --rows 1000 --batch-size 8192
dotnet run -c Release --project src\Venn.Net.Server -- demos --output .\demo-run --rows 1000
dotnet run -c Release --project src\Venn.Net.Server -- redteam --output .\redteam-run
```

Download the hash-verified published head and the pinned text/image/audio ONNX reader without Python.
The head defaults to `models\venn-1` or `VENN_MODEL_DIR`; the reader defaults to
`models\embeddinggemma-2-onnx` or `VENN_READER_MODEL_DIR`. Both commands accept `--output PATH`.
The full-precision reader files require about 2.9 GB of disk space:

```powershell
dotnet run -c Release --project src\Venn.Net.Server -- download-model
dotnet run -c Release --project src\Venn.Net.Server -- download-embedder
```

## Run the HTTP server

Set the directories containing the verified Venn head assets and the ONNX reader model,
then run the separate ASP.NET Core host. It binds to loopback port 8000 by default; use
`--host` and `--port` to choose another loopback address. Non-loopback binds are rejected.

```powershell
$env:VENN_MODEL_DIR = 'C:\models\venn-1'
$env:VENN_READER_MODEL_DIR = 'C:\models\embeddinggemma-2-onnx'
dotnet run -c Release --project src\Venn.Net.Server
# Or: dotnet run -c Release --project src\Venn.Net.Server -- serve --port 8080
# Use --model-dir and --reader-dir instead of the environment variables when preferred.
```

The text reader loads in the background by default. Use `serve --no-preload` to load it only on
the first request that needs it; vector-only requests work without reader assets. `/health` reports
the text reader state. Image and audio encoders load on first use when their ONNX files are installed.

The host provides health, Decisions, outcome batches, index and prewarmed-question endpoints, and
`PUT`/`DELETE` routes for calibrations and trained families. The standalone host stores calibrations in
`calibrations.json` under `VENN_NET_HOME`, or the user's local application data `Venn.Net`
directory by default. An embedded host can provide a `CalibrationRegistry` to
`VennDecisionsApi` to enable calibration routes. A decision question's `family` selects a registered
trained head when available; otherwise it selects the generic head's temperature by question type. A temperature alone
does not mark an answer calibrated. If no temperature is registered, the generic
temperature is used.
Outcome stores are registered by the embedding application, not through HTTP; the standalone
CLI does not register any stores. Standard Decisions requests accept base64 `image`/`images` and
`audio`/`audios` states with `X-Venn-Experimental: media` when the corresponding ONNX assets are
installed. Images use the pinned `image-70` representation; audio accepts mono 16 kHz PCM or
IEEE-float WAV up to 30 seconds. JSON requests are limited to 8 MB, decoded WAV batches to 6 MB
and raw RGB batches to 64 MB. Cross-origin requests are rejected, and the
host is loopback-only rather than an authorization boundary. Applications with predecoded RGB
batches can also use the raw image batch endpoint.

## MCP tool bridge

With a Venn HTTP server running, start the optional stdio bridge for MCP clients:

```powershell
dotnet run -c Release --project src\Venn.Net.Server -- mcp --endpoint http://127.0.0.1:8000
```

It advertises a single `decide` tool and forwards requests to the configured endpoint.
The bridge uses the standard library only; the server's HTTP and question-type limits
still apply.

## VennSpace-1 benchmark

Run the frozen geometric VennSpace-1 protocol against its pinned Banking77 and CLINC datasets. Relative
paths resolve from the repository root. The command
uses the local EmbeddingGemma ONNX reader, downloads immutable Parquet revisions into the cache directory,
and stores half-precision cached vectors. Results include numeric predictions and row/hash manifests only;
source text and vectors are not written to the output directory.

```powershell
$env:VENN_READER_MODEL_DIR = 'C:\models\embeddinggemma-2-onnx'
dotnet run -c Release --project src\Venn.Net.Server -- benchmark --output .\artifacts\vennspace-v1 --cache .\cache\vennspace-v1
```

Pass `--reader-dir PATH` to override the environment variable, or `--protocol PATH` to select a protocol
file. The runner freezes the protocol in the output directory and refuses to reuse that directory if the
protocol changes. It normalizes CRLF to LF before checking the published protocol checksum. CPU is the
default. With a matching CUDA-enabled ONNX Runtime distribution in the
server's native library probing path and its CUDA/cuDNN dependencies available, pass `--cuda`. CUDA
embeddings use a separate cache from CPU embeddings; dataset downloads are shared. This benchmark
covers the frozen geometric tasks only; it is not a trained-head, calibration, or guardrail evaluation.
A full Windows CUDA run embedded 32,565 distinct texts and passed all ten of upstream's published
reference-interval checks. This is a consistency check, not a claim of model equivalence.

## Call a Venn server

Open `http://127.0.0.1:8000/playground` on a running server to edit JSON requests and try text
Choice, nearest reference, outlier, population-shift, and streamed IndexApply examples.
Pass `serve --site-dir PATH` to serve a trusted, prebuilt documentation directory under `/guide/`.
The directory should contain only files intended to be served.

`VennClient` calls the Decisions API and the JSON form of the outcome batch API using
an application-owned `HttpClient`. It returns parsed JSON and preserves HTTP status
and error-body details on failed requests.

```csharp
using System.Text.Json.Nodes;
using VennNet;

using var http = new HttpClient();
var client = new VennClient(http, "http://127.0.0.1:8000");
JsonObject result = await client.DecideAsync("Route this ticket",
    new JsonObject
    {
        ["route"] = new JsonObject
        {
            ["type"] = "choice",
            ["instructions"] = "Choose the ticket route",
            ["criteria"] = new JsonObject { ["account"] = "Account access", ["billing"] = "Payment question" },
        },
    });
```

The batch method accepts tagged vector states as JSON. To serve outcome batches, register
application-owned adapters and pass the registry to an embedded `VennServer`:

```csharp
var outcomes = new VennOutcomeApi();
string storeHandle = outcomes.RegisterStore(myOutcomeAdapter);
var app = VennNet.Server.VennServer.CreateApp(decisionsApi, null, null, outcomes);
```

Use the returned handle as `store` in a `nearest_outcome` question. See the feature list above
for the supported extension and family question types.

For raw RGB batches, load an image reader and pass `imageReader.EncodeFrames` as the
fifth argument to `CreateApp`. `VennClient.DecideImageBatchAsync` sends the bytes and
required experimental-media header; the store must use the matching image vector tag.
The embedding application owns and disposes the reader.

## Vector decisions

Download `config.json`, `manifest.json` and `universal.safetensors` from the
[`assets` directory of venn-1](https://huggingface.co/markrussinovich/venn-1/tree/e618a6919e5a15c6ced46c9874424363c2955283/assets)
into a local directory. `VennModel.Load` verifies the manifest hashes and the reader profile.
The model files are not included in the package.

```csharp
using VennNet;

VennModel model = VennModel.Load(@"C:\models\venn-1");
// Vectors must be 768-dimensional venn-1 classification embeddings.
PreparedQuestion question = model.Prepare(instructionsVector,
[
    new VennOption("account", accountVector),
    new VennOption("billing", billingVector),
]);
DecisionResult answer = question.Choice(ticketVector);
Console.WriteLine($"{answer.Answer}: {answer.Confidence}");
```

Prepared questions copy their vectors and can be reused. `Score` returns an expected
score conditional on not abstaining; `Noul` uses the upstream in-scope semantics.

## Calibrate a question

Fit a task-specific softmax temperature from 200..10,000 labeled logit rows, persist it,
and supply it when answering. The registry uses upstream's `family/Choice` key format.

```csharp
var calibrations = new CalibrationRegistry(@"C:\models\calibrations.json");
double temperature = calibrations.Fit("support-routing", calibrationLogits, targetIndices);
DecisionResult answer = question.Choice(ticketVector,
    temperature: calibrations.GetTemperature("support-routing", fallback: model.Temperature));
```

Use the `kind` argument to keep separate temperatures for `Choice`, `Score` or `Noul`;
`IndexApply` uses the `Choice` calibration, as upstream does. `Delete` removes and
persists a calibration. Calibration affects probabilities, but does not mark predictions
as globally calibrated or change the model's generic temperature.

To score many states, use the batch overloads. They return the same values as the
single-state methods and run large batches as a blocked, multithreaded matrix multiply:

```csharp
DecisionResult[] answers = question.Choice(ticketVectors);         // IReadOnlyList<float[]>
float[][] logits = question.Logits(ticketVectors);                 // options + 1 ("none") per state

// Allocation-free form over row-major [count x 768] states and [count x (options + 1)] logits.
float[] flatLogits = new float[count * (question.Labels.Count + 1)];
question.Logits(flatStates, flatLogits);
```

`Score` and `Noul` have matching batch overloads.

## Index and policy diagnostics

Batch prepared questions share the frozen-head state projection and preserve ragged
option sets, order and each question's default calibration temperature. Stream large
row sets with a workspace target for temporary allocations:

```csharp
var batch = new PreparedQuestionBatch(questions, maxWorkspaceBytes: 8 * 1024 * 1024);
float[][][] logits = batch.Logits(states); // [question][row][option + none]
foreach (PreparedQuestionBatchChunk chunk in batch.Stream(states, batchSize: 4096))
{
    // chunk.Probabilities[question][row][option + none]
}
```

`PopulationShift.Test` performs a seeded permutation-calibrated RBF MMD comparison;
its p-value is not the probability that a shift occurred. `CounterfactualChoice.Compare`
compares paired logit frames by option identity and reports winner, abstention, ties
and shared-score drift; it does not establish semantic equivalence. `OffPolicy` computes
IPS, self-normalized IPS and effective sample size for logged actions. Those estimates
require correctly recorded propensities, conditional exchangeability and policy overlap;
the helper cannot validate those assumptions.

## History and embedding profiles

`EventHistory` stores append-only, single-parent branches in memory. Event IDs are
SHA-256 hashes of Python-compatible canonical JSON, so identical records reuse an ID;
`Get` and `Lineage` return detached JSON values. Provenance requires nonempty `source`
and `revision` strings. This is not persistent storage, encryption or a causal model.

`TrasgoHistory.Project` creates an optional reference packet for one lineage.
`Resolve` verifies its metadata, lineage digest and event IDs against the original
store; the packet cannot restore payloads on its own. `EmbedderProfile.Venn1` describes
the pinned reader profile, while `VectorTag` validates compatible vector metadata and
supports JSON serialization. Matching profile IDs do not imply vector alignment.

## Train a linear Choice head

Provide normalized or unnormalized state vectors and the matching option labels,
vectors and target indices. The cross-validated fitter chooses among the upstream C
values and returns the head, temperature, and per-C validation losses:

```csharp
VennOption[] options = [
    new("account", accountVector),
    new("billing", billingVector),
];
LinearChoiceTrainingResult trained = LinearChoiceHead.FitCrossValidated(
    trainingVectors, targetIndices, options, folds: 5, seed: 0);
DecisionResult answer = trained.Head.Decide(ticketVector,
    ["account", "billing"], temperature: trained.Temperature);
```

The fit objective matches upstream multinomial logistic regression. The seeded fold
shuffle currently uses .NET `Random`, so folds are not bit-for-bit identical to NumPy's
PCG64 implementation.

To exchange a single-vector linear Choice family with upstream's registry:

```csharp
var family = new LinearChoiceFamily("ticket-routing", trained.Head, instructionsVector, trained.Temperature);
string metadataPath = family.Save(@"C:\models\families"); // JSON plus NumPy weights
LinearChoiceFamily imported = LinearChoiceFamily.Load(metadataPath);
DecisionResult answer = imported.Decide(ticketVector);
```

Upstream can load the saved family, and `Load` accepts upstream linear-family metadata
and weights. The family inference path scores the state as supplied, as upstream does;
`LinearChoiceHead.Decide` instead normalizes its input. Use vectors from the same reader
and profile used to train the family. `Save` writes a new weights generation, atomically
switches the metadata to it and then removes the previous generation, as upstream does.

## Train a residual Choice family

Residual families learn a correction over the frozen universal head. Each example is
a labelled state (or a list of field states); training samples episodes over random
option subsets, so the family answers any subset of its labels:

```csharp
FamilyExample[] examples = rows.Select(row => new FamilyExample(row.Label, row.Vector, row.ConversationId)).ToArray();
ResidualChoiceFamily family = ResidualChoiceFamily.Fit(
    model, "ticket-routing", instructionsVector, options, examples,
    new ResidualFamilyOptions { Seed = 0 });
DecisionResult answer = family.Decide(ticketVector, ["billing", "support"], threshold: 0.6);
string metadataPath = family.Save(@"C:\models\families"); // JSON plus .pt weights
ResidualChoiceFamily imported = ResidualChoiceFamily.Load(metadataPath, model);
```

`family.Report` holds upstream's training report: cross-validated loss per weight
decay, accuracy, temperature source, and the debiased ECE with its bootstrap interval
once at least 500 report examples exist. Pass `Train`, `Selection` and `Report`
indices for a fixed split; group IDs keep related examples in the same fold. Use
`FamilyExample(label, fields)` and `DecideFields` for multi-field states.

Upstream loads families saved here, and `Load` accepts upstream residual families.
Training follows upstream's procedure but uses .NET random number generators, so the
same seed produces different (equally valid) weights in each implementation.

## Train a regression family

Regression families predict a number with an 80% prediction interval, using closed-form
ridge or RBF kernel ridge regression over the 768-d state:

```csharp
RegressionFamily family = RegressionFamily.Fit("resolution-hours", vectors, hours,
    new RegressionFamilyOptions { Form = RegressionForm.Ridge, Seed = 0 });
RegressionAnswer answer = family.Predict(ticketVector); // Score, Lower, Upper, Level, Calibrated
string metadataPath = family.Save(@"C:\models\families"); // JSON plus .npz weights
RegressionFamily imported = RegressionFamily.Load(metadataPath);
```

The penalty (and kernel width) is chosen by repeated cross-validation inside the train
slice, over the same grids upstream uses. The interval comes from report-slice residuals.
It counts as calibrated once at least 500 report rows place its estimated coverage
within 0.75..0.85. `Inputs = ["log_words", "log_chars"]` with `Texts` adds text-length
features, and `Prompt` records a non-default reader prompt. Such families answer from
text, so embed each state with `family.Prompt` and pass its text to `Predict`.

Regression training reproduces upstream's NumPy random streams, so the same data,
seed and settings produce the same split, penalty, interval and calibration, with
predictions within 1e-8. Families are exchanged in both directions.

## Text reader

Use the `Venn.Net.EmbeddingGemma` project and place these files in a directory:

```text
tokenizer.model
onnx/model.onnx
onnx/model.onnx_data
```

Use `tokenizer.model` from `google/embeddinggemma-2` revision
`f9972ac22e696a105c482202646979e33e4b5a1e` and the full-precision ONNX files
from `onnx-community/embeddinggemma-2-ONNX` revision
`daa72c51243991dfcaf9f9137d2c573d8f7790c0`. The ONNX weights are about 1.1 GB.
The classification prompt is the default; similarity and clustering prompts are
available for other uses but should not be mixed with classification vectors.
Texts longer than 32,768 characters or 8,192 tokens are rejected.

```csharp
using VennNet;

using var reader = EmbeddingGemmaReader.Load(@"C:\models\embeddinggemma-2-onnx");
float[] ticketVector = reader.Encode("I cannot sign in");
// reader also implements Microsoft.Extensions.AI IEmbeddingGenerator<string, Embedding<float>>.

var textService = new VennTextService(VennModel.Load(@"C:\models\venn-1"), reader);
DecisionResult answer = await textService.ChoiceAsync("I cannot sign in", "Who owns this ticket?",
[
    new VennTextOption("account", "Login or access issues"),
    new VennTextOption("billing", "Payments and invoices")
]);
```

`EncodeBatch` tokenizes all texts, sorts them longest-first and runs right-padded batches
(at most 32 texts and 256 padded tokens by default, except for individual longer texts)
through ONNX Runtime; results are returned in input order. `GenerateAsync` uses the same path.
`EmbeddingGemmaReader.CreateSessionOptions` returns the defaults used by `Load`
(all graph optimizations, sequential execution, and half the logical processors, capped
at eight intra-op threads); pass your own `SessionOptions` to `Load` to change them.

```csharp
float[][] vectors = reader.EncodeBatch(tickets);
```

ONNX Runtime is a native dependency; Python is not used at runtime. The text reader
has been compared with the pinned ONNX export; parity with the original PyTorch text
reader has not yet been established.

## Image reader

In addition to `onnx/model.onnx` and its data file above, download
`onnx/vision_encoder.onnx` and `onnx/vision_encoder.onnx_data` from the same pinned
ONNX revision. The additional weights are approximately 671 MB.

```csharp
using var imageReader = EmbeddingGemmaImageReader.Load(@"C:\models\embeddinggemma-2-onnx");
// rgb contains count contiguous uint8 RGB frames of the same height and width.
float[][] vectors = imageReader.EncodeFrames(rgb, count, height, width, ImageRepresentation.Thirds70);
VectorTag tag = EmbeddingGemmaImageReader.Tag(ImageRepresentation.Thirds70);
```

`Image70` and `Image280` embed whole frames; `Thirds70` embeds the left, center and
right fields separately and concatenates them. Batches are limited to 128 frames,
four million pixels per frame and 64 million bytes, with both dimensions at least 3.
Frames are processed sequentially. The CPU ONNX path has been compared with selected
upstream CUDA bf16 images; numerical results differ slightly and broad equivalence
across images and runtimes has not been established.

## Audio reader

`download-embedder` includes the pinned audio graph and its approximately 1.17 GB weights.
The reader accepts mono 16 kHz WAV payloads (PCM or IEEE float), up to 30 seconds per clip and
6 MB per batch. It performs Gemma 4 log-mel preprocessing in .NET and uses ONNX Runtime for the
audio and text encoders; Python is not required at runtime.

```csharp
using var audioReader = EmbeddingGemmaAudioReader.Load(@"C:\models\embeddinggemma-2-onnx");
float[] vector = audioReader.EncodeWav(wavBytes);
VectorTag tag = EmbeddingGemmaAudioReader.Tag();
```

## Outcome decisions

```csharp
var tag = new VectorTag("experimental:demo", new string('a', 40), "demo", 2);
var store = new OutcomeStore(tag);
store.Add("account", "acct-1", [1f, 0f], 0.9);
store.Add("billing", "bill-1", [0.9f, 0.1f], 0.4);
OutcomeResult result = store.Decide([1f, 0f], tag, ["account", "billing"], k: 1);
Console.WriteLine(result.Answer);
```

The store copies input vectors and metadata. Filters are applied before nearest-neighbor
selection; `exactMatch` compares float16 keys and returns a single exact case per option.
Exploration and unsupported-value priors affect `Action`, not the measured `Answer`.

Use `OutcomeAdapterService` to make the same decisions with a caller-owned store.
For example, `new QdrantOutcomeAdapter(httpClient, endpoint, "cases", tag)` uses the
collection's unnamed Euclidean vector and `option`/`outcome` payload fields. Qdrant
uses its index by default; `exact: true` requests exhaustive search. Approximate search
can change the evidence and decision. `WeaviateOutcomeAdapter` uses an unnamed vector,
the collection's configured distance metric, and GraphQL equality prefilters. Weaviate
requires suitable property indexing (including null-state indexing for null filters).
Qdrant, pgvector and Weaviate do not support the separate `exactMatch` float16-key override.

`PgVectorAdapter.Batches()` streams pinned 768-dimensional text vectors and optional
outcomes from a caller-owned, open database connection. The application must ensure the
stored vectors were produced with the pinned reader and classification protocol; a
matching dimension alone does not establish compatibility. `QdrantAdapter.Batches()`
scrolls a Qdrant collection with the same profile requirement. `WeaviateAdapter.Batches()`
scrolls an unnamed or named vector in UUID order. Both HTTP readers return non-null
outcomes as `JsonElement` values.

With at least 320 cases across the selected options, compile a bilinear head using
behavior cloning or advantage-weighted regression (AWR):

```csharp
// Populate store with at least 320 cases for these options first.
OutcomeHeadTrainingResult trained = store.FitHead(["account", "billing"],
    OutcomeTrainingObjective.AdvantageWeightedRegression);
string prediction = trained.Head.Decide(queryVector);
Console.WriteLine($"{prediction}: held-out loss {trained.Report.ReportLoss}");

var family = new BilinearOutcomeFamily(trained.Head, store.Tag, trained.Report.Objective,
    minimize: trained.Report.Minimize, report: trained.Report);
family.Save(@"C:\models\outcome-family.pt");
BilinearOutcomeFamily imported = BilinearOutcomeFamily.Load(@"C:\models\outcome-family.pt");
string portablePrediction = imported.Decide(queryVector, store.Tag);

var outcomeApi = new VennOutcomeApi();
outcomeApi.RegisterFamily("cost-policy", imported);
```

A tagged-vector batch `nearest_outcome` question can use `{"family":"cost-policy"}` instead of a `store` handle.
The registered family's option order and maximize/minimize goal are fixed; the application remains responsible
for loading and registering the family before serving requests.

The fitter uses 64-case insertion-order chunks for training, early stopping and a
held-out report. The labels and weights come from the same outcome store; these
metrics are not an independent accuracy evaluation. Splitting and training
use .NET random initialization and numeric operations, so fitted weights and results
are not bit-for-bit identical to upstream. `FitBehaviorCloningHead` is a simpler
unvalidated fit requiring at least 10 cases; rows without a supported winner use the
first option as their target.

AdamW remains the default. Pass `optimizer: OutcomeTrainingOptimizer.Muon` to `FitHead`
to opt into Muon for the two weight matrices and keep AdamW for the scalar bias. An optional
`muonLearningRate` overrides the matrix learning rate. This experimental path uses managed
double-precision arithmetic, not PyTorch's bfloat16 iteration, and makes no quality or speed claim.

Outcome families use upstream's CPU float32 PyTorch `.pt` layout. The loader supports
the protocol-2, float32 tensor subset emitted by upstream, validates shapes and sizes,
and does not execute pickle code; other PyTorch archive types are rejected. Saving
converts the managed trainer's double-precision weights to float32, so scores can vary
slightly. When constructing a family, supply the same `k`, `exactMatch` and
`unsupportedValue` used for fitting if they differ from the defaults.

## Geometric collection decisions

`GeometricDecisions.NearestReference` predicts from the best cosine match per label and
returns the margin, confidence and nearest evidence IDs. `SetMembership` compares the
candidate's k-NN distance with the members' 95th-percentile distance. `CentroidOutliers`
and `KnnOutliers` rank isolated rows; these geometric scores are not calibrated posteriors.

## Build and test

```powershell
dotnet build Venn.Net.sln -c Release
dotnet test Venn.Net.sln -c Release
```

The tests download the pinned universal head and tokenizer. To also run the reader
ONNX and end-to-end text parity tests, set `VENN_READER_MODEL_DIR` to the model
directory above. Checked-in fixtures exercise upstream decision and linear-family
results without Python. To additionally test upstream loading .NET-created linear and outcome families,
set `VENN_UPSTREAM_DIR` to an upstream checkout and `VENN_ORACLE_PYTHON` to a Python
executable with its dependencies installed. Python is also used to regenerate the
oracle fixtures; see the generator scripts in `tests\Venn.Net.Tests`.
To run the pgvector integration test, set `VENN_PGVECTOR_CONNECTION_STRING` to a
PostgreSQL database with the pgvector extension installed; the test uses a temporary table.
Set `VENN_QDRANT_ENDPOINT` to a Qdrant server to run the Qdrant integration test,
which creates and deletes a uniquely named collection.
Set `VENN_WEAVIATE_ENDPOINT` to run the Weaviate tests, which create and delete
uniquely named collections.

## Benchmarks

Set `VENN_MODEL_DIR` and `VENN_READER_MODEL_DIR` to the model directories above, then
run `dotnet run -c Release --project benchmarks\Venn.Net.Benchmarks -- --filter '*'`.
The Python comparison script is `benchmarks\python\bench.py`; it takes an upstream
checkout, a universal-head directory and a reader directory as arguments. It requires
the upstream Python dependencies, including PyTorch, FAISS, ONNX Runtime and the reader's
`tokenizer.json`.

Compare timings cautiously: training paths are not feature-equivalent, the outcome
benchmark compares a .NET decision with an upstream FAISS search, and reader results
depend on ONNX Runtime versions and thread settings.

MIT; see [LICENSE](LICENSE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
