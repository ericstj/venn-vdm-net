# Venn.Net

The decision layer of [Venn](https://github.com/markrussinovich/venn-vdm) vector decision
models for .NET: the published `venn-1` head, calibration, outcome stores and adapters,
trainable families, geometric decisions and the HTTP client. Pair it with
`Venn.Net.EmbeddingGemma` to embed text, images and audio.

> Unofficial community port of upstream commit `f10c2c9`. See the
> [project repository](https://github.com/ericstj/venn-vdm-net) for attribution.

## Installation

```pwsh
dotnet add package Venn.Net
```

## Requirements

.NET 10. Managed code only, so it runs anywhere .NET 10 runs. The `venn-1` head is downloaded
separately (`venn download-model`).

## Vector decisions

Download `config.json`, `manifest.json` and `universal.safetensors` from the
[`assets` directory of venn-1](https://huggingface.co/markrussinovich/venn-1/tree/e618a6919e5a15c6ced46c9874424363c2955283/assets)
(or run `venn download-model`). `VennModel.Load` verifies the manifest hashes and reader profile.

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

Prepared questions copy their vectors and can be reused. `Score` returns an expected score
conditional on not abstaining; `Noul` uses upstream's in-scope semantics. Batch overloads
return the same values and run large batches as a blocked, multithreaded matrix multiply:

```csharp
DecisionResult[] answers = question.Choice(ticketVectors);
float[][] logits = question.Logits(ticketVectors);   // options + 1 ("none") per state
question.Logits(flatStates, flatLogits);             // allocation-free, row-major
```

`PreparedQuestionBatch` scores many questions over shared states, and `Stream` processes
large row sets within a workspace budget.

## Calibration

Fit a task-specific softmax temperature from 200..10,000 labeled logit rows, persist it,
and supply it when answering. Keys use upstream's `family/Choice` format.

```csharp
var calibrations = new CalibrationRegistry(@"C:\models\calibrations.json");
calibrations.Fit("support-routing", calibrationLogits, targetIndices);
DecisionResult answer = question.Choice(ticketVector,
    temperature: calibrations.GetTemperature("support-routing", fallback: model.Temperature));
```

A temperature changes probabilities but does not mark answers as calibrated.

## Outcome decisions

Outcome stores answer "which option worked best for states like this one?" from recorded cases.

```csharp
var tag = new VectorTag("experimental:demo", new string('a', 40), "demo", 2);
var store = new OutcomeStore(tag);
store.Add("account", "acct-1", [1f, 0f], 0.9);
store.Add("billing", "bill-1", [0.9f, 0.1f], 0.4);
OutcomeResult result = store.Decide([1f, 0f], tag, ["account", "billing"], k: 1);
```

Filters apply before nearest-neighbor selection; `exactMatch` compares float16 keys.
Exploration and unsupported-value priors affect `Action`, not the measured `Answer`.

`OutcomeAdapterService` makes the same decisions over caller-owned collections:

| Adapter | Notes |
| --- | --- |
| `PgVectorOutcomeAdapter` / `PgVectorAdapter` | Caller-owned `DbConnection`, parameterized filters. |
| `QdrantOutcomeAdapter` / `QdrantAdapter` | Caller-owned `HttpClient`; indexed or `exact: true` search; named vectors. |
| `WeaviateOutcomeAdapter` / `WeaviateAdapter` | GraphQL equality prefilters; unnamed or named vectors. |
| `AzureSearchOutcomeAdapter` / `AzureSearchAdapter` | REST API `2024-07-01`; keyset-paginated scans. |

The `*Adapter.Batches()` readers stream pinned text vectors and outcomes. Applications must
ensure the stored vectors came from the pinned reader and protocol; a matching dimension alone
does not establish compatibility. Remote adapters do not support the `exactMatch` override.

## Trainable families

All families save and load upstream's formats in both directions.

```csharp
// Linear Choice: multinomial logistic regression over the upstream C grid.
LinearChoiceTrainingResult linear = LinearChoiceHead.FitCrossValidated(vectors, targets, options, folds: 5, seed: 0);

// Residual Choice: a learned correction over the frozen head, answering any label subset.
ResidualChoiceFamily residual = ResidualChoiceFamily.Fit(model, "ticket-routing", instructionsVector, options, examples);

// Regression: ridge or RBF kernel ridge with an 80% prediction interval.
RegressionFamily regression = RegressionFamily.Fit("resolution-hours", vectors, hours, new RegressionFamilyOptions());

// Outcome heads: bilinear, trained by behavior cloning or advantage-weighted regression.
OutcomeHeadTrainingResult outcome = store.FitHead(["account", "billing"],
    OutcomeTrainingObjective.AdvantageWeightedRegression);
```

- `LinearChoiceFamily` exchanges JSON plus NumPy weights; `ResidualChoiceFamily` and
  `BilinearOutcomeFamily` exchange `.pt` files; `RegressionFamily` exchanges JSON plus `.npz`.
- The `.pt` loader reads only upstream's float32 tensor subset and never executes pickle code.
- Regression training reproduces upstream's NumPy random streams. Other trainers use .NET
  random generators, so the same seed yields different, equally valid weights.
- Outcome heads use AdamW by default; pass `optimizer: OutcomeTrainingOptimizer.Muon` to
  opt into Muon for the weight matrices.
- Family reports (`Report`) carry upstream's cross-validation, temperature and debiased ECE
  results. Outcome-head metrics come from the same store and are not an independent evaluation.

## Geometric decisions and diagnostics

These need no trained head; their scores are not calibrated posteriors.

- `GeometricDecisions.NearestReference`, `SetMembership`, `CentroidOutliers`, `KnnOutliers`.
- `PopulationShift.Test`: seeded, permutation-calibrated RBF MMD. Its p-value is not the
  probability that a shift occurred.
- `CounterfactualChoice.Compare`: paired logit-frame diagnostics by option identity.
- `OffPolicy`: IPS, self-normalized IPS and effective sample size for logged actions,
  valid only with correct propensities, exchangeability and overlap.

## History and profiles

`EventHistory` stores append-only, content-addressed branches in memory, with IDs that match
upstream's canonical JSON hashing. `TrasgoHistory` projects a lineage to a reference packet.
`EmbedderProfile.Venn1` and `VectorTag` pin reader metadata; mixing tags is an error.

## Calling a server

`VennClient` calls a Venn server's Decisions and outcome-batch endpoints with an
application-owned `HttpClient`:

```csharp
using var http = new HttpClient();
var client = new VennClient(http, "http://127.0.0.1:8000");
JsonObject result = await client.DecideAsync("Route this ticket", questions);
```

The generic head's probabilities are not calibrated for a particular task; see
[Venn's limitations](https://github.com/markrussinovich/venn-vdm/blob/f10c2c9/docs/limitations.md).
