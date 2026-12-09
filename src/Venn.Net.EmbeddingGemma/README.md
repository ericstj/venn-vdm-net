# Venn.Net.EmbeddingGemma

EmbeddingGemma 2 text, image and audio readers for [Venn.Net](https://www.nuget.org/packages/Venn.Net),
running the pinned ONNX export through ONNX Runtime. Produces the 768-dimensional `venn-1`
classification vectors the decision layer expects.

> Unofficial community port. See the [project repository](https://github.com/ericstj/venn-vdm-net)
> for attribution.

## Installation

```pwsh
dotnet add package Venn.Net.EmbeddingGemma
```

## Requirements

.NET 10 and ONNX Runtime (CPU), which comes with the `Microsoft.ML.OnnxRuntime` dependency for
win-x64, win-arm64, linux-x64, linux-arm64 and osx-arm64. The model files below are downloaded
separately.

## Getting the model

Run `venn download-embedder` (from the `Venn.Net.Server` tool), or place these files in a directory:

| File | Source |
| --- | --- |
| `tokenizer.model` | `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e` |
| `onnx/model.onnx`, `onnx/model.onnx_data` | `onnx-community/embeddinggemma-2-ONNX` @ `daa72c51243991dfcaf9f9137d2c573d8f7790c0` (~1.1 GB) |
| `onnx/vision_encoder.onnx`, `onnx/vision_encoder.onnx_data` | Same revision; only for images (~671 MB) |
| `onnx/audio_encoder.onnx`, `onnx/audio_encoder.onnx_data` | Same revision; only for audio (~1.17 GB) |

## Text

```csharp
using VennNet;

using var reader = EmbeddingGemmaReader.Load(@"C:\models\embeddinggemma-2-onnx");
float[] vector = reader.Encode("I cannot sign in");
float[][] vectors = reader.EncodeBatch(tickets);

var venn = new VennTextService(VennModel.Load(@"C:\models\venn-1"), reader);
DecisionResult answer = await venn.ChoiceAsync("I cannot sign in", "Who owns this ticket?",
[
    new VennTextOption("account", "Login or access issues"),
    new VennTextOption("billing", "Payments and invoices"),
]);
```

- `EmbeddingGemmaReader` implements `Microsoft.Extensions.AI`
  `IEmbeddingGenerator<string, Embedding<float>>`.
- The classification prompt is the default. Similarity and clustering prompts are available
  but should not be mixed with classification vectors.
- `EncodeBatch` sorts by length and runs right-padded batches (32 texts and 256 padded tokens by
  default); results return in input order.
- Texts longer than 32,768 characters or 8,192 tokens are rejected.
- `CreateSessionOptions` returns the default ONNX Runtime settings; pass your own to `Load`.

## Images

```csharp
using var imageReader = EmbeddingGemmaImageReader.Load(@"C:\models\embeddinggemma-2-onnx");
// rgb holds count contiguous uint8 RGB frames of the same height and width.
float[][] vectors = imageReader.EncodeFrames(rgb, count, height, width, ImageRepresentation.Thirds70);
VectorTag tag = EmbeddingGemmaImageReader.Tag(ImageRepresentation.Thirds70);
```

`Image70` and `Image280` embed whole frames; `Thirds70` embeds left, center and right fields and
concatenates them. Batches are limited to 128 frames, four million pixels per frame and 64 MB.

## Audio

```csharp
using var audioReader = EmbeddingGemmaAudioReader.Load(@"C:\models\embeddinggemma-2-onnx");
float[] vector = audioReader.EncodeWav(wavBytes);
```

Accepts mono 16 kHz PCM or IEEE-float WAV up to 30 seconds per clip and 6 MB per batch.
Log-mel preprocessing runs in managed code.

## Fidelity

The ONNX reader is numerically close to the pinned PyTorch reader for text, image and audio inputs.
The API's default image representation uses the same 280-token image budget as upstream.
