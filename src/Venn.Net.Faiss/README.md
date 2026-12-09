# Venn.Net.Faiss

[FAISS](https://github.com/facebookresearch/faiss) adapters for
[Venn.Net](https://www.nuget.org/packages/Venn.Net), using the community `Faiss.NET` binding.

> Unofficial community port. See the [project repository](https://github.com/ericstj/venn-vdm-net)
> for attribution.

## Installation

```pwsh
dotnet add package Venn.Net.Faiss --prerelease
```

## Usage

- `FaissOutcomeAdapter` implements `IOutcomeAdapter` over per-option FAISS partitions, for use
  with `OutcomeAdapterService`.
- `FaissAdapter.Batches()` streams pinned text vectors and outcomes from a reconstructable index.

Indexes must be reconstructable and use sequential IDs. Caller-owned indexes, IDs, outcomes and
metadata must stay aligned, and callers must serialize reads and writes. Outcome filters rebuild an
exact eligible subset before search; float16 exact-key overrides use caller-supplied key-to-position
maps.

`Faiss.NET.Native` is a native dependency and is currently prerelease, so this package is too.
