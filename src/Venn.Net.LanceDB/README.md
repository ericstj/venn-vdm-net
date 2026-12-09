# Venn.Net.LanceDB

[LanceDB](https://lancedb.com) adapters for [Venn.Net](https://www.nuget.org/packages/Venn.Net),
using the community LanceDB binding.

> Unofficial community port. See the [project repository](https://github.com/ericstj/venn-vdm-net)
> for attribution.

## Installation

```pwsh
dotnet add package Venn.Net.LanceDB
```

## Requirements

.NET 10 and the native LanceDB library from the `LanceDB` package (win-x64, linux-x64 and
osx-arm64).

## Usage

```csharp
var adapter = new LanceDBOutcomeAdapter(table, tag); // id, vector, option and outcome columns
var service = new OutcomeAdapterService(adapter);
```

- `LanceDBOutcomeAdapter` implements `IOutcomeAdapter` with prefiltered L2 queries, checking out
  the latest table version before each read. Exact-key overrides are not supported.
- `LanceDBAdapter.Batches()` streams Arrow batches of float32 or float64 vectors with string,
  Boolean or numeric outcomes.

The caller owns the table and must serialize searches with writes and checkouts. Synchronous members
block on the binding's async API. The binding ships native libraries for Windows x64, Linux x64 and
macOS arm64.
