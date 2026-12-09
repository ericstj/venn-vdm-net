# Benchmark results

Captured 2026-12-01 with BenchmarkDotNet v0.15.8 on .NET 10.0.15, Windows 11,
13th Gen Intel Core i7-13800H (14 cores, 20 logical), single process, CPU only.
Regenerate with:

```pwsh
dotnet run -c Release --project bench/Venn.Net.Benchmarks -- --filter '*'
```

Synthetic inputs come from `Synthetic.cs`, which `python/bench.py` shares to time the matching
upstream operations. Compare timings cautiously: training paths are not feature-equivalent, the
outcome benchmark compares a .NET decision with an upstream FAISS search, and reader results depend
on ONNX Runtime versions and thread settings.

## Generic head

768-d states, three-option prepared Choice question.

| Method | States | Mean | Allocated |
| --- | ---: | ---: | ---: |
| `LogitsBatch` | 1 | 18.68 μs | 104 B |
| `LogitsBatch` | 64 | 294.94 μs | 3,175 B |
| `LogitsBatch` | 10,000 | 18.37 ms | 14,745 B |

## Outcome store

| Method | Cases | Mean | Allocated |
| --- | ---: | ---: | ---: |
| `Decide` | 10,000 | 1.485 ms | 8.23 KB |
| `Decide` | 100,000 | 9.189 ms | 18.82 KB |

## Geometric decisions

| Method | Mean | Allocated |
| --- | ---: | ---: |
| `NearestReference` | 2.072 ms | 246.46 KB |
| `SetMembership` | 9.666 ms | 6,299.21 KB |
| `KnnOutliers` | 11.375 ms | 9,331.59 KB |

## Training

| Method | Mean |
| --- | ---: |
| `LinearFit` | 79.94 ms |
| `ResidualFit` | 79.80 ms |
| `BilinearFit` | 199.81 ms |

## Text reader

EmbeddingGemma 2 full-precision ONNX on CPU.

| Method | Mean | Allocated |
| --- | ---: | ---: |
| `EncodeShort` | 25.89 ms | 5.66 KB |
| `Encode32Loop` | 3,356.12 ms | 612.27 KB |
| `EncodeBatch32` | 3,258.51 ms | 598.63 KB |
