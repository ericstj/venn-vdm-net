# AGENTS.md

Operating guide for autonomously maintaining **Venn.Net** with agentic workflows. This file
defines what an agent may do, how it verifies its work, and how releases are cut. Humans gate
publishing; everything up to that point can be agent-driven.

## What this project is

A C# port of [Venn](https://github.com/markrussinovich/venn-vdm) vector decision models at
upstream commit `f10c2c9`. Unofficial, not affiliated with the upstream authors. Python is used
only to regenerate test oracles, never at runtime. The core `Venn.Net` package must stay pure
managed with no native dependency; native runtimes (ONNX Runtime, FAISS, LanceDB) belong in the
satellite packages.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/Venn.Net/` | The decision layer (pure managed). |
| `src/Venn.Net.EmbeddingGemma/` | ONNX Runtime readers. |
| `src/Venn.Net.Faiss/`, `src/Venn.Net.LanceDB/` | Native vector-store adapters. |
| `src/Venn.Net.Server/` | The `venn` .NET tool and HTTP server. |
| `tests/Venn.Net.Tests/` | xUnit tests. **This is the behavioral contract.** |
| `bench/` | BenchmarkDotNet suite, `results.md`, and the VennSpace-1 protocol. |
| `Directory.Build.props` | Shared version, signing and packaging settings. |
| `.github/workflows/ci.yml` | Build, test, pack, and tag-gated publish. |

## Verification (how an agent knows "green = correct")

- `dotnet test Venn.Net.sln -c Release` must pass. The test project downloads the pinned `venn-1`
  head and tokenizer.
- Checked-in oracle fixtures (`*_oracle.json`, `.npz`, `.pt`) were generated from upstream by the
  `gen_*.py` scripts and assert numerical parity. Do not loosen tolerances to make a test pass.
- Reader, upstream-interop, dataset and live adapter tests skip unless their environment variables
  are set (see the README). A skip is not a pass when the change touches that area; set the
  variables and run them.
- `dotnet format Venn.Net.sln --verify-no-changes` must be clean.
- **The C# tests are the textual contract for behavior.** When changing observable behavior,
  update the tests in the same PR.

## Issue intake → PR loop

An agent may pick up an issue when it can:

1. **Reproduce** it as a failing test under `tests/Venn.Net.Tests/`.
2. **Fix** the library so that test passes, without regressing the existing suite.
3. **Describe** the user-facing impact clearly in the PR title/description, which feeds
   GitHub's auto-generated release notes.

Rules:

- Every fix or feature ships with a test that fails before and passes after.
- Behavior should match upstream at the pinned commit; document intentional differences in the
  README's Scope section.
- Agents **open PRs**; they do **not** merge their own PRs and do **not** publish.
- Keep changes surgical; do not add native dependencies or Python runtime dependencies to `Venn.Net`.
- Comments describe the final state of the code, not the diff.

## Dependency hygiene

- Dependabot opens grouped weekly PRs for NuGet and GitHub Actions.
- A dependency PR is acceptable when `dotnet test -c Release` is green.
- For `System.Numerics.Tensors`, ONNX Runtime and SDK bumps, also run the benchmarks and compare
  against `bench/results.md`. Flag (do not silently merge) a clear regression.

## Release runbook

Releases are cut by pushing a `vX.Y.Z` tag, which triggers the publish step in `ci.yml`. CI sets
`VersionPrefix` from the tag. An agent may prepare a release PR; a human approves and
tags/publishes.

1. Decide the version per SemVer (public API changes ⇒ minor/major).
2. In `Directory.Build.props`, set `<VersionPrefix>` to the new version.
3. After the first release, set `<PackageValidationBaselineVersion>` in each library project to
   the **previous** released version so package validation diffs against it.
4. Open the release PR. After human review and merge, a human pushes the `vX.Y.Z` tag and
   publishes a GitHub release with auto-generated notes.

## Guardrails (hard limits — never cross)

- **Never** modify, print, exfiltrate, or commit a private signing key or the `NUGET_API_KEY`
  secret. `eng/Open.snk` is the shared open key and must not be replaced.
- **Never** push directly to `main` or force-push; **never** rewrite published history.
- **Never** publish to NuGet.org or push tags — that is a human action.
- **Never** commit model weights, datasets or benchmark caches (`.models/`, `models/`, `artifacts/`).
