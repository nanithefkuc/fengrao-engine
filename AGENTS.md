# AGENTS.md — `fengrao-engine`

Crate-local operating guide for `fengrao-engine` (shared ecosystem rules live
in root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Public measurements:** `BENCHMARKS.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

## Scope & Tooling Quick Start

`fengrao-engine` is the Layer 3 order-domain missing-syndrome completion and
bounded-distance decoding engine of the `etale` ecosystem (`#![no_std]` +
`alloc`, `#![forbid(unsafe_code)]`, Edition 2024, MSRV `1.93`, generic over
every `fgf::FieldBuffer` finite field). It consumes algebraic geometry and
order-domain structures from `order-domain` and provides three orthogonal
decoding engines behind pre-allocated zero-steady-state-allocation workspaces:

- `semigroup`: 1D numerical-semigroup Sakata BMS + Feng–Rao majority voting
  over `SemigroupAlgebra<F>` (O'Sullivan/Sakata Apéry-Hankel fast path and
  General CSR fallback).
- `monomial`: Unified quotient-relative $R$-dimensional affine Sakata BMS +
  Feng–Rao majority voting over `AffineQuotient<F, R>` (`R >= 1`).
- `matrix`: General order-table Høholdt–van Lint–Pellikaan (HLP) majority
  voting over `OrderTable<F>` (`WellBehaving` incremental Schur-complement LU
  and `WeaklyWellBehaving` exact local prefix-rank echelon, with spanning
  certificate and direct reconstruction fallback).

Curve/function-field construction, code-framing wrappers (`ag-codes`), list
decoding (`gs-engine`), and SIMD kernels (`fgf`/`gfm`) stay out of this crate.

Run all build, test, and benchmark commands on a remote compute node (`U1`):

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` / `just test tiers-strict` — host
  tests, `TIERS` sweep, or fail-closed strict sweep (`FENGRAO_ENGINE_REQUIRE_TIER`).
- `just validate` / `just validate <check>` — full PR gate or single check.
- `just api-update` — regenerate committed `api/` inventory (authorized API changes only).
- `just bench save [name]` / `just bench compare [name]` — run Criterion benches under `etale-bench` pinned to `ETALE_CORE`.
- `just release-preflight <X.Y.Z> [BASE]` — advisory audit of `release:*` Issues/PRs (`U9`).

## Closed Public Module Surface (`A1`, `A2`, `K5`)

Zero root re-exports; flat module-named parent files (no `mod.rs`); one
canonical path per item; single `internals` facade (`K5`).

| Module | Canonical Public Surface |
| --- | --- |
| `error` | `Error` (`#[non_exhaustive]`, 8 variants) |
| `params` | `Limits`, `DEFAULT_MAX_HORIZON`, `DEFAULT_MAX_WORKSPACE_BYTES` |
| `outcome` | `Completion<'a, F>`, `DecodeOutcome<'a, F>`, `DecodeReport` |
| `semigroup` | `Completer<F>`, `Decoder<F>`, `CompleterWorkspace<F>`, `Workspace<F>`, `LocatorBasis<'a, F>` |
| `monomial` | `Completer<F, R>`, `Decoder<F, R>`, `CompleterWorkspace<F, R>`, `Workspace<F, R>`, `MonomialBasis<'a, F, R>` |
| `matrix` | `Completer<F>`, `Decoder<F>`, `CompleterWorkspace<F>`, `Workspace<F>` |
| `internals` | Feature-gated (`internals`) unstable facade (`K5`): `active_backend_for`, `active_backend_name` |

## Error Classification (`A3`)

- **`E1`:** `F: fgf::FieldBuffer`, const arity `const R: usize` (`R >= 1`),
  engine-specific opaque workspace types, `Send + Sync` bounds on parallel batch APIs.
- **`E2`:** None.
- **`E3` (contextual `#[track_caller]` panic before mutating caller output):**
  mismatched workspace provenance token (`EngineToken`), wrong `known_syndromes`
  length, wrong packed `word` byte length, out-of-range or duplicate erasure
  coordinate, or mismatched batch slice lengths (`words`, `erasures`,
  `workspaces`, `outcomes`) / duplicate `word` buffers.
- **`E4` (`Result<_, error::Error>`):** `GeometryOverflow`, `ReserveFailed`,
  `ResourceLimit`, `InsufficientHorizon`, `InvalidCheckMask`,
  `InvalidEvaluationTable`, `TooManyErasures`, `DecodingFailed`.
- **Normal outcomes:** zero-error words (`error_count() == 0`), zero-magnitude
  erased coordinates (canonicalized in `word`, counted in `erasures()`, omitted
  from `positions()`), `d_FR == 1` zero-radius decoders accepting zero-syndrome words.

## Feature Matrix & Domain Guarantees

Published dependencies use three-component SemVer caret floors (`fgf`, `gfm`,
`poly-ring`, optional `rayon`; dev-only `criterion`) with zero `=` pins (`U4`);
`order-domain` (`v0.1.0`) and dev-dependencies `funcfield` (`v0.1.0`) and
`wchannel` (`v0.2.0`) use released git tags. Features: `default = ["std", "simd"]`,
`std`, `simd`, `simd512`, `parallel = ["std", "dep:rayon"]`, `internals = []`.

- **Characteristic-exact:** Never assume char 2; never invert zero; handle
  non-unit leading coefficients (`c_lead != 1`) and noncanonical prime-field
  zero lanes explicitly.
- **Transactional failure & verification:** On `Err(DecodingFailed)`, caller
  `word` slices are guaranteed completely untouched. Every returned `Ok`
  enforces `2 * unflagged_errors + erasures < d_FR` and verifies every known
  syndrome in `CheckMask`.
- **Zero steady-state allocation (`A4`):** All hot completion, synthesis,
  single-frame, and batch (sequential and Rayon parallel) paths operate purely
  on pre-allocated workspaces and pre-warmed `gfm::dense::Ple` solver buckets
  (proven under a global atomic counting allocator in `tests/zero_alloc.rs`).
- **Safety & coverage (`K1`, `U7`):** `src/`, `benches/`, and all tests except
  `tests/zero_alloc.rs` enforce `#![forbid(unsafe_code)]`; `TIERS="v3_gfni_crypto v3 v2 scalar"`,
  `COV_MIN=95`, `COV_IGNORE=""`.
