# Benchmarks

## How to Read These Results
- Host order: `Willow Cove / Golden Cove` (`-` means not supported or not applicable).
- Direction: lower latency (`µs`) is better.
- Units are in column headers only; main tables report medians across rounds.
- Geometry & accounting: every single-frame benchmark measures end-to-end
  steady-state decoding (`decode_into`) of a packed corrupted word into a
  pre-allocated `Workspace` (including syndrome extraction, Sakata BMS / HLP
  majority voting, locator root finding, `gfm::dense::Ple` error-value solving,
  full-check verification, and in-place correction). Batch rows measure 32
  corrupted frames decoded sequentially (`decode_batch_into`, single core) and
  in parallel (`decode_batch_par_into`, unpinned host Rayon pool) using
  pre-allocated workspaces.
- Reproduction: run `fengrao-engine`'s Criterion suite under `etale-bench`
  pinned to `ETALE_CORE` via `just bench save [semigroup|monomial|matrix|batch]`
  and `just bench compare [name]`.

## Hosts & Provenance

| Host | Microarchitecture | CPU | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- | --- |
| Willow Cove | Willow Cove | Intel Core i5-1135G7 | `v4x` | Arch Linux, Linux 7.2.7 | 1.100.1 | 0.1.0 |
| Golden Cove | Golden Cove | Intel Core i7-12700K | `v3_gfni_crypto` | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 | 0.1.0 |

| Setting | Value |
| --- | --- |
| Dependencies | `fgf` 4.5.1, `gfm` 2.3.0, `poly-ring` 2.5.0, `order-domain` 0.1.1, `polymat` 1.1.2, `butterfly-fft` 2.1.0, `rayon` 1.12.0, Criterion 0.8.2 |
| Build | `--all-features`, `lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS` |
| Isolation | Exclusive host benchmark lock (`etale-bench`); single-core rows pinned to an isolated core (`3` on Willow Cove, `8` on Golden Cove) with `setarch -R` and `RAYON_NUM_THREADS=1`; parallel `par_32` rows run under exclusive lock with `--no-pin` |
| Resolved `fgf` backends | `GF(256)`: `V4x` on Willow Cove, `V3GfniCrypto` on Golden Cove; prime fields (`F_2`, `F_7`): `V4x` on Willow Cove, `V3` on Golden Cove; sub-byte binary fields (`GF(16)`, `GF(64)`): `Scalar` on both hosts |
| Criterion self-suite | Median of 3 consecutive `--quick --noplot` rounds per host |

## Criterion Self-Suite (`benches/{semigroup,monomial,matrix,batch}.rs`)

| Benchmark | Engine / Code | Parameters | Latency (µs) |
| --- | --- | --- | ---: |
| `semigroup/hermitian_gf16_n64_t6/apery_decode` | Semigroup Apéry-Hankel, Hermitian over `GF(16)` | $n = 64$, $g = 6$, $m = 24$, $t = 6$ | 82.44 / 38.10 |
| `semigroup/hermitian_gf64_n512_t16/apery_decode` | Semigroup Apéry-Hankel, Hermitian over `GF(64)` | $n = 512$, $g = 28$, $m = 96$, $t = 16$ | 873.1 / 416.7 |
| `semigroup/rs_gf256_n255_t16/apery_decode` | Semigroup Apéry-Hankel, `RS(255, 223)` over `GF(256)` | $n = 255$, $g = 0$, $m = 32$, $t = 16$ | 15.54 / 7.862 |
| `monomial/rm2_1_4_n16_t3/sakata_decode` | Monomial 4D Sakata BMS, `RM_2(1, 4)` over `F_2^4` | $n = 16$, $d_{\mathrm{FR}} = 8$, $t = 3$ | 14.40 / 6.837 |
| `monomial/hyperbolic_f7_n49_t4/sakata_decode` | Monomial 2D Sakata BMS, hyperbolic over `F_7^2` | $n = 49$, $d_{\mathrm{FR}} = 9$, $t = 4$ | 29.48 / 14.31 |
| `matrix/wb_rs_gf256_n32_t4/hlp_wb_decode` | Matrix WB HLP, `RS(32, 24)` over `GF(256)` | $n = 32$, $d_{\mathrm{FR}} = 9$, $t = 4$ | 16.13 / 8.311 |
| `matrix/wb_hyperbolic_f7_n49_t3/hlp_wb_decode` | Matrix WB HLP, hyperbolic `10x10` prefix over `F_7^2` | $n = 49$, $d_{\mathrm{FR}} = 7$, $t = 3$ | 16.11 / 7.693 |
| `batch/hermitian_gf16_n64_t6_x32/seq_32` | Semigroup Apéry-Hankel, 32-frame batch (single core) | 32 × ($n = 64$, $g = 6$, $t = 6$) | 2,634 / 1,225 |
| `batch/hermitian_gf16_n64_t6_x32/par_32` | Semigroup Apéry-Hankel, 32-frame batch (Rayon `--no-pin`) | 32 × ($n = 64$, $g = 6$, $t = 6$) | 747.8 / 312.6 |

## Out-of-Tree Competitor Audit

No direct non-copyleft competitor library was found covering positive-genus
one-point AG Sakata/Feng–Rao decoding, $R$-dimensional affine quotient Sakata
BMS over arbitrary finite fields, and general weakly-well-behaving HLP order-table
decoding. Existing academic and computer-algebra implementations (such as
SageMath, SINGULAR, GAP/GUAVA, and CodingLib) are copyleft-licensed and are
excluded from this repository (`U5`, `B4`).

## Stability & Caveats

- Every benchmark cell except `matrix/wb_rs_gf256_n32_t4/hlp_wb_decode` on
  Golden Cove (4.6% spread across 3 rounds) had round-to-round min–max spread
  below 2.3% across all 3 interleaved rounds on both hosts.
- `batch/hermitian_gf16_n64_t6_x32/par_32` achieved a **3.52×** speedup on
  Willow Cove and **3.92×** speedup on Golden Cove over `seq_32` with zero
  steady-state heap allocations across worker threads (verified in
  `tests/zero_alloc.rs`).
- `Cargo.lock` resolves `fgf` `4.5.1` via `butterfly-fft` `2.1.0`. Because
  `fgf` `4.5.1` dispatches `GF(256)` `ops::dot_product` unconditionally to SIMD
  even on 1–4 byte slices (`nanithefkuc/fgf#242`), `fengrao-engine` routes
  inner products below 16 bytes through an inlined scalar helper
  (`dot_product_fast`, outlining `ops::dot_product` behind `#[inline(never)]`).
  In interleaved 3-round pairs against `7775445` (`fgf` `4.5.0`), the residual
  delta on `matrix/wb_rs_gf256_n32_t4/hlp_wb_decode` is `+4.6%` on Willow Cove
  (`15.42` → `16.13` µs) and `+7.2%` on Golden Cove (`7.749` → `8.311` µs, down
  from `+61.1%` / `+72.3%` without the workaround); `matrix/wb_hyperbolic_f7_n49_t3/hlp_wb_decode`
  is `+1.1%` (`15.94` → `16.11` µs) / `+1.4%` (`7.588` → `7.693` µs).
- `fengrao-engine` enforces `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`;
  hot-path measurements include zero steady-state heap allocations.
