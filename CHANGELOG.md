# Changelog

Notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-21

### Changed

- Switched `order-domain` and dev-dependency `funcfield` from `v0.1.0` git tags
  to crates.io `0.1.1` caret floors, and refreshed `Cargo.lock` to resolve
  `fgf 4.5.1`, `gfm 2.3.0`, `poly-ring 2.5.0`, `polymat 1.1.2`, and
  `butterfly-fft 2.1.0` (#1).
- Fused unknown-stage Apéry–Hankel relation tails, voting, and syndrome-table
  finalization into a single pass, reused cached base discrepancies in BMS
  updates, and narrowed Apéry polynomial copies/zeroing to the active prefix
  (#1).
- Cached inverted witness discrepancies (`discrep_inv`) in monomial Sakata BMS
  to avoid repeated field inversions during cancellation (#1).
- Cached active row slices, column-prefix echelon bases, and locator transform
  state across consecutive rows in matrix `WeaklyWellBehaving` completion and
  root location (#1).
- Added an internal `dot_product_fast` helper keeping inner products below
  16 bytes on an inlined scalar loop (delegating wider rows to
  `fgf::ops::dot_product`) to work around short-slice `GF(256)` dispatch
  overhead reported in `nanithefkuc/fgf#242` (#1).

## [0.1.0] - 2026-12-20

### Added

- Initial `fengrao-engine` crate implementing order-domain missing-syndrome
  completion and bounded-distance error+erasure decoding over any
  `fgf::FieldBuffer` finite field (`no_std` + `alloc`, `#![forbid(unsafe_code)]`).
- `semigroup` engine (`Completer`, `Decoder`, `CompleterWorkspace`,
  `Workspace`, `LocatorBasis`): 1D numerical-semigroup Sakata BMS and Feng–Rao
  majority voting with O'Sullivan/Sakata Apéry-Hankel fast path and General CSR
  fallback, unified stopping horizon $u_{\min}$, non-unit leading-coefficient
  support, Apéry generator reconstruction for truncated one-point evaluation
  tables, and erasure seeding.
- `monomial` engine (`Completer`, `Decoder`, `CompleterWorkspace`,
  `Workspace`, `MonomialBasis`): unified quotient-relative $R$-dimensional
  affine Sakata BMS and Feng–Rao majority voting (`R >= 1`) with modulo-$I$
  shifted-tail reduction and minimal interior locator basis synthesis.
- `matrix` engine (`Completer`, `Decoder`, `CompleterWorkspace`, `Workspace`):
  general `OrderTable` HLP majority voting dispatching automatically between
  `WellBehaving` incremental Schur-complement LU and `WeaklyWellBehaving`
  exact local prefix-rank $(R1)+(R2)$ echelon, with construction-time spanning
  certificate and direct reconstruction fallback.
- Pre-allocated zero-steady-state-allocation workspaces with pre-warmed
  `gfm::dense::Ple` solver ladders, sequential and optional Rayon-parallel
  batch decoding (`decode_batch[_with_erasures][_par]_into`), mandatory
  bounded-distance and full-check verification, and transactional untouched-word
  failure guarantees.
