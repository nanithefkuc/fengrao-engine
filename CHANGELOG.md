# Changelog

Notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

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
