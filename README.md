> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# `fengrao-engine` — Order-Domain Feng–Rao, Sakata & HLP Decoding Engine

`fengrao-engine` is the Layer 3 order-domain missing-syndrome completion and
bounded-distance error+erasure decoding engine of the `etale` ecosystem:
`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, Edition 2024, MSRV `1.93`,
MIT-licensed, generic over every `fgf::FieldBuffer` finite field (binary
fields, prime fields, and extensions).

## Scope

- **`semigroup` (1D numerical semigroups / one-point AG codes):**
  O'Sullivan/Sakata Apéry-Hankel fast path and General CSR fallback over
  `order_domain::semigroup::SemigroupAlgebra<F>`, supporting arbitrary positive
  genus, non-symmetric semigroups, non-unit leading terms, improved Feng–Rao
  check masks, erasure seeding, minimal locator synthesis (`LocatorBasis`), and
  zero-allocation batch decoding.
- **`monomial` (unified $R$-dimensional affine quotients, `R >= 1`):**
  Quotient-relative $R$-D Sakata BMS and Feng–Rao majority voting over
  `order_domain::quotient::AffineQuotient<F, R>` (Reed–Solomon, Reed–Muller,
  hyperbolic, and Gröbner-quotient codes) with modulo-$I$ shifted-tail
  reduction and minimal interior locator synthesis (`MonomialBasis`).
- **`matrix` (general order-table HLP voting):**
  Høholdt–van Lint–Pellikaan (HLP) majority voting over
  `order_domain::bounds::OrderTable<F>`, dispatching automatically between
  `WellBehaving` incremental Schur-complement LU and `WeaklyWellBehaving`
  exact local prefix-rank $(R1)+(R2)$ echelon, with construction-time spanning
  certificate and direct reconstruction fallback.
- **Zero-allocation steady state & transactional guarantees:**
  Pre-allocated opaque workspaces (`CompleterWorkspace`, `Workspace`) with
  pre-warmed `gfm::dense::Ple` solver ladders; every returned `Ok` verifies
  `2 * unflagged_errors + erasures < d_FR` and all known syndromes, and every
  `Err(DecodingFailed)` leaves caller buffers unmodified.

## Quick Example

```rust
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};

type Gf8 = FiniteField<2, 8, BinaryPoly<AES>>;

let od = OdLimits::default();
let sg = NumericalSemigroup::new(&[1], 6, od)?;
let rels = AperyRelations::<Gf8>::new(&sg, &[], od)?;
let alg = SemigroupAlgebra::from_apery(sg, rels, od)?;
let checks = CheckMask::contiguous(6)?;
let xs: Vec<Elem<Gf8>> = (1..=16u128)
    .map(|i| Elem::<Gf8>::from_index(i).unwrap())
    .collect();
let eval = EvaluationTable::from_apery_values(&alg, &xs, &[], od)?;

let dec = semigroup::Decoder::new(alg, checks, eval, Limits::default())?;
let mut ws = dec.workspace()?;
let mut elems = vec![Elem::<Gf8>::ZERO; 16];
elems[3] = Elem::<Gf8>::from_index(7).unwrap();
elems[11] = Elem::<Gf8>::from_index(42).unwrap();
let mut word = vec![0u8; 16 * Gf8::BYTES];
ops::pack::<Gf8>(&mut word, &elems);

let out = dec.decode_into(&mut word, &mut ws)?;
assert_eq!(out.positions(), &[3, 11]);
assert!(word.iter().all(|&b| b == 0));
# Ok::<(), Box<dyn core::error::Error>>(())
```

## Features

| Feature | Effect |
| --- | --- |
| `default` | Enables `std` and `simd` |
| `std` | Forwards `*/std` to `fgf`, `gfm`, `poly-ring`, and `order-domain`; without defaults, `#![no_std]` + `alloc` |
| `simd` | Implies `std`; forwards `*/simd` to dependencies |
| `simd512` | Implies `simd`; forwards `*/simd512` to dependencies |
| `parallel` | Implies `std`; enables Rayon-backed `decode_batch_par_into` and `decode_batch_with_erasures_par_into` |
| `internals` | Visibility-only unstable backend-verification facade; activates no dependencies |

## License

MIT — see [LICENSE](LICENSE).
