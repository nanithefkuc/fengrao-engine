#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation
)]

//! Order-domain missing-syndrome completion and Feng–Rao / Sakata / HLP
//! bounded-distance decoding engine over finite fields (`#![no_std]` + `alloc`,
//! `#![forbid(unsafe_code)]`).
//!
//! `fengrao-engine` is a Layer 3 decoding engine mediating algebraic-geometry
//! and multivariate order-domain codes exclusively through
//! [`order_domain`](https://github.com/nanithefkuc/order-domain) structures
//! over any [`fgf::FieldBuffer`] finite field (binary towers, prime fields,
//! and odd-characteristic extensions):
//!
//! - [`semigroup`]: O'Sullivan numerical-semigroup Berlekamp–Massey–Sakata
//!   (BMS) with closed-form majority voting over an Apéry block-Hankel layout
//!   plus a general generator-CSR fallback.
//! - [`monomial`]: Unified quotient-relative $R$-dimensional affine Sakata
//!   BMS + majority voting over [`order_domain::quotient::AffineQuotient`].
//! - [`matrix`]: Høholdt–van Lint–Pellikaan (HLP) incremental Schur-complement
//!   LU majority voting for well-behaving tables and exact local prefix-rank
//!   majority voting for weakly well-behaving tables, with direct full-rank
//!   reconstruction fallback.
//! - [`outcome`], [`params`], [`error`]: Shared completion/decoding outcomes,
//!   resource ceilings, and typed error classification (`A1`, `A3`).
//!
//! # Quick Example
//!
//! ```
//! use fengrao_engine::params::Limits;
//! use fengrao_engine::semigroup::Decoder;
//! use fgf::binary::{AES, Polynomial};
//! use fgf::{Elem, FieldElem, FiniteField, ops};
//! use order_domain::bounds::CheckMask;
//! use order_domain::eval::EvaluationTable;
//! use order_domain::params::Limits as OdLimits;
//! use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};
//!
//! type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
//!
//! let od = OdLimits::default();
//! let sg = NumericalSemigroup::new(&[1], 6, od)?;
//! let rels = AperyRelations::<Gf8>::new(&sg, &[], od)?;
//! let alg = SemigroupAlgebra::from_apery(sg, rels, od)?;
//! let xs: Vec<Elem<Gf8>> = (1..=15u128)
//!     .map(|i| Elem::<Gf8>::from_index(i).expect("valid element"))
//!     .collect();
//! let eval = EvaluationTable::from_apery_values(&alg, &xs, &[], od)?;
//! let checks = CheckMask::contiguous(6)?;
//!
//! let decoder = Decoder::new(alg, checks, eval, Limits::default())?;
//! let mut ws = decoder.workspace()?;
//! let mut word = vec![0u8; 15];
//! // Inject 3 errors (d_FR = 7 => t_max = 3) into the all-zero codeword.
//! let mut elems = vec![Elem::<Gf8>::ZERO; 15];
//! elems[2] = Elem::<Gf8>::from_index(0x53).expect("e");
//! elems[7] = Elem::<Gf8>::from_index(0xa1).expect("e");
//! elems[13] = Elem::<Gf8>::from_index(0x19).expect("e");
//! ops::pack::<Gf8>(&mut word, &elems);
//!
//! let outcome = decoder.decode_into(&mut word, &mut ws)?;
//! assert_eq!(outcome.positions(), &[2, 7, 13]);
//! assert!(word.iter().all(|&b| b == 0));
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```

extern crate alloc;

pub mod error;
pub mod matrix;
pub mod monomial;
pub mod outcome;
pub mod params;
pub mod semigroup;

#[cfg(feature = "internals")]
pub mod internals;

pub(crate) mod batch;
pub(crate) mod erasure;
pub(crate) mod evaluate;
pub(crate) mod geometry;
pub(crate) mod identity;
pub(crate) mod locate;
