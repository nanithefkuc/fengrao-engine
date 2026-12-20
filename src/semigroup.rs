//! O'Sullivan numerical-semigroup Berlekamp–Massey–Sakata (BMS) + closed-form
//! majority voting over Apéry block-Hankel and general generator-CSR semigroup
//! algebras (`C5-A`, `C8`, `C9`, `C10`).
//!
//! Automatically runs the L1-resident Apéry block-Hankel engine whenever
//! [`order_domain::semigroup::SemigroupAlgebra::apery_relations`] is present,
//! and falls back cleanly to the general generator-CSR engine otherwise.

mod apery_hankel;
mod basis;
mod completer;
mod decoder;
mod general_csr;
mod validate;
mod workspace;

pub use basis::LocatorBasis;
pub use completer::Completer;
pub use decoder::Decoder;
pub use workspace::{CompleterWorkspace, Workspace};
