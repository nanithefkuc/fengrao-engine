//! Unified quotient-relative $R$-dimensional affine Sakata BMS + majority voting
//! over [`order_domain::quotient::AffineQuotient`].
//!
//! This module implements missing-syndrome completion and bounded-distance
//! error-and-erasure decoding for multivariate evaluation codes defined on a
//! zero-dimensional quotient `F_q[x_0, ..., x_{R-1}] / I` (`R >= 1`),
//! including Reed–Muller codes, hyperbolic codes, and general affine-variety
//! codes under `Lex`, `GradedLex`, and positively `Weighted` monomial orders.
//!
//! Both error and total footprints stay strictly inside the standard monomial
//! grid $\Delta(I)$, while exterior corners $\sigma \in \operatorname{ext}_1(\Delta(I))$
//! remain statically fixed to $x^\sigma - \operatorname{NF}_I(x^\sigma) \in I$.
//! All steady-state `*_into` entry points operate exclusively inside caller-owned
//! pre-allocated workspaces ([`CompleterWorkspace`] / [`Workspace`]) with zero
//! heap allocations.

mod basis;
mod bms;
mod completer;
mod decoder;
mod validate;
mod workspace;

pub use basis::MonomialBasis;
pub use completer::Completer;
pub use decoder::Decoder;
pub use workspace::{CompleterWorkspace, Workspace};
