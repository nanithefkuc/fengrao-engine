//! Unstable internal backend-observation hooks for `fengrao-engine` (`K5`).
//!
//! This facade is gated on the `internals` feature, changes reachability only,
//! and carries no `SemVer` compatibility guarantee. Production consumers should
//! rely exclusively on the stable modules (`semigroup`, `monomial`, `matrix`,
//! `outcome`, `params`, and `error`).

pub use fgf::Backend;
use fgf::FieldBuffer;

/// Returns the process-wide finite-field SIMD [`Backend`] resolved by `fgf`.
#[inline]
#[must_use]
pub fn active_backend() -> Backend {
    fgf::backend()
}

/// Returns the resolved [`Backend`] serving bulk row operations for finite field `F`.
#[inline]
#[must_use]
pub fn active_backend_for<F: FieldBuffer>() -> Backend {
    fgf::backend_for::<F>()
}

/// Returns the stable identifier string of [`active_backend`].
#[inline]
#[must_use]
pub fn active_tier_name() -> &'static str {
    fgf::backend().name()
}

/// Returns the stable identifier string of [`active_backend_for`].
#[inline]
#[must_use]
pub fn active_tier_name_for<F: FieldBuffer>() -> &'static str {
    fgf::backend_for::<F>().name()
}
