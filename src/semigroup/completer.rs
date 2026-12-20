//! Numerical-semigroup missing-syndrome completer and locator-ideal synthesizer.

use core::fmt;

use fgf::{Elem, FieldBuffer};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::semigroup::SemigroupAlgebra;

use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::all_syndromes_zero;
use crate::geometry::assert_known_len;
use crate::identity::{EngineToken, assert_same_token};
use crate::outcome::Completion;
use crate::params::Limits;

use super::basis::LocatorBasis;
use super::validate::{ABSENT, SemigroupPlan, build_plan};
use super::workspace::{BackendWorkspace, CompleterWorkspace};

/// Shared immutable core owned by both [`Completer`] and [`super::Decoder`].
pub(crate) struct SemigroupCore<F: FieldBuffer> {
    algebra: SemigroupAlgebra<F>,
    checks: CheckMask,
    designed_distance: usize,
    limits: Limits,
    plan: SemigroupPlan<F>,
}

impl<F: FieldBuffer> Clone for SemigroupCore<F> {
    fn clone(&self) -> Self {
        Self {
            algebra: self.algebra.clone(),
            checks: self.checks.clone(),
            designed_distance: self.designed_distance,
            limits: self.limits,
            plan: self.plan.clone(),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for SemigroupCore<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SemigroupCore")
            .field("horizon", &self.algebra.horizon_count())
            .field("checks", &self.checks.check_count())
            .field("designed_distance", &self.designed_distance)
            .field("limits", &self.limits)
            .field("plan", &self.plan)
            .finish()
    }
}

impl<F: FieldBuffer> SemigroupCore<F> {
    pub(crate) fn new(
        algebra: SemigroupAlgebra<F>,
        checks: CheckMask,
        limits: Limits,
    ) -> Result<Self, Error> {
        let (designed_distance, plan) = build_plan(&algebra, &checks, limits)?;
        Ok(Self {
            algebra,
            checks,
            designed_distance,
            limits,
            plan,
        })
    }

    #[inline]
    pub(crate) const fn algebra(&self) -> &SemigroupAlgebra<F> {
        &self.algebra
    }

    #[inline]
    pub(crate) const fn check_mask(&self) -> &CheckMask {
        &self.checks
    }

    #[inline]
    pub(crate) const fn designed_distance(&self) -> usize {
        self.designed_distance
    }

    #[inline]
    pub(crate) const fn max_errors(&self) -> usize {
        self.designed_distance.saturating_sub(1) / 2
    }

    #[inline]
    pub(crate) const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    pub(crate) const fn plan(&self) -> &SemigroupPlan<F> {
        &self.plan
    }

    #[inline]
    pub(crate) fn known_pos_of_basis_index(&self, idx: usize) -> Option<usize> {
        self.plan
            .known_pos_of_stage()
            .get(idx)
            .copied()
            .filter(|&pos| pos != ABSENT)
    }

    #[inline]
    pub(crate) fn syndrome_at_index(&self, ws: &CompleterWorkspace<F>, idx: usize) -> Elem<F> {
        match (&self.plan, &ws.backend) {
            (SemigroupPlan::Apery(plan), BackendWorkspace::Apery(ap_ws)) => {
                ap_ws.syndrome_at_index(plan, idx)
            }
            (SemigroupPlan::GeneralCsr(_), BackendWorkspace::GeneralCsr(csr_ws)) => {
                csr_ws.syndrome_at_index(idx)
            }
            _ => unreachable!("workspace token guarantees matching backend"),
        }
    }

    /// Execute syndrome completion (and optional locator basis materialization)
    /// into `ws` with zero steady-state heap allocations.
    pub(crate) fn run_completion(
        &self,
        known_syndromes: &[Elem<F>],
        ws: &mut CompleterWorkspace<F>,
        want_basis: bool,
    ) -> Result<(), Error> {
        if all_syndromes_zero(known_syndromes) {
            ws.completed_syndromes.clear();
            ws.completed_syndromes
                .resize(self.algebra.horizon_count(), Elem::<F>::ZERO);
            ws.footprint_indices.clear();
            if want_basis {
                ws.basis_storage
                    .set_trivial(self.algebra.semigroup().apery_set());
            }
            return Ok(());
        }

        let t_max = self.max_errors();
        if t_max == 0 {
            return Err(Error::DecodingFailed);
        }

        match (&self.plan, &mut ws.backend) {
            (SemigroupPlan::Apery(plan), BackendWorkspace::Apery(ap_ws)) => {
                ap_ws.init_no_erasures(plan);
                let _ = ap_ws.run_bms(&self.algebra, plan, known_syndromes, t_max)?;
                ap_ws.extrapolate_and_export_syndromes(
                    plan,
                    self.algebra.horizon_count(),
                    &mut ws.completed_syndromes,
                );
                ap_ws.collect_footprint_indices(plan, &mut ws.footprint_indices);
                if want_basis {
                    ap_ws.materialize_basis(plan, &mut ws.basis_storage);
                }
            }
            (SemigroupPlan::GeneralCsr(plan), BackendWorkspace::GeneralCsr(csr_ws)) => {
                csr_ws.init_no_erasures(self.algebra.semigroup(), plan)?;
                let _ = csr_ws.run_bms(&self.algebra, plan, known_syndromes, t_max)?;
                csr_ws
                    .extrapolate_and_export_syndromes(&self.algebra, &mut ws.completed_syndromes)?;
                csr_ws
                    .collect_footprint_indices(self.algebra.semigroup(), &mut ws.footprint_indices);
                if want_basis {
                    csr_ws.materialize_basis(self.algebra.semigroup(), &mut ws.basis_storage)?;
                }
            }
            _ => unreachable!("workspace token guarantees matching backend"),
        }
        Ok(())
    }

    /// Execute erasure-seeded (or zero-erasure) BMS up to `u_min` for [`super::Decoder`],
    /// returning `|Delta_err|`. Materializes `footprint_indices` and `basis_storage`
    /// when `|Delta_err| >= 1`.
    pub(crate) fn run_bms_for_decode(
        &self,
        known_syndromes: &[Elem<F>],
        eval: &EvaluationTable<F>,
        erasure: &mut ErasureScratch<F>,
        sorted_erased: &[usize],
        t_max: usize,
        ws: &mut CompleterWorkspace<F>,
    ) -> Result<usize, Error> {
        match (&self.plan, &mut ws.backend) {
            (SemigroupPlan::Apery(plan), BackendWorkspace::Apery(ap_ws)) => {
                if sorted_erased.is_empty() {
                    ap_ws.init_no_erasures(plan);
                } else {
                    ap_ws.init_from_erasures(&self.algebra, plan, eval, erasure, sorted_erased)?;
                }
                let delta_err = ap_ws.run_bms(&self.algebra, plan, known_syndromes, t_max)?;
                if delta_err > 0 {
                    ap_ws.collect_footprint_indices(plan, &mut ws.footprint_indices);
                    ap_ws.materialize_basis(plan, &mut ws.basis_storage);
                }
                Ok(delta_err)
            }
            (SemigroupPlan::GeneralCsr(plan), BackendWorkspace::GeneralCsr(csr_ws)) => {
                if sorted_erased.is_empty() {
                    csr_ws.init_no_erasures(self.algebra.semigroup(), plan)?;
                } else {
                    csr_ws.init_from_erasures(&self.algebra, plan, eval, erasure, sorted_erased)?;
                }
                let delta_err = csr_ws.run_bms(&self.algebra, plan, known_syndromes, t_max)?;
                if delta_err > 0 {
                    csr_ws.collect_footprint_indices(
                        self.algebra.semigroup(),
                        &mut ws.footprint_indices,
                    );
                    csr_ws.materialize_basis(self.algebra.semigroup(), &mut ws.basis_storage)?;
                }
                Ok(delta_err)
            }
            _ => unreachable!("workspace token guarantees matching backend"),
        }
    }
}

/// Missing-syndrome completer and error-locator ideal synthesizer over a
/// numerical [`SemigroupAlgebra`].
///
/// Automatically selects the L1-resident Apéry block-Hankel engine when
/// [`SemigroupAlgebra::apery_relations`] is available, and falls back to the
/// general generator-CSR engine otherwise.
pub struct Completer<F: FieldBuffer> {
    token: EngineToken,
    core: SemigroupCore<F>,
}

impl<F: FieldBuffer> Clone for Completer<F> {
    fn clone(&self) -> Self {
        Self {
            token: self.token.clone(),
            core: self.core.clone(),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for Completer<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Completer")
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Completer<F> {
    /// Construct a numerical-semigroup syndrome completer for `(algebra, checks)`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidCheckMask`] if `checks.horizon() > algebra.horizon_count()`.
    /// - [`Error::InsufficientHorizon`] if general CSR mode lacks nongaps up to the
    ///   stopping horizon `u_min`, or if `algebra.horizon_count() == 0`.
    /// - [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    ///   [`Error::ReserveFailed`] if horizon or scratch limits are exceeded.
    pub fn new(
        algebra: SemigroupAlgebra<F>,
        checks: CheckMask,
        limits: Limits,
    ) -> Result<Self, Error> {
        let core = SemigroupCore::new(algebra, checks, limits)?;
        Ok(Self {
            token: EngineToken::new(),
            core,
        })
    }

    /// Underlying semigroup multiplication algebra.
    #[inline]
    #[must_use]
    pub const fn algebra(&self) -> &SemigroupAlgebra<F> {
        self.core.algebra()
    }

    /// Known-syndrome check mask.
    #[inline]
    #[must_use]
    pub const fn check_mask(&self) -> &CheckMask {
        self.core.check_mask()
    }

    /// Feng–Rao designed distance $d_{\text{FR}}(\mathcal{K}) \ge 1$.
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.core.designed_distance()
    }

    /// Maximum algebraic error-correction radius $\lfloor (d_{\text{FR}} - 1) / 2 \rfloor$.
    #[inline]
    #[must_use]
    pub const fn max_errors(&self) -> usize {
        self.core.max_errors()
    }

    /// Configured resource ceilings.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.core.limits()
    }

    /// Pre-allocate a reusable zero-steady-state-allocation [`CompleterWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if the workspace exceeds `self.limits()`.
    pub fn workspace(&self) -> Result<CompleterWorkspace<F>, Error> {
        let mut budget = 0usize;
        CompleterWorkspace::new_with_budget(
            self.token.clone(),
            self.core.algebra().horizon_count(),
            self.core.algebra().semigroup().multiplicity(),
            self.core.designed_distance(),
            self.core.plan(),
            &mut budget,
            self.core.limits(),
        )
    }

    /// Complete all syndromes across `0..self.algebra().horizon_count()` using
    /// O'Sullivan numerical-semigroup BMS and strict majority voting.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if strict majority voting fails or the
    /// synthesized error footprint exceeds [`Self::max_errors`].
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this completer instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn complete_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut CompleterWorkspace<F>,
    ) -> Result<Completion<'w, F>, Error> {
        assert_same_token(
            "semigroup::Completer::complete_syndromes_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "semigroup::Completer::complete_syndromes_into",
            known_syndromes,
            self.core.check_mask().check_count(),
        );
        self.core
            .run_completion(known_syndromes, workspace, false)?;
        Ok(Completion::new(
            &workspace.completed_syndromes,
            &workspace.footprint_indices,
        ))
    }

    /// Complete all syndromes and materialize the canonical $\preceq_\Gamma$-minimal
    /// monic error-locator basis alongside full Apéry boundary thresholds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if strict majority voting fails or the
    /// synthesized error footprint exceeds [`Self::max_errors`].
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this completer instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn synthesize_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut CompleterWorkspace<F>,
    ) -> Result<(Completion<'w, F>, LocatorBasis<'w, F>), Error> {
        assert_same_token(
            "semigroup::Completer::synthesize_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "semigroup::Completer::synthesize_into",
            known_syndromes,
            self.core.check_mask().check_count(),
        );
        self.core.run_completion(known_syndromes, workspace, true)?;
        Ok((
            Completion::new(&workspace.completed_syndromes, &workspace.footprint_indices),
            workspace.basis_storage.as_basis(),
        ))
    }
}
