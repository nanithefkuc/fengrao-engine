//! Quotient-relative multivariate syndrome completer (`C6-A`, `C9`).

use alloc::sync::Arc;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use order_domain::bounds::CheckMask;
use order_domain::quotient::AffineQuotient;

use super::basis::MonomialBasis;
use super::bms;
use super::validate::{
    StagePlan, WorkspaceProfile, build_stage_plan, compute_workspace_profile,
    validate_quotient_and_checks,
};
use super::workspace::CompleterWorkspace;
use crate::error::Error;
use crate::evaluate::all_syndromes_zero;
use crate::geometry::assert_known_len;
use crate::identity::{EngineToken, assert_same_token};
use crate::outcome::Completion;
use crate::params::Limits;

/// Missing-syndrome completer and minimal-locator synthesizer over an
/// [`AffineQuotient`] using unified quotient-relative $R$-dimensional Sakata BMS
/// and Feng–Rao majority voting (`R >= 1`).
///
/// `Completer` operates purely algebraically from known syndromes on `checks`,
/// without evaluation points, completing all `quotient.grid().len()` quotient
/// syndromes and optionally exposing the quotient-relative minimal locator
/// basis [`MonomialBasis`].
pub struct Completer<F: FieldBuffer, const R: usize> {
    token: EngineToken,
    quotient: AffineQuotient<F, R>,
    checks: CheckMask,
    designed_distance: usize,
    max_errors: usize,
    limits: Limits,
    plan: Arc<StagePlan<R>>,
    profile: WorkspaceProfile,
}

impl<F: FieldBuffer, const R: usize> Clone for Completer<F, R> {
    fn clone(&self) -> Self {
        Self {
            token: self.token.clone(),
            quotient: self.quotient.clone(),
            checks: self.checks.clone(),
            designed_distance: self.designed_distance,
            max_errors: self.max_errors,
            limits: self.limits,
            plan: Arc::clone(&self.plan),
            profile: self.profile,
        }
    }
}

impl<F: FieldBuffer, const R: usize> fmt::Debug for Completer<F, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Completer")
            .field("field", &F::NAME)
            .field("arity", &R)
            .field("grid_len", &self.quotient.grid().len())
            .field("check_count", &self.checks.check_count())
            .field("designed_distance", &self.designed_distance)
            .field("max_errors", &self.max_errors)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer, const R: usize> Completer<F, R> {
    /// Construct a quotient-relative multivariate syndrome completer.
    ///
    /// An empty zero-horizon mask (`CheckMask::empty()`) is normalized to an
    /// empty check mask over `quotient.grid().len()` with designed distance `1`.
    ///
    /// # Errors
    ///
    /// - [`Error::InsufficientHorizon`] if `quotient.grid()` is empty.
    /// - [`Error::InvalidCheckMask`] if `checks` is non-empty (or has a nonzero
    ///   horizon) with `checks.horizon() != quotient.grid().len()`.
    /// - [`Error::ResourceLimit`] if the grid, stage schedule, or plan storage
    ///   exceeds `limits`.
    /// - [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] on layout
    ///   overflow or allocation failure.
    pub fn new(
        quotient: AffineQuotient<F, R>,
        checks: CheckMask,
        limits: Limits,
    ) -> Result<Self, Error> {
        const {
            assert!(R >= 1, "monomial::Completer requires R >= 1");
        }

        let (checks, designed_distance) = validate_quotient_and_checks(&quotient, checks, limits)?;
        let max_errors = designed_distance.saturating_sub(1) / 2;
        let plan = build_stage_plan(&quotient, &checks, designed_distance, limits)?;
        let profile = compute_workspace_profile(quotient.grid(), max_errors, max_errors);

        Ok(Self {
            token: EngineToken::new(),
            quotient,
            checks,
            designed_distance,
            max_errors,
            limits,
            plan: Arc::new(plan),
            profile,
        })
    }

    /// Underlying zero-dimensional affine quotient algebra.
    #[inline]
    #[must_use]
    pub const fn quotient(&self) -> &AffineQuotient<F, R> {
        &self.quotient
    }

    /// Normalized known-syndrome check mask over `0..self.quotient().grid().len()`.
    #[inline]
    #[must_use]
    pub const fn check_mask(&self) -> &CheckMask {
        &self.checks
    }

    /// Feng–Rao order distance $d_{\mathrm{FR}}(\mathcal{K})$ of [`Self::check_mask`].
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.designed_distance
    }

    /// Algebraic bounded-distance error capacity $\lfloor (d_{\mathrm{FR}} - 1) / 2 \rfloor$.
    #[inline]
    #[must_use]
    pub const fn max_errors(&self) -> usize {
        self.max_errors
    }

    /// Resource ceilings configured for this completer.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Allocate a reusable zero-steady-state-allocation workspace for this completer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if the workspace exceeds [`Self::limits`] or
    /// cannot be allocated.
    pub fn workspace(&self) -> Result<CompleterWorkspace<F, R>, Error> {
        let mut budget = 0usize;
        CompleterWorkspace::new(self.token.clone(), self.profile, &mut budget, self.limits)
    }

    /// Complete all `quotient.grid().len()` syndromes from `known_syndromes`
    /// without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if strict majority voting fails, the
    /// error footprint exceeds [`Self::max_errors`], or no consistent in-radius
    /// syndrome completion exists.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this completer instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn complete_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut CompleterWorkspace<F, R>,
    ) -> Result<Completion<'w, F>, Error> {
        assert_same_token(
            "monomial::Completer::complete_syndromes_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "monomial::Completer::complete_syndromes_into",
            known_syndromes,
            self.checks.check_count(),
        );
        self.complete_unchecked(known_syndromes, workspace)?;
        Ok(Completion::new(
            &workspace.s_grid,
            &workspace.footprint_indices,
        ))
    }

    /// Complete all `quotient.grid().len()` syndromes and synthesize the
    /// quotient-relative minimal locator ideal basis [`MonomialBasis`] without
    /// heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if syndrome completion or locator
    /// synthesis fails within [`Self::max_errors`].
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this completer instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn synthesize_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut CompleterWorkspace<F, R>,
    ) -> Result<(Completion<'w, F>, MonomialBasis<'w, F, R>), Error> {
        assert_same_token(
            "monomial::Completer::synthesize_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "monomial::Completer::synthesize_into",
            known_syndromes,
            self.checks.check_count(),
        );
        self.complete_unchecked(known_syndromes, workspace)?;
        bms::materialize_basis(self.quotient.grid(), workspace);
        let completion = Completion::new(&workspace.s_grid, &workspace.footprint_indices);
        let basis = MonomialBasis::new(
            &workspace.basis_lms,
            &workspace.basis_offsets,
            &workspace.basis_terms,
        );
        Ok((completion, basis))
    }

    #[inline]
    pub(super) fn plan(&self) -> &StagePlan<R> {
        &self.plan
    }

    #[inline]
    pub(super) fn token(&self) -> &EngineToken {
        &self.token
    }

    /// Execute syndrome completion assuming `known_syndromes` length and
    /// workspace provenance have already been verified.
    pub(super) fn complete_unchecked(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &mut CompleterWorkspace<F, R>,
    ) -> Result<(), Error> {
        if self.designed_distance <= 2 || all_syndromes_zero(known_syndromes) {
            return bms::complete_zero_error(known_syndromes, workspace);
        }

        bms::seed_empty_state(workspace);
        bms::run_bms(
            &self.quotient,
            &self.plan,
            known_syndromes,
            0,
            self.max_errors,
            true,
            workspace,
        )
    }
}
