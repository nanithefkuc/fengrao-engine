//! Evaluation-free HLP syndrome completer over an [`OrderTable`].

use fgf::{Elem, FieldBuffer};
use order_domain::bounds::{CheckMask, OrderTable};

use crate::error::Error;
use crate::evaluate::all_syndromes_zero;
use crate::geometry::assert_known_len;
use crate::identity::{EngineToken, assert_same_token};
use crate::matrix::validate::validate_table_and_checks;
use crate::matrix::wb::complete_wb;
use crate::matrix::workspace::{
    CompleterWorkspace, CompletionScratch, ErasureTransformRef, ModeScratch,
};
use crate::matrix::wwb::complete_wwb;
use crate::outcome::Completion;
use crate::params::Limits;

/// Høholdt–van Lint–Pellikaan (HLP) syndrome completer over an [`OrderTable`].
///
/// Dispatches automatically on [`OrderTable::kind`]:
/// - [`OrderKind::WellBehaving`](order_domain::bounds::OrderKind::WellBehaving):
///   $O(N_{\text{pairs}} \cdot t)$ incremental Schur-complement LU majority voting.
/// - [`OrderKind::WeaklyWellBehaving`](order_domain::bounds::OrderKind::WeaklyWellBehaving):
///   exact local prefix-rank $(R1)+(R2)$ majority voting.
///
/// Cloning a `Completer` preserves its internal workspace identity token, so
/// workspaces created from a clone remain compatible with the original and vice versa.
#[derive(Clone, Debug)]
pub struct Completer<F: FieldBuffer> {
    token: EngineToken,
    order_table: OrderTable<F>,
    checks: CheckMask,
    designed_distance: usize,
    max_errors: usize,
    max_stage_len: usize,
    limits: Limits,
}

impl<F: FieldBuffer> Completer<F> {
    /// Construct a validated syndrome completer over `order_table` and `checks`.
    ///
    /// # Errors
    ///
    /// - [`Error::ResourceLimit`] if any table dimension exceeds [`Limits::max_horizon`].
    /// - [`Error::InvalidCheckMask`] if a nonempty check mask has a horizon differing
    ///   from `order_table.syndrome_horizon()`, or if any unknown stage in
    ///   `0..order_table.syndrome_horizon()` has zero order-table pairs (`nu(u) == 0`).
    pub fn new(
        order_table: OrderTable<F>,
        checks: CheckMask,
        limits: Limits,
    ) -> Result<Self, Error> {
        let validated = validate_table_and_checks(&order_table, &checks, limits)?;
        let designed_distance = validated.designed_distance;
        let max_errors = designed_distance.saturating_sub(1) / 2;

        Ok(Self {
            token: EngineToken::new(),
            order_table,
            checks,
            designed_distance,
            max_errors,
            max_stage_len: validated.max_stage_len,
            limits,
        })
    }

    /// Underlying validated order table.
    #[inline]
    #[must_use]
    pub fn order_table(&self) -> &OrderTable<F> {
        &self.order_table
    }

    /// Configured known-syndrome check mask.
    #[inline]
    #[must_use]
    pub fn check_mask(&self) -> &CheckMask {
        &self.checks
    }

    /// Feng–Rao order-bound designed distance `d_FR >= 1`.
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.designed_distance
    }

    /// Maximum unflagged error count `floor((d_FR - 1) / 2)` supported by majority voting.
    #[inline]
    #[must_use]
    pub const fn max_errors(&self) -> usize {
        self.max_errors
    }

    /// Configured resource ceilings.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Allocate a reusable zero-steady-state-allocation workspace bound to this completer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if the workspace exceeds [`Limits::max_workspace_bytes`]
    /// or allocation fails.
    pub fn workspace(&self) -> Result<CompleterWorkspace<F>, Error> {
        let mut budget = 0usize;
        let scratch = CompletionScratch::new(
            &self.order_table,
            self.max_errors,
            self.max_stage_len,
            0,
            false,
            &mut budget,
            self.limits,
        )?;
        Ok(CompleterWorkspace {
            token: self.token.clone(),
            horizon: self.order_table.syndrome_horizon(),
            t_cap: self.max_errors,
            scratch,
        })
    }

    /// Complete all syndromes in `0..self.order_table().syndrome_horizon()` into `workspace`.
    ///
    /// Returns a borrowed [`Completion`] whose [`Completion::syndromes`] slice has
    /// length `order_table.syndrome_horizon()` and whose [`Completion::footprint_indices`]
    /// slice lists strictly ascending discovered pivot rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if any unknown stage lacks a strict majority
    /// or the syndrome matrix rank exceeds [`Self::max_errors`].
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this completer instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    pub fn complete_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut CompleterWorkspace<F>,
    ) -> Result<Completion<'w, F>, Error> {
        const OP: &str = "matrix::Completer::complete_syndromes_into";
        assert_same_token(OP, &self.token, &workspace.token);
        assert_known_len::<F>(OP, known_syndromes, self.checks.check_count());

        run_completion(
            &self.order_table,
            &self.checks,
            known_syndromes,
            self.max_errors,
            ErasureTransformRef::empty(),
            &mut workspace.scratch,
        )?;

        Ok(Completion::new(
            &workspace.scratch.syndromes,
            &workspace.scratch.footprint_indices,
        ))
    }
}

/// Shared syndrome-completion entry point used by both [`Completer`] and [`crate::matrix::Decoder`].
pub(crate) fn run_completion<F: FieldBuffer>(
    table: &OrderTable<F>,
    checks: &CheckMask,
    known_syndromes: &[Elem<F>],
    t_limit: usize,
    elim: ErasureTransformRef<'_, F>,
    scratch: &mut CompletionScratch<F>,
) -> Result<(), Error> {
    if t_limit == 0 {
        debug_assert!(!elim.is_active());
        if !all_syndromes_zero(known_syndromes) {
            return Err(Error::DecodingFailed);
        }
        scratch.syndromes.fill(Elem::<F>::ZERO);
        scratch.footprint_indices.clear();
        return Ok(());
    }

    if !elim.is_active() && all_syndromes_zero(known_syndromes) {
        scratch.syndromes.fill(Elem::<F>::ZERO);
        scratch.footprint_indices.clear();
        return Ok(());
    }

    match &mut scratch.mode {
        ModeScratch::Wb(wb) => complete_wb(
            table,
            checks,
            known_syndromes,
            t_limit,
            elim,
            &mut scratch.syndromes,
            &mut scratch.footprint_indices,
            &mut scratch.votes,
            wb,
        ),
        ModeScratch::Wwb(wwb) => complete_wwb(
            table,
            checks,
            known_syndromes,
            t_limit,
            elim,
            &mut scratch.syndromes,
            &mut scratch.footprint_indices,
            &mut scratch.votes,
            wwb,
        ),
    }
}
