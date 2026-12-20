//! Quotient-relative multivariate error-and-erasure decoder (`C6-A`, `C8`, `C9`).

use core::fmt;

use fgf::{Elem, FieldBuffer};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::quotient::AffineQuotient;

use super::basis::MonomialBasis;
use super::bms;
use super::completer::Completer;
use super::validate::{WorkspaceProfile, compute_workspace_profile, validate_evaluation_table};
use super::workspace::Workspace;
use crate::batch;
use crate::error::Error;
use crate::evaluate::{
    all_syndromes_zero, apply_correction_and_canonicalize, extract_known_syndromes,
    verify_and_finalize,
};
use crate::geometry::{
    assert_known_len, assert_word_len, max_erasures_cap, max_errors_for_erasures_cap,
    validate_erasures_e3,
};
use crate::identity::{EngineToken, assert_same_token};
use crate::outcome::{Completion, DecodeOutcome, DecodeReport};
use crate::params::Limits;

/// Bounded-distance error-and-erasure decoder over an [`AffineQuotient`] and
/// compatible [`EvaluationTable`] (`R >= 1`).
///
/// Combines deterministic erasure echelon seeding, quotient-relative $R$-D
/// Sakata BMS with Feng–Rao majority voting, SIMD-accelerated progressive
/// locator evaluation, pre-warmed `Ple` error-value solving, and full-check
/// transactional verification.
pub struct Decoder<F: FieldBuffer, const R: usize> {
    token: EngineToken,
    completer: Completer<F, R>,
    evaluation: EvaluationTable<F>,
    point_count: usize,
    max_erasures: usize,
    max_errors: usize,
    workspace_profile: WorkspaceProfile,
}

impl<F: FieldBuffer, const R: usize> Clone for Decoder<F, R> {
    fn clone(&self) -> Self {
        Self {
            token: self.token.clone(),
            completer: self.completer.clone(),
            evaluation: self.evaluation.clone(),
            point_count: self.point_count,
            max_erasures: self.max_erasures,
            max_errors: self.max_errors,
            workspace_profile: self.workspace_profile,
        }
    }
}

impl<F: FieldBuffer, const R: usize> fmt::Debug for Decoder<F, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("field", &F::NAME)
            .field("arity", &R)
            .field("grid_len", &self.completer.quotient().grid().len())
            .field("point_count", &self.point_count)
            .field("designed_distance", &self.completer.designed_distance())
            .field("max_errors", &self.max_errors)
            .field("max_erasures", &self.max_erasures)
            .field("limits", &self.completer.limits())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer, const R: usize> Decoder<F, R> {
    /// Construct a quotient-relative multivariate bounded-distance decoder.
    ///
    /// Validates `quotient` and `checks` via [`Completer::new`], requires
    /// `evaluation.basis_count() >= quotient.grid().len()`, and algebraically
    /// verifies that `evaluation` satisfies the constant row (`1`), all
    /// monomial multiplicative recurrences, and every quotient ideal relation.
    ///
    /// # Errors
    ///
    /// - [`Error::InsufficientHorizon`] if `quotient.grid()` is empty or
    ///   `evaluation.basis_count() < quotient.grid().len()`.
    /// - [`Error::InvalidCheckMask`] if `checks` has an incompatible horizon.
    /// - [`Error::InvalidEvaluationTable`] if `evaluation` fails monomial or
    ///   quotient-ideal compatibility checks.
    /// - [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    ///   [`Error::ReserveFailed`] if horizon or workspace ceilings are exceeded.
    pub fn new(
        quotient: AffineQuotient<F, R>,
        checks: CheckMask,
        evaluation: EvaluationTable<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        const {
            assert!(R >= 1, "monomial::Decoder requires R >= 1");
        }

        let completer = Completer::new(quotient, checks, limits)?;
        validate_evaluation_table(completer.quotient(), &evaluation, limits)?;

        let point_count = evaluation.point_count();
        let d_fr = completer.designed_distance();
        let max_erasures = max_erasures_cap(point_count, d_fr);
        let max_errors = max_errors_for_erasures_cap(point_count, d_fr, 0).unwrap_or(0);

        // Size BMS scratch to support both `Decoder` erasure+error runs
        // (`rho + t <= d_fr - 2`) and `Completer`-identical `complete_syndromes_into` /
        // `synthesize_into` calls (`t <= completer.max_errors()`).
        let max_bms_delta_tot = if d_fr >= 3 {
            (d_fr - 2).max(completer.max_errors())
        } else {
            0
        };
        let max_bms_t = if d_fr >= 3 { completer.max_errors() } else { 0 };
        let workspace_profile =
            compute_workspace_profile(completer.quotient().grid(), max_bms_delta_tot, max_bms_t);

        Ok(Self {
            token: EngineToken::new(),
            completer,
            evaluation,
            point_count,
            max_erasures,
            max_errors,
            workspace_profile,
        })
    }

    /// Underlying zero-dimensional affine quotient algebra.
    #[inline]
    #[must_use]
    pub const fn quotient(&self) -> &AffineQuotient<F, R> {
        self.completer.quotient()
    }

    /// Underlying validated basis-major evaluation table.
    #[inline]
    #[must_use]
    pub const fn evaluation_table(&self) -> &EvaluationTable<F> {
        &self.evaluation
    }

    /// Normalized known-syndrome check mask over `0..self.quotient().grid().len()`.
    #[inline]
    #[must_use]
    pub const fn check_mask(&self) -> &CheckMask {
        self.completer.check_mask()
    }

    /// Feng–Rao order distance $d_{\mathrm{FR}}(\mathcal{K})$.
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.completer.designed_distance()
    }

    /// Number of evaluation points (code block length $n$).
    #[inline]
    #[must_use]
    pub const fn point_count(&self) -> usize {
        self.point_count
    }

    /// Maximum decodable unflagged errors with zero erasures,
    /// $\min(n, \lfloor (d_{\mathrm{FR}} - 1) / 2 \rfloor)$.
    #[inline]
    #[must_use]
    pub const fn max_errors(&self) -> usize {
        self.max_errors
    }

    /// Maximum decodable erased coordinates, $\min(n, d_{\mathrm{FR}} - 1)$.
    #[inline]
    #[must_use]
    pub const fn max_erasures(&self) -> usize {
        self.max_erasures
    }

    /// Maximum decodable unflagged errors given `erasures` erased coordinates,
    /// or `None` if `erasures > self.max_erasures()`.
    #[inline]
    #[must_use]
    pub const fn max_errors_for_erasures(&self, erasures: usize) -> Option<usize> {
        max_errors_for_erasures_cap(self.point_count, self.designed_distance(), erasures)
    }

    /// Resource ceilings configured for this decoder.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.completer.limits()
    }

    /// Allocate a reusable zero-steady-state-allocation workspace for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if the workspace exceeds [`Self::limits`] or
    /// cannot be allocated.
    pub fn workspace(&self) -> Result<Workspace<F, R>, Error> {
        Workspace::new(
            self.token.clone(),
            self.completer.token().clone(),
            self.workspace_profile,
            self.point_count,
            self.check_mask().check_count(),
            self.max_erasures,
            self.limits(),
        )
    }

    /// Complete all `quotient.grid().len()` syndromes from `known_syndromes`
    /// without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if syndrome completion fails within
    /// the algebraic radius.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn complete_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F, R>,
    ) -> Result<Completion<'w, F>, Error> {
        assert_same_token(
            "monomial::Decoder::complete_syndromes_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "monomial::Decoder::complete_syndromes_into",
            known_syndromes,
            self.check_mask().check_count(),
        );
        self.completer
            .complete_unchecked(known_syndromes, &mut workspace.completer_ws)?;
        Ok(Completion::new(
            &workspace.completer_ws.s_grid,
            &workspace.completer_ws.footprint_indices,
        ))
    }

    /// Complete all `quotient.grid().len()` syndromes and synthesize the
    /// quotient-relative minimal locator ideal basis [`MonomialBasis`] without
    /// heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if syndrome completion or locator
    /// synthesis fails within the algebraic radius.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn synthesize_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F, R>,
    ) -> Result<(Completion<'w, F>, MonomialBasis<'w, F, R>), Error> {
        assert_same_token(
            "monomial::Decoder::synthesize_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "monomial::Decoder::synthesize_into",
            known_syndromes,
            self.check_mask().check_count(),
        );
        self.completer
            .complete_unchecked(known_syndromes, &mut workspace.completer_ws)?;
        bms::materialize_basis(self.quotient().grid(), &mut workspace.completer_ws);
        let completion = Completion::new(
            &workspace.completer_ws.s_grid,
            &workspace.completer_ws.footprint_indices,
        );
        let basis = MonomialBasis::new(
            &workspace.completer_ws.basis_lms,
            &workspace.completer_ws.basis_offsets,
            &workspace.completer_ws.basis_terms,
        );
        Ok((completion, basis))
    }

    /// Decode an error pattern directly from known syndromes (`erased = &[]`)
    /// without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified in-radius error pattern
    /// matches `known_syndromes`.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn decode_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F, R>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        self.decode_syndromes_with_erasures_into(known_syndromes, &[], workspace)
    }

    /// Decode an error-and-erasure pattern directly from known syndromes and
    /// erased coordinate indices without heap allocation.
    ///
    /// # Errors
    ///
    /// - [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`.
    /// - [`Error::DecodingFailed`] if erased columns are rank-deficient or no
    ///   verified error pattern satisfies `2 * unflagged + erased.len() < d_FR`.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder,
    /// `known_syndromes.len() != self.check_mask().check_count()`, or `erased`
    /// contains out-of-range or duplicate coordinates.
    #[track_caller]
    pub fn decode_syndromes_with_erasures_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        workspace: &'w mut Workspace<F, R>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        assert_same_token(
            "monomial::Decoder::decode_syndromes_with_erasures_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "monomial::Decoder::decode_syndromes_with_erasures_into",
            known_syndromes,
            self.check_mask().check_count(),
        );
        validate_erasures_e3(
            "monomial::Decoder::decode_syndromes_with_erasures_into",
            erased,
            self.point_count,
            &mut workspace.erased_bits,
        );
        let report = self.decode_syndromes_validated(known_syndromes, erased, workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.out_positions,
            &workspace.out_magnitudes,
            report,
        ))
    }

    /// Decode and correct a received word in place (`erased = &[]`) without
    /// heap allocation. Leaves `word` untouched on `Err`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified in-radius error pattern
    /// is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder or if
    /// `word.len() != self.point_count() * F::BYTES`.
    #[track_caller]
    pub fn decode_into<'w>(
        &self,
        word: &mut [u8],
        workspace: &'w mut Workspace<F, R>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        self.decode_with_erasures_into(word, &[], workspace)
    }

    /// Decode and correct a received word with flagged erasures in place without
    /// heap allocation. Leaves `word` untouched on `Err`, and canonicalizes
    /// every erased lane on `Ok`.
    ///
    /// # Errors
    ///
    /// - [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`.
    /// - [`Error::DecodingFailed`] if decoding fails to recover a verified
    ///   in-radius error pattern.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder,
    /// `word.len() != self.point_count() * F::BYTES`, or `erased` contains
    /// out-of-range or duplicate coordinates.
    #[track_caller]
    pub fn decode_with_erasures_into<'w>(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &'w mut Workspace<F, R>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        assert_same_token(
            "monomial::Decoder::decode_with_erasures_into",
            &self.token,
            &workspace.token,
        );
        assert_word_len::<F>(
            "monomial::Decoder::decode_with_erasures_into",
            word,
            self.point_count,
        );
        validate_erasures_e3(
            "monomial::Decoder::decode_with_erasures_into",
            erased,
            self.point_count,
            &mut workspace.erased_bits,
        );
        let report = self.decode_word_preflighted(word, erased, workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.out_positions,
            &workspace.out_magnitudes,
            report,
        ))
    }

    /// Sequentially decode a batch of received words in place without heap
    /// allocation. Validates all batch preconditions upfront before mutating any
    /// word.
    ///
    /// # Panics
    ///
    /// Panics if `words`, `workspaces`, and `results` differ in length, if any
    /// word has invalid byte length, or if any workspace does not belong to this
    /// decoder.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [Workspace<F, R>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        batch::preflight_batch::<F, _>(
            "monomial::Decoder::decode_batch_into",
            &self.token,
            self.point_count,
            words,
            workspaces,
            results,
            |ws| &ws.token,
        );
        batch::execute_batch_seq(words, workspaces, results, |word, ws| {
            self.decode_word_preflighted(word, &[], ws)
        });
    }

    /// Sequentially decode a batch of received words with per-frame erasures in
    /// place without heap allocation. Validates all batch preconditions upfront
    /// before mutating any word.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths mismatch, if any word has invalid byte length, if
    /// any workspace does not belong to this decoder, or if any erasure slice
    /// contains out-of-range or duplicate coordinates.
    #[track_caller]
    pub fn decode_batch_with_erasures_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspaces: &mut [Workspace<F, R>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        batch::preflight_batch_with_erasures::<F, _>(
            "monomial::Decoder::decode_batch_with_erasures_into",
            &self.token,
            self.point_count,
            words,
            erasures,
            workspaces,
            results,
            |ws| &ws.token,
            |ws| &mut ws.erased_bits,
        );
        batch::execute_batch_with_erasures_seq(
            words,
            erasures,
            workspaces,
            results,
            |word, erased, ws| self.decode_word_preflighted(word, erased, ws),
        );
    }

    /// Decode a batch of received words in parallel via Rayon without per-frame
    /// heap allocation. Validates all batch preconditions upfront before
    /// mutating any word.
    ///
    /// # Panics
    ///
    /// Panics if `words`, `workspaces`, and `results` differ in length, if any
    /// word has invalid byte length, or if any workspace does not belong to this
    /// decoder.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [Workspace<F, R>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        batch::preflight_batch::<F, _>(
            "monomial::Decoder::decode_batch_par_into",
            &self.token,
            self.point_count,
            words,
            workspaces,
            results,
            |ws| &ws.token,
        );
        batch::execute_batch_par(words, workspaces, results, |word, ws| {
            self.decode_word_preflighted(word, &[], ws)
        });
    }

    /// Decode a batch of received words with per-frame erasures in parallel via
    /// Rayon without per-frame heap allocation. Validates all batch
    /// preconditions upfront before mutating any word.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths mismatch, if any word has invalid byte length, if
    /// any workspace does not belong to this decoder, or if any erasure slice
    /// contains out-of-range or duplicate coordinates.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_with_erasures_par_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspaces: &mut [Workspace<F, R>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        batch::preflight_batch_with_erasures::<F, _>(
            "monomial::Decoder::decode_batch_with_erasures_par_into",
            &self.token,
            self.point_count,
            words,
            erasures,
            workspaces,
            results,
            |ws| &ws.token,
            |ws| &mut ws.erased_bits,
        );
        batch::execute_batch_with_erasures_par(
            words,
            erasures,
            workspaces,
            results,
            |word, erased, ws| self.decode_word_preflighted(word, erased, ws),
        );
    }

    fn decode_word_preflighted(
        &self,
        word: &mut [u8],
        erased: &[usize],
        ws: &mut Workspace<F, R>,
    ) -> Result<DecodeReport, Error> {
        if erased.len() > self.max_erasures {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: self.max_erasures,
            });
        }
        extract_known_syndromes(&self.evaluation, self.check_mask(), word, &mut ws.known_buf);
        // Temporarily split borrow: copy `known_buf` access by running on internal helper.
        let report = self.decode_from_known_buf(erased, ws)?;
        apply_correction_and_canonicalize::<F>(word, &ws.out_positions, &ws.out_magnitudes, erased);
        Ok(report)
    }

    fn decode_from_known_buf(
        &self,
        erased: &[usize],
        ws: &mut Workspace<F, R>,
    ) -> Result<DecodeReport, Error> {
        let Workspace {
            completer_ws,
            known_buf,
            erased_bits,
            sorted_erased,
            erasure,
            locate,
            loc_order,
            loc_terms,
            rhs_syndromes,
            solved_values,
            solver,
            out_positions,
            out_magnitudes,
            ..
        } = ws;
        self.decode_core(
            known_buf,
            erased,
            completer_ws,
            erased_bits,
            sorted_erased,
            erasure,
            locate,
            loc_order,
            loc_terms,
            rhs_syndromes,
            solved_values,
            solver,
            out_positions,
            out_magnitudes,
        )
    }

    fn decode_syndromes_validated(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        ws: &mut Workspace<F, R>,
    ) -> Result<DecodeReport, Error> {
        if erased.len() > self.max_erasures {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: self.max_erasures,
            });
        }
        let Workspace {
            completer_ws,
            erased_bits,
            sorted_erased,
            erasure,
            locate,
            loc_order,
            loc_terms,
            rhs_syndromes,
            solved_values,
            solver,
            out_positions,
            out_magnitudes,
            ..
        } = ws;
        self.decode_core(
            known_syndromes,
            erased,
            completer_ws,
            erased_bits,
            sorted_erased,
            erasure,
            locate,
            loc_order,
            loc_terms,
            rhs_syndromes,
            solved_values,
            solver,
            out_positions,
            out_magnitudes,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn decode_core(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        completer_ws: &mut super::workspace::CompleterWorkspace<F, R>,
        erased_bits: &mut [u64],
        sorted_erased: &mut alloc::vec::Vec<usize>,
        erasure: &mut crate::erasure::ErasureScratch<F>,
        locate: &mut crate::locate::LocateScratch<F>,
        loc_order: &mut alloc::vec::Vec<usize>,
        loc_terms: &mut alloc::vec::Vec<(usize, Elem<F>)>,
        rhs_syndromes: &mut alloc::vec::Vec<Elem<F>>,
        solved_values: &mut alloc::vec::Vec<Elem<F>>,
        solver: &mut crate::evaluate::SolveLadder<F>,
        out_positions: &mut alloc::vec::Vec<usize>,
        out_magnitudes: &mut alloc::vec::Vec<Elem<F>>,
    ) -> Result<DecodeReport, Error> {
        let rho = erased.len();
        let d_fr = self.designed_distance();
        let grid = self.quotient().grid();
        let plan = self.completer.plan();
        let t_max = self
            .max_errors_for_erasures(rho)
            .ok_or(Error::TooManyErasures {
                count: rho,
                max_erasures: self.max_erasures,
            })?;

        // Zero-erasure, zero-syndrome fast exit.
        if rho == 0 && all_syndromes_zero(known_syndromes) {
            out_positions.clear();
            out_magnitudes.clear();
            return Ok(DecodeReport::new(0, 0, 0));
        }

        // Whenever erasures are present, ALWAYS sweep echelon rank first so
        // rank-deficient erasure sets (e.g. duplicate evaluation points) fail
        // cleanly even when all known syndromes are zero.
        if rho > 0 {
            if !erasure.sweep_full_rank(&self.evaluation, grid.len(), erased) {
                return Err(Error::DecodingFailed);
            }
            if all_syndromes_zero(known_syndromes) {
                out_positions.clear();
                out_magnitudes.clear();
                return Ok(DecodeReport::new(0, 0, rho));
            }
        }

        // Zero unflagged-error budget: either pure zero-radius (`rho == 0`) or
        // pure-erasure fast path (`rho > 0`).
        if t_max == 0 {
            if rho == 0 {
                return Err(Error::DecodingFailed);
            }
            return self.solve_pure_erasures(
                known_syndromes,
                erased,
                erased_bits,
                sorted_erased,
                erasure.pivot_rows(),
                rhs_syndromes,
                solved_values,
                solver,
                out_positions,
                out_magnitudes,
            );
        }

        // Seed BMS state (`Delta_tot = Delta_U`, `Delta_err = empty`).
        if rho == 0 {
            bms::seed_empty_state(completer_ws);
        } else {
            bms::seed_erasure_state(plan, &self.evaluation, erased, erasure, completer_ws)?;
        }

        // Run quotient-relative Sakata BMS + majority voting over `bms_stages`.
        bms::run_bms(
            self.quotient(),
            plan,
            known_syndromes,
            rho,
            t_max,
            false,
            completer_ws,
        )?;

        // Post-BMS pure-erasure fast path when zero unflagged errors were detected.
        if completer_ws.delta_err_count == 0 {
            if rho == 0 {
                return Err(Error::DecodingFailed);
            }
            return self.solve_pure_erasures(
                known_syndromes,
                erased,
                erased_bits,
                sorted_erased,
                erasure.pivot_rows(),
                rhs_syndromes,
                solved_values,
                solver,
                out_positions,
                out_magnitudes,
            );
        }

        // Progressive early-exit root finding over synthesized minimal interior locators `F`,
        // sorted by ascending term count so the sparsest locator filters first.
        let f_len = completer_ws.f_cur.len();
        if f_len == 0 {
            locate.evaluate_first(&self.evaluation, &[]);
        } else {
            loc_order.clear();
            for idx in 0..f_len {
                loc_order.push(idx);
            }
            loc_order.sort_unstable_by_key(|&idx| (completer_ws.f_cur.terms_of(idx).len(), idx));

            let first_idx = loc_order[0];
            copy_arena_terms(&completer_ws.f_cur, first_idx, loc_terms);
            locate.evaluate_first(&self.evaluation, loc_terms);

            let expected_card = completer_ws.delta_tot_count;
            for &f_idx in &loc_order[1..] {
                if locate.candidates().len() < expected_card {
                    return Err(Error::DecodingFailed);
                }
                copy_arena_terms(&completer_ws.f_cur, f_idx, loc_terms);
                locate.filter_next(&self.evaluation, loc_terms);
            }
        }

        if !locate.verify_cardinality_and_erasures(completer_ws.delta_tot_count, erased) {
            return Err(Error::DecodingFailed);
        }

        // Solve `Phi[Delta_tot, E] * e = s[Delta_tot]` via pre-warmed `Ple` ladder.
        rhs_syndromes.clear();
        for &p in &completer_ws.footprint_indices {
            rhs_syndromes.push(completer_ws.s_grid[p]);
        }
        solver.solve_error_values(
            &self.evaluation,
            &completer_ws.footprint_indices,
            locate.candidates(),
            rhs_syndromes,
            solved_values,
        )?;

        verify_and_finalize(
            &self.evaluation,
            self.check_mask(),
            known_syndromes,
            erased,
            erased_bits,
            locate.candidates(),
            solved_values,
            d_fr,
            out_positions,
            out_magnitudes,
        )
    }

    fn solve_pure_erasures(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        erased_bits: &mut [u64],
        sorted_erased: &mut alloc::vec::Vec<usize>,
        pivots: &[usize],
        rhs_syndromes: &mut alloc::vec::Vec<Elem<F>>,
        solved_values: &mut alloc::vec::Vec<Elem<F>>,
        solver: &mut crate::evaluate::SolveLadder<F>,
        out_positions: &mut alloc::vec::Vec<usize>,
        out_magnitudes: &mut alloc::vec::Vec<Elem<F>>,
    ) -> Result<DecodeReport, Error> {
        let plan = self.completer.plan();
        rhs_syndromes.clear();
        for &p in pivots {
            let slot = plan.check_slot[p];
            if slot == u32::MAX {
                return Err(Error::DecodingFailed);
            }
            rhs_syndromes.push(known_syndromes[slot as usize]);
        }

        sorted_erased.clear();
        sorted_erased.extend_from_slice(erased);
        sorted_erased.sort_unstable();

        solver.solve_error_values(
            &self.evaluation,
            pivots,
            sorted_erased,
            rhs_syndromes,
            solved_values,
        )?;

        verify_and_finalize(
            &self.evaluation,
            self.check_mask(),
            known_syndromes,
            erased,
            erased_bits,
            sorted_erased,
            solved_values,
            self.designed_distance(),
            out_positions,
            out_magnitudes,
        )
    }
}

#[inline]
fn copy_arena_terms<F: FieldBuffer>(
    arena: &super::workspace::PolyArena<F>,
    idx: usize,
    out: &mut alloc::vec::Vec<(usize, Elem<F>)>,
) {
    out.clear();
    for &(basis_u32, coeff) in arena.terms_of(idx) {
        out.push((basis_u32 as usize, coeff));
    }
}
