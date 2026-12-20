//! Bounded-distance numerical-semigroup error-and-erasure decoder (`C5-A`, `C8`, `C9`).

use core::fmt;

use fgf::{Elem, FieldBuffer};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::semigroup::SemigroupAlgebra;

#[cfg(feature = "parallel")]
use crate::batch::{execute_batch_par, execute_batch_with_erasures_par};
use crate::batch::{
    execute_batch_seq, execute_batch_with_erasures_seq, preflight_batch,
    preflight_batch_with_erasures,
};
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

use super::basis::LocatorBasis;
use super::completer::SemigroupCore;
use super::validate::validate_evaluation_table;
use super::workspace::Workspace;

/// Bounded-distance error-and-erasure decoder over a numerical [`SemigroupAlgebra`]
/// and algebraically verified [`EvaluationTable`].
///
/// Decodes every error-and-erasure pattern satisfying $2t + \rho < d_{\text{FR}}(\mathcal{K})$
/// across arbitrary [`fgf::FieldBuffer`] finite fields with zero steady-state heap
/// allocations and transactional caller-buffer updates (`word` is untouched on `Err`).
pub struct Decoder<F: FieldBuffer> {
    token: EngineToken,
    core: SemigroupCore<F>,
    evaluation: EvaluationTable<F>,
}

impl<F: FieldBuffer> Clone for Decoder<F> {
    fn clone(&self) -> Self {
        Self {
            token: self.token.clone(),
            core: self.core.clone(),
            evaluation: self.evaluation.clone(),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for Decoder<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("core", &self.core)
            .field("point_count", &self.evaluation.point_count())
            .field("eval_basis_count", &self.evaluation.basis_count())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Decoder<F> {
    /// Construct a numerical-semigroup decoder for `(algebra, checks, evaluation)`.
    ///
    /// Validates the check mask, semigroup stopping horizon, evaluation-table row
    /// coverage, and algebraic compatibility of `evaluation` with `algebra`
    /// (including full reconstruction and verification of all Apéry relations when
    /// $d_{\text{FR}} \ge 3$ in Apéry mode).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidCheckMask`] if `checks.horizon() > algebra.horizon_count()`.
    /// - [`Error::InsufficientHorizon`] if the algebra (general CSR mode) or
    ///   `evaluation` lacks required basis rows.
    /// - [`Error::InvalidEvaluationTable`] if `evaluation` fails `row[0] == 1`,
    ///   $x$-shift, Apéry, or generator-CSR relation checks.
    /// - [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    ///   [`Error::ReserveFailed`] if horizon or scratch limits are exceeded.
    pub fn new(
        algebra: SemigroupAlgebra<F>,
        checks: CheckMask,
        evaluation: EvaluationTable<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let core = SemigroupCore::new(algebra, checks, limits)?;
        validate_evaluation_table(
            core.algebra(),
            core.check_mask(),
            core.designed_distance(),
            core.plan(),
            &evaluation,
            limits,
        )?;
        Ok(Self {
            token: EngineToken::new(),
            core,
            evaluation,
        })
    }

    /// Underlying semigroup multiplication algebra.
    #[inline]
    #[must_use]
    pub const fn algebra(&self) -> &SemigroupAlgebra<F> {
        self.core.algebra()
    }

    /// Validated evaluation table over the code's support points.
    #[inline]
    #[must_use]
    pub const fn evaluation_table(&self) -> &EvaluationTable<F> {
        &self.evaluation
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

    /// Block length (number of evaluation points $n$).
    #[inline]
    #[must_use]
    pub const fn point_count(&self) -> usize {
        self.evaluation.point_count()
    }

    /// Maximum decodable unflagged errors with zero erasures,
    /// $\min(n, \lfloor (d_{\text{FR}} - 1) / 2 \rfloor)$.
    #[inline]
    #[must_use]
    pub const fn max_errors(&self) -> usize {
        match max_errors_for_erasures_cap(self.point_count(), self.designed_distance(), 0) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Maximum decodable erasure count $\min(n, d_{\text{FR}} - 1)$.
    #[inline]
    #[must_use]
    pub const fn max_erasures(&self) -> usize {
        max_erasures_cap(self.point_count(), self.designed_distance())
    }

    /// Maximum decodable unflagged errors given `erasures` erased coordinates, or
    /// `None` when `erasures > self.max_erasures()`.
    #[inline]
    #[must_use]
    pub const fn max_errors_for_erasures(&self, erasures: usize) -> Option<usize> {
        max_errors_for_erasures_cap(self.point_count(), self.designed_distance(), erasures)
    }

    /// Configured resource ceilings.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.core.limits()
    }

    /// Pre-allocate a reusable zero-steady-state-allocation [`Workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if the workspace exceeds `self.limits()`.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new(
            self.token.clone(),
            self.core.algebra().horizon_count(),
            self.core.algebra().semigroup().multiplicity(),
            self.core.designed_distance(),
            self.core.check_mask().check_count(),
            self.point_count(),
            self.max_erasures(),
            self.core.plan(),
            self.core.limits(),
        )
    }

    /// Complete all syndromes across `0..self.algebra().horizon_count()` without
    /// running root location or error evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if majority voting fails or the error
    /// footprint exceeds the algebraic radius.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn complete_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F>,
    ) -> Result<Completion<'w, F>, Error> {
        assert_same_token(
            "semigroup::Decoder::complete_syndromes_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "semigroup::Decoder::complete_syndromes_into",
            known_syndromes,
            self.core.check_mask().check_count(),
        );
        self.core
            .run_completion(known_syndromes, &mut workspace.completer, false)?;
        Ok(Completion::new(
            &workspace.completer.completed_syndromes,
            &workspace.completer.footprint_indices,
        ))
    }

    /// Complete all syndromes and materialize the canonical $\preceq_\Gamma$-minimal
    /// monic error-locator basis alongside full Apéry thresholds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if majority voting fails or the error
    /// footprint exceeds the algebraic radius.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn synthesize_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F>,
    ) -> Result<(Completion<'w, F>, LocatorBasis<'w, F>), Error> {
        assert_same_token(
            "semigroup::Decoder::synthesize_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "semigroup::Decoder::synthesize_into",
            known_syndromes,
            self.core.check_mask().check_count(),
        );
        self.core
            .run_completion(known_syndromes, &mut workspace.completer, true)?;
        Ok((
            Completion::new(
                &workspace.completer.completed_syndromes,
                &workspace.completer.footprint_indices,
            ),
            workspace.completer.basis_storage.as_basis(),
        ))
    }

    /// Decode an error pattern directly from known syndromes with zero erasures.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified in-radius error pattern
    /// matches `known_syndromes`.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    #[track_caller]
    pub fn decode_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        assert_same_token(
            "semigroup::Decoder::decode_syndromes_into",
            &self.token,
            &workspace.token,
        );
        assert_known_len(
            "semigroup::Decoder::decode_syndromes_into",
            known_syndromes,
            self.core.check_mask().check_count(),
        );
        workspace.known_syndromes.clear();
        workspace.known_syndromes.extend_from_slice(known_syndromes);
        let report = self.decode_from_workspace_known(&[], workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.out_positions,
            &workspace.out_magnitudes,
            report,
        ))
    }

    /// Decode an error-and-erasure pattern directly from known syndromes and
    /// erased coordinate positions.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`.
    /// - [`Error::DecodingFailed`] if no verified error pattern satisfying
    ///   $2|\operatorname{supp}(e) \setminus U| + |U| < d_{\text{FR}}$ matches
    ///   `known_syndromes`.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance,
    /// `known_syndromes.len() != self.check_mask().check_count()`, or `erased`
    /// contains an out-of-range or duplicate coordinate.
    #[track_caller]
    pub fn decode_syndromes_with_erasures_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        let op = "semigroup::Decoder::decode_syndromes_with_erasures_into";
        assert_same_token(op, &self.token, &workspace.token);
        assert_known_len(op, known_syndromes, self.core.check_mask().check_count());
        validate_erasures_e3(op, erased, self.point_count(), &mut workspace.seen_bits);

        let max_er = self.max_erasures();
        if erased.len() > max_er {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: max_er,
            });
        }

        workspace.known_syndromes.clear();
        workspace.known_syndromes.extend_from_slice(known_syndromes);
        let report = self.decode_from_workspace_known(erased, workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.out_positions,
            &workspace.out_magnitudes,
            report,
        ))
    }

    /// Decode a packed received word in place with zero erasures.
    ///
    /// On `Err`, `word` is guaranteed to remain completely unmodified.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified in-radius error pattern
    /// can be recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `word.len() != self.point_count() * F::BYTES`.
    #[track_caller]
    pub fn decode_into<'w>(
        &self,
        word: &mut [u8],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        let op = "semigroup::Decoder::decode_into";
        assert_same_token(op, &self.token, &workspace.token);
        assert_word_len::<F>(op, word, self.point_count());
        let report = self.decode_word_after_preflight(word, &[], workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.out_positions,
            &workspace.out_magnitudes,
            report,
        ))
    }

    /// Decode a packed received word in place with explicit erased coordinate positions.
    ///
    /// Erased coordinates need not be pre-zeroed; corrections satisfy
    /// `e_k = word_before[k] - c[k]`, and every erased lane is canonicalized on `Ok`
    /// even when `e_k == 0`. On `Err`, `word` is guaranteed untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`,
    /// or [`Error::DecodingFailed`] if no verified in-radius error pattern can be
    /// recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance,
    /// `word.len() != self.point_count() * F::BYTES`, or `erased` contains an
    /// out-of-range or duplicate coordinate.
    #[track_caller]
    pub fn decode_with_erasures_into<'w>(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        let op = "semigroup::Decoder::decode_with_erasures_into";
        assert_same_token(op, &self.token, &workspace.token);
        assert_word_len::<F>(op, word, self.point_count());
        validate_erasures_e3(op, erased, self.point_count(), &mut workspace.seen_bits);
        let report = self.decode_word_after_preflight(word, erased, workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.out_positions,
            &workspace.out_magnitudes,
            report,
        ))
    }

    /// Decode a batch of packed received words sequentially into `results`.
    ///
    /// Performs upfront contract validation across all slices, word lengths, and
    /// workspace tokens before mutating any frame.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths differ, any word has wrong byte length, or any
    /// workspace does not belong to this decoder instance.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        preflight_batch::<F, _>(
            "semigroup::Decoder::decode_batch_into",
            &self.token,
            self.point_count(),
            words,
            workspaces,
            results,
            |ws| &ws.token,
        );
        execute_batch_seq(words, workspaces, results, |word, ws| {
            self.decode_word_after_preflight(word, &[], ws)
        });
    }

    /// Decode a batch of packed received words with per-frame erasure slices
    /// sequentially into `results`.
    ///
    /// Performs upfront contract validation across all slices, word lengths,
    /// workspace tokens, and erasure lists before mutating any frame.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths differ, any word has wrong byte length, any
    /// workspace does not belong to this decoder instance, or any erasure slice
    /// contains out-of-range or duplicate coordinates.
    #[track_caller]
    pub fn decode_batch_with_erasures_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        preflight_batch_with_erasures::<F, _>(
            "semigroup::Decoder::decode_batch_with_erasures_into",
            &self.token,
            self.point_count(),
            words,
            erasures,
            workspaces,
            results,
            |ws| &ws.token,
            |ws| &mut ws.seen_bits,
        );
        execute_batch_with_erasures_seq(
            words,
            erasures,
            workspaces,
            results,
            |word, erased, ws| self.decode_word_after_preflight(word, erased, ws),
        );
    }

    /// Decode a batch of packed received words in parallel across Rayon worker
    /// threads, producing bit-identical results to [`Self::decode_batch_into`].
    ///
    /// # Panics
    ///
    /// Panics under the same upfront contract conditions as [`Self::decode_batch_into`].
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        preflight_batch::<F, _>(
            "semigroup::Decoder::decode_batch_par_into",
            &self.token,
            self.point_count(),
            words,
            workspaces,
            results,
            |ws| &ws.token,
        );
        execute_batch_par(words, workspaces, results, |word, ws| {
            self.decode_word_after_preflight(word, &[], ws)
        });
    }

    /// Decode a batch of packed received words with per-frame erasure slices in
    /// parallel across Rayon worker threads, producing bit-identical results to
    /// [`Self::decode_batch_with_erasures_into`].
    ///
    /// # Panics
    ///
    /// Panics under the same upfront contract conditions as
    /// [`Self::decode_batch_with_erasures_into`].
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_with_erasures_par_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        preflight_batch_with_erasures::<F, _>(
            "semigroup::Decoder::decode_batch_with_erasures_par_into",
            &self.token,
            self.point_count(),
            words,
            erasures,
            workspaces,
            results,
            |ws| &ws.token,
            |ws| &mut ws.seen_bits,
        );
        execute_batch_with_erasures_par(
            words,
            erasures,
            workspaces,
            results,
            |word, erased, ws| self.decode_word_after_preflight(word, erased, ws),
        );
    }

    fn decode_word_after_preflight(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        let max_er = self.max_erasures();
        if erased.len() > max_er {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: max_er,
            });
        }
        extract_known_syndromes(
            &self.evaluation,
            self.core.check_mask(),
            word,
            &mut workspace.known_syndromes,
        );
        let report = self.decode_from_workspace_known(erased, workspace)?;
        apply_correction_and_canonicalize::<F>(
            word,
            &workspace.out_positions,
            &workspace.out_magnitudes,
            erased,
        );
        Ok(report)
    }

    fn decode_from_workspace_known(
        &self,
        erased: &[usize],
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        let max_er = self.max_erasures();
        let Some(t_max) = self.max_errors_for_erasures(erased.len()) else {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: max_er,
            });
        };

        if all_syndromes_zero(&workspace.known_syndromes) {
            workspace.out_positions.clear();
            workspace.out_magnitudes.clear();
            return Ok(DecodeReport::new(0, 0, erased.len()));
        }

        if self.designed_distance() <= 1 {
            return Err(Error::DecodingFailed);
        }

        let sweep_limit = self
            .evaluation
            .basis_count()
            .min(self.core.algebra().horizon_count());

        // Sort erased coordinates once into pre-allocated scratch so emitted
        // positions stay strictly ascending even on pure-erasure fast paths.
        workspace.sorted_erased.clear();
        workspace.sorted_erased.extend_from_slice(erased);
        workspace.sorted_erased.sort_unstable();

        // Pure-erasure fast path (t_max == 0): bypass BMS & locator root finding.
        if t_max == 0 {
            return self.decode_pure_erasure(erased, sweep_limit, workspace);
        }

        // General path (t_max >= 1): deterministic erasure seeding + BMS to u_min.
        if !erased.is_empty()
            && !workspace.erasure.sweep_full_rank(
                &self.evaluation,
                sweep_limit,
                &workspace.sorted_erased,
            )
        {
            return Err(Error::DecodingFailed);
        }

        let delta_err = self.core.run_bms_for_decode(
            &workspace.known_syndromes,
            &self.evaluation,
            &mut workspace.erasure,
            &workspace.sorted_erased,
            t_max,
            &mut workspace.completer,
        )?;

        if delta_err == 0 {
            return self.decode_post_bms_erasure(erased, workspace);
        }

        self.locate_and_solve(erased, workspace)
    }

    fn decode_pure_erasure(
        &self,
        erased: &[usize],
        sweep_limit: usize,
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        if erased.is_empty() {
            return Err(Error::DecodingFailed);
        }
        if !workspace.erasure.sweep_full_rank(
            &self.evaluation,
            sweep_limit,
            &workspace.sorted_erased,
        ) {
            return Err(Error::DecodingFailed);
        }
        workspace.footprint_syndromes.clear();
        for &row in workspace.erasure.pivot_rows() {
            let Some(pos) = self.core.known_pos_of_basis_index(row) else {
                return Err(Error::DecodingFailed);
            };
            workspace
                .footprint_syndromes
                .push(workspace.known_syndromes[pos]);
        }
        workspace.solver.solve_error_values(
            &self.evaluation,
            workspace.erasure.pivot_rows(),
            &workspace.sorted_erased,
            &workspace.footprint_syndromes,
            &mut workspace.solved_values,
        )?;
        verify_and_finalize(
            &self.evaluation,
            self.core.check_mask(),
            &workspace.known_syndromes,
            erased,
            &mut workspace.seen_bits,
            &workspace.sorted_erased,
            &workspace.solved_values,
            self.designed_distance(),
            &mut workspace.out_positions,
            &mut workspace.out_magnitudes,
        )
    }

    fn decode_post_bms_erasure(
        &self,
        erased: &[usize],
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        if erased.is_empty() {
            return Err(Error::DecodingFailed);
        }
        workspace.footprint_syndromes.clear();
        for &row in workspace.erasure.pivot_rows() {
            workspace
                .footprint_syndromes
                .push(self.core.syndrome_at_index(&workspace.completer, row));
        }
        workspace.solver.solve_error_values(
            &self.evaluation,
            workspace.erasure.pivot_rows(),
            &workspace.sorted_erased,
            &workspace.footprint_syndromes,
            &mut workspace.solved_values,
        )?;
        verify_and_finalize(
            &self.evaluation,
            self.core.check_mask(),
            &workspace.known_syndromes,
            erased,
            &mut workspace.seen_bits,
            &workspace.sorted_erased,
            &workspace.solved_values,
            self.designed_distance(),
            &mut workspace.out_positions,
            &mut workspace.out_magnitudes,
        )
    }

    fn locate_and_solve(
        &self,
        erased: &[usize],
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        let basis = workspace.completer.basis_storage.as_basis();
        let eval_rows = self.evaluation.basis_count();
        workspace.gen_order.clear();
        for gi in 0..basis.len() {
            let terms = basis.terms(gi);
            if terms.iter().any(|&(row, _)| row >= eval_rows) {
                return Err(Error::DecodingFailed);
            }
            workspace.gen_order.push(gi);
        }
        workspace
            .gen_order
            .sort_unstable_by_key(|&gi| basis.terms(gi).len());

        let first_gi = workspace.gen_order[0];
        workspace
            .locate
            .evaluate_first(&self.evaluation, basis.terms(first_gi));
        for &gi in &workspace.gen_order[1..] {
            workspace
                .locate
                .filter_next(&self.evaluation, basis.terms(gi));
        }

        let fp = &workspace.completer.footprint_indices;
        if !workspace
            .locate
            .verify_cardinality_and_erasures(fp.len(), &workspace.sorted_erased)
        {
            return Err(Error::DecodingFailed);
        }

        workspace.footprint_syndromes.clear();
        for &row in fp {
            if row >= eval_rows {
                return Err(Error::DecodingFailed);
            }
            workspace
                .footprint_syndromes
                .push(self.core.syndrome_at_index(&workspace.completer, row));
        }

        workspace.solver.solve_error_values(
            &self.evaluation,
            fp,
            workspace.locate.candidates(),
            &workspace.footprint_syndromes,
            &mut workspace.solved_values,
        )?;

        verify_and_finalize(
            &self.evaluation,
            self.core.check_mask(),
            &workspace.known_syndromes,
            erased,
            &mut workspace.seen_bits,
            workspace.locate.candidates(),
            &workspace.solved_values,
            self.designed_distance(),
            &mut workspace.out_positions,
            &mut workspace.out_magnitudes,
        )
    }
}
