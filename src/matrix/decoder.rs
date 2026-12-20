//! Full bounded-distance HLP matrix decoder with erasure elimination,
//! fast locator root-finding, and guaranteed full-rank direct reconstruction (`C4-A`).

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer};
use gfm::dense::Ple;
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;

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
use crate::matrix::completer::run_completion;
use crate::matrix::validate::{validate_evaluation_and_build_recon, validate_table_and_checks};
use crate::matrix::wb::locate_wb;
use crate::matrix::workspace::{
    DecoderWorkspaceInner, ErasureTransformRef, ModeScratch, NO_SLOT, Workspace,
};
use crate::matrix::wwb::locate_wwb;
use crate::outcome::{Completion, DecodeOutcome, DecodeReport};
use crate::params::Limits;

/// Høholdt–van Lint–Pellikaan (HLP) bounded-distance decoder over an
/// [`OrderTable`] and validated [`EvaluationTable`].
///
/// Construction validates every defined order-table product identity on
/// `evaluation` and enforces the HLP spanning completeness certificate (`C4-A`):
/// `rank(Phi[0..syndrome_horizon, 0..point_count]) == point_count`.
///
/// Decoding uses fast locator root-finding whenever eligible table rows separate
/// the error support and falls back seamlessly to a precomputed full-rank
/// `point_count x point_count` [`Ple`] reconstruction operator when table rows
/// alone do not separate all points, always enforcing `2 * unflagged + erasures < d_FR`
/// and full known-syndrome verification (`C8`).
///
/// Cloning a `Decoder` preserves its internal workspace identity token.
#[derive(Clone, Debug)]
pub struct Decoder<F: FieldBuffer> {
    token: EngineToken,
    order_table: OrderTable<F>,
    checks: CheckMask,
    evaluation: EvaluationTable<F>,
    designed_distance: usize,
    point_count: usize,
    max_errors: usize,
    max_erasures: usize,
    max_stage_len: usize,
    limits: Limits,
    recon_rows: Vec<usize>,
    recon_ple: Ple<F>,
}

impl<F: FieldBuffer> Decoder<F> {
    /// Construct a validated HLP matrix decoder over `order_table`, `checks`,
    /// and `evaluation`.
    ///
    /// # Errors
    ///
    /// - [`Error::ResourceLimit`] if table dimensions exceed [`Limits::max_horizon`]
    ///   or construction-time spanning/reconstruction matrices exceed
    ///   [`Limits::max_workspace_bytes`].
    /// - [`Error::InvalidCheckMask`] if a nonempty check mask has mismatched horizon
    ///   or any unknown stage has `nu(u) == 0`.
    /// - [`Error::InsufficientHorizon`] if `order_table.row_count() > order_table.syndrome_horizon()`,
    ///   `order_table.syndrome_horizon() < evaluation.point_count()`, or
    ///   `evaluation.basis_count() < max(syndrome_horizon, row_count, col_count)`.
    /// - [`Error::InvalidEvaluationTable`] if `evaluation` violates any defined
    ///   order-table product expansion or if `Phi[0..syndrome_horizon, 0..point_count]`
    ///   has rank strictly less than `point_count`.
    /// - [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] on sizing overflow or OOM.
    pub fn new(
        order_table: OrderTable<F>,
        checks: CheckMask,
        evaluation: EvaluationTable<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let validated = validate_table_and_checks(&order_table, &checks, limits)?;
        let (recon_rows, recon_ple) =
            validate_evaluation_and_build_recon(&order_table, &evaluation, limits)?;

        let designed_distance = validated.designed_distance;
        let point_count = evaluation.point_count();
        let max_erasures = max_erasures_cap(point_count, designed_distance);
        let max_errors =
            max_errors_for_erasures_cap(point_count, designed_distance, 0).unwrap_or(0);

        Ok(Self {
            token: EngineToken::new(),
            order_table,
            checks,
            evaluation,
            designed_distance,
            point_count,
            max_errors,
            max_erasures,
            max_stage_len: validated.max_stage_len,
            limits,
            recon_rows,
            recon_ple,
        })
    }

    /// Underlying validated order table.
    #[inline]
    #[must_use]
    pub fn order_table(&self) -> &OrderTable<F> {
        &self.order_table
    }

    /// Underlying validated evaluation table.
    #[inline]
    #[must_use]
    pub fn evaluation_table(&self) -> &EvaluationTable<F> {
        &self.evaluation
    }

    /// Configured known-syndrome check mask.
    #[inline]
    #[must_use]
    pub fn check_mask(&self) -> &CheckMask {
        &self.checks
    }

    /// Certified Feng–Rao designed distance `d_FR >= 1`.
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.designed_distance
    }

    /// Number of evaluation points (codeword length `n`).
    #[inline]
    #[must_use]
    pub const fn point_count(&self) -> usize {
        self.point_count
    }

    /// Maximum unflagged errors decodable with zero erasures:
    /// `min(point_count, floor((d_FR - 1) / 2))`.
    #[inline]
    #[must_use]
    pub const fn max_errors(&self) -> usize {
        self.max_errors
    }

    /// Maximum decodable erasure count: `min(point_count, d_FR - 1)`.
    #[inline]
    #[must_use]
    pub const fn max_erasures(&self) -> usize {
        self.max_erasures
    }

    /// Maximum unflagged errors decodable alongside `erasures` erased coordinates,
    /// or `None` when `erasures > self.max_erasures()`.
    #[inline]
    #[must_use]
    pub const fn max_errors_for_erasures(&self, erasures: usize) -> Option<usize> {
        max_errors_for_erasures_cap(self.point_count, self.designed_distance, erasures)
    }

    /// Configured resource ceilings.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Allocate a reusable zero-steady-state-allocation workspace bound to this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if the workspace exceeds [`Limits::max_workspace_bytes`]
    /// or allocation fails.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::allocate(
            self.token.clone(),
            &self.order_table,
            self.checks.check_count(),
            self.point_count,
            self.max_errors,
            self.max_erasures,
            self.max_stage_len,
            &self.recon_ple,
            self.limits,
        )
    }

    /// Complete all syndromes in `0..self.order_table().syndrome_horizon()` into `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if any unknown stage lacks a strict majority
    /// or the syndrome matrix rank exceeds [`Self::max_errors`].
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    pub fn complete_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F>,
    ) -> Result<Completion<'w, F>, Error> {
        const OP: &str = "matrix::Decoder::complete_syndromes_into";
        assert_same_token(OP, &self.token, &workspace.token);
        assert_known_len::<F>(OP, known_syndromes, self.checks.check_count());

        run_completion(
            &self.order_table,
            &self.checks,
            known_syndromes,
            self.max_errors,
            ErasureTransformRef::empty(),
            &mut workspace.inner.scratch,
        )?;

        Ok(Completion::new(
            &workspace.inner.scratch.syndromes,
            &workspace.inner.scratch.footprint_indices,
        ))
    }

    /// Decode a verified in-radius error pattern from `known_syndromes` with no erasures.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified error pattern satisfying
    /// `2 * error_count < designed_distance` is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `known_syndromes.len() != self.check_mask().check_count()`.
    pub fn decode_syndromes_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        const OP: &str = "matrix::Decoder::decode_syndromes_into";
        assert_same_token(OP, &self.token, &workspace.token);
        assert_known_len::<F>(OP, known_syndromes, self.checks.check_count());

        let report = self.decode_core(
            known_syndromes,
            &[],
            &mut workspace.seen_bits,
            &mut workspace.inner,
        )?;
        Ok(DecodeOutcome::new(
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            report,
        ))
    }

    /// Decode a verified in-radius error-and-erasure pattern from `known_syndromes`
    /// and erased coordinate indices `erased`.
    ///
    /// # Errors
    ///
    /// - [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`.
    /// - [`Error::DecodingFailed`] if no verified pattern satisfying
    ///   `2 * unflagged_errors + erased.len() < designed_distance` is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance, if
    /// `known_syndromes.len() != self.check_mask().check_count()`, or if `erased`
    /// contains out-of-range (`>= point_count`) or duplicate coordinates.
    pub fn decode_syndromes_with_erasures_into<'w>(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        const OP: &str = "matrix::Decoder::decode_syndromes_with_erasures_into";
        assert_same_token(OP, &self.token, &workspace.token);
        assert_known_len::<F>(OP, known_syndromes, self.checks.check_count());
        validate_erasures_e3(OP, erased, self.point_count, &mut workspace.seen_bits);

        if erased.len() > self.max_erasures {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: self.max_erasures,
            });
        }

        let report = self.decode_core(
            known_syndromes,
            erased,
            &mut workspace.seen_bits,
            &mut workspace.inner,
        )?;
        Ok(DecodeOutcome::new(
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            report,
        ))
    }

    /// Decode and correct `word` in place with zero erasures.
    ///
    /// On [`Err`], `word` is guaranteed untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified error pattern within radius
    /// is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance or if
    /// `word.len() != self.point_count() * F::BYTES`.
    pub fn decode_into<'w>(
        &self,
        word: &mut [u8],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        const OP: &str = "matrix::Decoder::decode_into";
        assert_same_token(OP, &self.token, &workspace.token);
        assert_word_len::<F>(OP, word, self.point_count);

        let report = self.decode_word_unchecked(word, &[], workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            report,
        ))
    }

    /// Decode and correct `word` in place given erased coordinate indices `erased`.
    ///
    /// On [`Ok`], every erased lane in `word` is canonicalized even when its
    /// recovered error magnitude is zero. On [`Err`], `word` is guaranteed untouched.
    ///
    /// # Errors
    ///
    /// - [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`.
    /// - [`Error::DecodingFailed`] if no verified pattern within radius is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` does not belong to this decoder instance, if
    /// `word.len() != self.point_count() * F::BYTES`, or if `erased` contains
    /// out-of-range or duplicate coordinates.
    pub fn decode_with_erasures_into<'w>(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        const OP: &str = "matrix::Decoder::decode_with_erasures_into";
        assert_same_token(OP, &self.token, &workspace.token);
        assert_word_len::<F>(OP, word, self.point_count);
        validate_erasures_e3(OP, erased, self.point_count, &mut workspace.seen_bits);

        let report = self.decode_word_unchecked(word, erased, workspace)?;
        Ok(DecodeOutcome::new(
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            report,
        ))
    }

    /// Decode a batch of words sequentially in place.
    ///
    /// Validates every frame's slice lengths and workspace provenance before mutating
    /// any word; per-frame decoding errors remain independent.
    ///
    /// # Panics
    ///
    /// Panics if `words`, `workspaces`, and `results` have differing lengths, if any
    /// word has byte length `!= self.point_count() * F::BYTES`, or if any workspace
    /// does not belong to this decoder instance.
    pub fn decode_batch_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        preflight_batch::<F, _>(
            "matrix::Decoder::decode_batch_into",
            &self.token,
            self.point_count,
            words,
            workspaces,
            results,
            |ws| &ws.token,
        );
        execute_batch_seq(words, workspaces, results, |word, ws| {
            self.decode_word_unchecked(word, &[], ws)
        });
    }

    /// Decode a batch of words with per-frame erasure sets sequentially in place.
    ///
    /// Validates every frame's slice lengths, workspace provenance, and erasure
    /// coordinate sets before mutating any word; per-frame [`Error::TooManyErasures`]
    /// and [`Error::DecodingFailed`] results remain independent.
    ///
    /// # Panics
    ///
    /// Panics if `words`, `erasures`, `workspaces`, and `results` have differing lengths,
    /// if any word has invalid byte length, if any workspace does not belong to this
    /// decoder instance, or if any erasure list contains out-of-range or duplicate coordinates.
    pub fn decode_batch_with_erasures_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        preflight_batch_with_erasures::<F, _>(
            "matrix::Decoder::decode_batch_with_erasures_into",
            &self.token,
            self.point_count,
            words,
            erasures,
            workspaces,
            results,
            |ws| &ws.token,
            |ws| &mut ws.seen_bits,
        );
        execute_batch_with_erasures_seq(words, erasures, workspaces, results, |word, er, ws| {
            self.decode_word_unchecked(word, er, ws)
        });
    }

    /// Decode a batch of words in parallel using Rayon.
    ///
    /// Validates every frame's slice lengths and workspace provenance before mutating
    /// any word; per-frame decoding errors remain independent.
    ///
    /// # Panics
    ///
    /// Panics if `words`, `workspaces`, and `results` have differing lengths, if any
    /// word has invalid byte length, or if any workspace does not belong to this
    /// decoder instance.
    #[cfg(feature = "parallel")]
    pub fn decode_batch_par_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [Workspace<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        preflight_batch::<F, _>(
            "matrix::Decoder::decode_batch_par_into",
            &self.token,
            self.point_count,
            words,
            workspaces,
            results,
            |ws| &ws.token,
        );
        execute_batch_par(words, workspaces, results, |word, ws| {
            self.decode_word_unchecked(word, &[], ws)
        });
    }

    /// Decode a batch of words with per-frame erasure sets in parallel using Rayon.
    ///
    /// Validates every frame's slice lengths, workspace provenance, and erasure
    /// coordinate sets before mutating any word; per-frame decoding errors remain
    /// independent.
    ///
    /// # Panics
    ///
    /// Panics if `words`, `erasures`, `workspaces`, and `results` have differing lengths,
    /// if any word has invalid byte length, if any workspace does not belong to this
    /// decoder instance, or if any erasure list contains out-of-range or duplicate coordinates.
    #[cfg(feature = "parallel")]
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
            "matrix::Decoder::decode_batch_with_erasures_par_into",
            &self.token,
            self.point_count,
            words,
            erasures,
            workspaces,
            results,
            |ws| &ws.token,
            |ws| &mut ws.seen_bits,
        );
        execute_batch_with_erasures_par(words, erasures, workspaces, results, |word, er, ws| {
            self.decode_word_unchecked(word, er, ws)
        });
    }

    /// Execute word syndrome extraction, decoding, and transactional in-place
    /// correction after `E3` preconditions have already been verified.
    fn decode_word_unchecked(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        if erased.len() > self.max_erasures {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: self.max_erasures,
            });
        }

        extract_known_syndromes(
            &self.evaluation,
            &self.checks,
            word,
            &mut workspace.known_buf,
        );
        let report = self.decode_core(
            &workspace.known_buf,
            erased,
            &mut workspace.seen_bits,
            &mut workspace.inner,
        )?;
        apply_correction_and_canonicalize::<F>(
            word,
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            &workspace.inner.sorted_erased,
        );
        Ok(report)
    }

    #[allow(clippy::too_many_lines)]
    fn decode_core(
        &self,
        known_syndromes: &[Elem<F>],
        erased: &[usize],
        seen_bits: &mut [u64],
        inner: &mut DecoderWorkspaceInner<F>,
    ) -> Result<DecodeReport, Error> {
        let rho = erased.len();
        let Some(t_limit) = self.max_errors_for_erasures(rho) else {
            return Err(Error::TooManyErasures {
                count: rho,
                max_erasures: self.max_erasures,
            });
        };

        inner.sorted_erased.clear();
        inner.sorted_erased.extend_from_slice(erased);
        inner.sorted_erased.sort_unstable();

        // Zero-syndrome fast path (safe after `rho <= max_erasures < d_FR <= d_min(C)`).
        if all_syndromes_zero(known_syndromes) {
            inner.out_positions.clear();
            inner.out_magnitudes.clear();
            return Ok(DecodeReport::new(0, 0, rho));
        }

        // Pure-erasure fast path (`t_limit == 0`).
        if t_limit == 0 {
            if rho == 0 {
                return Err(Error::DecodingFailed);
            }
            return self.solve_pure_erasures(known_syndromes, seen_bits, inner);
        }

        // Erasure elimination sweep across all `0..table.row_count()`.
        // Note: per Astra R2 amendment, `r_u < rho` on `0..row_count` is NOT a failure;
        // those `r_u` independent rows still annihilate all `rho` erasures on `0..row_count`,
        // and full represented evaluation rank `n` guarantees direct reconstruction.
        if rho > 0 {
            inner.erasure_scratch.reset(rho);
            let row_count = self.order_table.row_count();
            let max_er = inner.erasure_transform.max_erasures;
            for i in 0..row_count {
                if inner
                    .erasure_scratch
                    .offer_row(&self.evaluation, i, &inner.sorted_erased)
                {
                    let slot = inner.erasure_scratch.rank() - 1;
                    inner.erasure_transform.erasure_slot[i] = slot as u32;
                    inner.erasure_transform.elim_lens[i] = 0;
                } else {
                    inner.erasure_transform.erasure_slot[i] = NO_SLOT;
                    let comb = inner.erasure_scratch.last_combination();
                    let k = comb.len();
                    inner.erasure_transform.elim_lens[i] = k;
                    if k > 0 {
                        let off = i * max_er;
                        inner.erasure_transform.elim_coeffs[off..off + k].copy_from_slice(comb);
                    }
                }
            }
        } else {
            inner.erasure_scratch.reset(0);
        }

        // Complete all `0..syndrome_horizon` syndromes via WB or WWB.
        let (elim, _) = inner
            .erasure_transform
            .as_ref_and_acc(inner.erasure_scratch.pivot_rows());
        run_completion(
            &self.order_table,
            &self.checks,
            known_syndromes,
            t_limit,
            elim,
            &mut inner.scratch,
        )?;

        let t_prime = inner.scratch.footprint_indices.len();
        let r_u = inner.erasure_scratch.rank();

        // Fast Path A: zero unflagged pivots discovered alongside active erasures.
        if t_prime == 0 && rho > 0 {
            if let Ok(report) = self.solve_pure_erasures(known_syndromes, seen_bits, inner) {
                return Ok(report);
            }
            return self.direct_reconstruct(known_syndromes, seen_bits, inner);
        }

        // Fast Path B: extract eligible table locators and solve support directly.
        if t_prime >= 1
            && let Some(locate) = inner.locate_scratch.as_mut()
        {
            let (elim, erasure_term_acc) = inner
                .erasure_transform
                .as_ref_and_acc(inner.erasure_scratch.pivot_rows());
            let emitted = match &mut inner.scratch.mode {
                ModeScratch::Wb(wb) => locate_wb(
                    &self.order_table,
                    &self.evaluation,
                    elim,
                    wb,
                    erasure_term_acc,
                    &mut inner.locator_terms,
                    locate,
                ),
                ModeScratch::Wwb(wwb) => locate_wwb(
                    &self.order_table,
                    &self.evaluation,
                    elim,
                    wwb,
                    erasure_term_acc,
                    &mut inner.locator_terms,
                    locate,
                ),
            };

            if emitted
                && locate.verify_cardinality_and_erasures(t_prime + r_u, &inner.sorted_erased)
            {
                merge_sorted_disjoint(
                    inner.erasure_scratch.pivot_rows(),
                    &inner.scratch.footprint_indices,
                    &mut inner.combined_footprint,
                );
                inner.footprint_syndromes.clear();
                for &row_idx in &inner.combined_footprint {
                    inner
                        .footprint_syndromes
                        .push(inner.scratch.syndromes[row_idx]);
                }

                if inner
                    .solve_ladder
                    .solve_error_values(
                        &self.evaluation,
                        &inner.combined_footprint,
                        locate.candidates(),
                        &inner.footprint_syndromes,
                        &mut inner.solved_values,
                    )
                    .is_ok()
                    && let Ok(report) = verify_and_finalize(
                        &self.evaluation,
                        &self.checks,
                        known_syndromes,
                        &inner.sorted_erased,
                        seen_bits,
                        locate.candidates(),
                        &inner.solved_values,
                        self.designed_distance,
                        &mut inner.out_positions,
                        &mut inner.out_magnitudes,
                    )
                {
                    return Ok(report);
                }
            }
        }

        // Direct Reconstruction Fallback (`C4-A` + Astra R2): guaranteed exact
        // recovery from the completed represented syndromes `0..syndrome_horizon`.
        self.direct_reconstruct(known_syndromes, seen_bits, inner)
    }

    /// Solve a pure-erasure error pattern directly from known checks `checks.known_indices()`.
    ///
    /// By the `C4-A` spanning certificate (`d_min(C) >= d_FR > rho`), the columns of
    /// `Phi[checks, erased]` are unconditionally full rank `rho`.
    fn solve_pure_erasures(
        &self,
        known_syndromes: &[Elem<F>],
        seen_bits: &mut [u64],
        inner: &mut DecoderWorkspaceInner<F>,
    ) -> Result<DecodeReport, Error> {
        let rho = inner.sorted_erased.len();
        inner.erasure_scratch.reset(rho);
        inner.footprint_syndromes.clear();

        for (known_pos, &basis_row) in self.checks.known_indices().iter().enumerate() {
            if inner
                .erasure_scratch
                .offer_row(&self.evaluation, basis_row, &inner.sorted_erased)
            {
                inner.footprint_syndromes.push(known_syndromes[known_pos]);
                if inner.erasure_scratch.rank() == rho {
                    break;
                }
            }
        }

        if inner.erasure_scratch.rank() != rho {
            return Err(Error::DecodingFailed);
        }

        inner.solve_ladder.solve_error_values(
            &self.evaluation,
            inner.erasure_scratch.pivot_rows(),
            &inner.sorted_erased,
            &inner.footprint_syndromes,
            &mut inner.solved_values,
        )?;

        verify_and_finalize(
            &self.evaluation,
            &self.checks,
            known_syndromes,
            &inner.sorted_erased,
            seen_bits,
            &inner.sorted_erased,
            &inner.solved_values,
            self.designed_distance,
            &mut inner.out_positions,
            &mut inner.out_magnitudes,
        )
    }

    /// Reconstruct all `point_count` error coordinates directly via the precomputed
    /// full-rank `point_count x point_count` [`Ple`] operator (`C4-A`), then filter
    /// nonzeros and verify both the bounded-distance inequality and all known checks.
    fn direct_reconstruct(
        &self,
        known_syndromes: &[Elem<F>],
        seen_bits: &mut [u64],
        inner: &mut DecoderWorkspaceInner<F>,
    ) -> Result<DecodeReport, Error> {
        for (k, &row_idx) in self.recon_rows.iter().enumerate() {
            inner.recon_rhs.set(k, 0, inner.scratch.syndromes[row_idx]);
        }
        self.recon_ple
            .solve_into(
                &inner.recon_rhs,
                &mut inner.recon_out,
                &mut inner.recon_scratch,
            )
            .map_err(|_| Error::DecodingFailed)?;
        for p in 0..self.point_count {
            inner.recon_values[p] = inner.recon_out.get(p, 0);
        }
        verify_and_finalize(
            &self.evaluation,
            &self.checks,
            known_syndromes,
            &inner.sorted_erased,
            seen_bits,
            &inner.all_positions,
            &inner.recon_values,
            self.designed_distance,
            &mut inner.out_positions,
            &mut inner.out_magnitudes,
        )
    }
}

/// Merge two strictly ascending disjoint index slices into `out` in ascending order.
fn merge_sorted_disjoint(a: &[usize], b: &[usize], out: &mut Vec<usize>) {
    out.clear();
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < a.len() && ib < b.len() {
        if a[ia] < b[ib] {
            out.push(a[ia]);
            ia += 1;
        } else {
            out.push(b[ib]);
            ib += 1;
        }
    }
    out.extend_from_slice(&a[ia..]);
    out.extend_from_slice(&b[ib..]);
}
