//! Pre-allocated opaque workspaces for [`crate::matrix::Completer`] and
//! [`crate::matrix::Decoder`] (`A4` zero steady-state allocations).

use alloc::vec::Vec;
use core::fmt;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer};
use gfm::dense::{Matrix, Ple, SolveScratch};
use order_domain::bounds::{OrderKind, OrderTable};

use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::{SolveLadder, dot_product_fast, estimate_gfm_matrix_bytes};
use crate::geometry::{
    bitset_words, charge_bytes, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes,
};
use crate::identity::EngineToken;
use crate::locate::LocateScratch;
use crate::params::Limits;

pub(crate) const NO_PIVOT: u32 = u32::MAX;
pub(crate) const NO_SLOT: u32 = u32::MAX;

/// Immutable borrowed view of the active frame's erasure row-elimination state.
#[derive(Clone, Copy)]
pub(crate) struct ErasureTransformRef<'a, F: FieldBuffer> {
    pub(crate) max_erasures: usize,
    pub(crate) delta_u: &'a [usize],
    pub(crate) erasure_slot: &'a [u32],
    pub(crate) elim_lens: &'a [usize],
    pub(crate) elim_coeffs: &'a [Elem<F>],
}

impl<F: FieldBuffer> ErasureTransformRef<'_, F> {
    /// Construct an inactive (zero-erasure) transform view.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            max_erasures: 0,
            delta_u: &[],
            erasure_slot: &[],
            elim_lens: &[],
            elim_coeffs: &[],
        }
    }

    /// Returns `true` if at least one row is masked by erasure elimination.
    #[inline]
    pub(crate) const fn is_active(&self) -> bool {
        !self.delta_u.is_empty()
    }

    /// Returns `Some(slot)` (`0..r_u`) if `row` is an erasure pivot row (`row in Delta_U`),
    /// or `None` if `row` is unmasked.
    #[inline]
    pub(crate) fn slot_of(&self, row: usize) -> Option<usize> {
        if !self.is_active() {
            return None;
        }
        let raw = self.erasure_slot[row];
        if raw == NO_SLOT {
            None
        } else {
            Some(raw as usize)
        }
    }

    /// Elimination coefficients `c[0..k]` for unmasked `row`, satisfying
    /// `eval[row, U] == sum_{a < k} c[a] * eval[delta_u[a], U]` with all `delta_u[a] < row`.
    #[inline]
    pub(crate) fn row_coeffs(&self, row: usize) -> &[Elem<F>] {
        if !self.is_active() {
            return &[];
        }
        let len = self.elim_lens[row];
        if len == 0 {
            return &[];
        }
        let off = row * self.max_erasures;
        &self.elim_coeffs[off..off + len]
    }
}

/// Pre-allocated per-row erasure elimination buffers owned by [`Workspace`].
pub(crate) struct ErasureTransform<F: FieldBuffer> {
    pub(crate) max_erasures: usize,
    pub(crate) erasure_slot: Vec<u32>,
    pub(crate) elim_lens: Vec<usize>,
    pub(crate) elim_coeffs: Vec<Elem<F>>,
    pub(crate) erasure_term_acc: Vec<Elem<F>>,
}

impl<F: FieldBuffer> ErasureTransform<F> {
    pub(crate) fn new(
        row_count: usize,
        max_erasures: usize,
        active_cap: bool,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        if !active_cap || max_erasures == 0 {
            return Ok(Self {
                max_erasures: 0,
                erasure_slot: Vec::new(),
                elim_lens: Vec::new(),
                elim_coeffs: Vec::new(),
                erasure_term_acc: Vec::new(),
            });
        }

        let slot_bytes = vec_bytes::<u32>(row_count, "matrix erasure row slots")?;
        let lens_bytes = vec_bytes::<usize>(row_count, "matrix erasure elim lengths")?;
        let coeff_count = checked_mul(row_count, max_erasures, "matrix erasure elim coeffs")?;
        let coeff_bytes = vec_bytes::<Elem<F>>(coeff_count, "matrix erasure elim coeffs")?;
        let acc_bytes = vec_bytes::<Elem<F>>(max_erasures, "matrix erasure term accumulator")?;

        charge_bytes(budget, slot_bytes, "matrix erasure row slots", limits)?;
        charge_bytes(budget, lens_bytes, "matrix erasure elim lengths", limits)?;
        charge_bytes(budget, coeff_bytes, "matrix erasure elim coeffs", limits)?;
        charge_bytes(budget, acc_bytes, "matrix erasure term accumulator", limits)?;

        Ok(Self {
            max_erasures,
            erasure_slot: try_vec_with_elem(NO_SLOT, row_count, "matrix erasure row slots")?,
            elim_lens: try_vec_with_elem(0usize, row_count, "matrix erasure elim lengths")?,
            elim_coeffs: try_vec_with_elem(
                Elem::<F>::ZERO,
                coeff_count,
                "matrix erasure elim coeffs",
            )?,
            erasure_term_acc: try_vec_with_elem(
                Elem::<F>::ZERO,
                max_erasures,
                "matrix erasure term accumulator",
            )?,
        })
    }

    #[inline]
    pub(crate) fn as_ref_and_acc<'a>(
        &'a mut self,
        delta_u: &'a [usize],
    ) -> (ErasureTransformRef<'a, F>, &'a mut [Elem<F>]) {
        let view = if delta_u.is_empty() {
            ErasureTransformRef::empty()
        } else {
            ErasureTransformRef {
                max_erasures: self.max_erasures,
                delta_u,
                erasure_slot: &self.erasure_slot,
                elim_lens: &self.elim_lens,
                elim_coeffs: &self.elim_coeffs,
            }
        };
        (view, &mut self.erasure_term_acc)
    }
}

/// Pre-allocated scratch for [`OrderKind::WellBehaving`] incremental Schur-complement LU.
pub(crate) struct WbScratch<F: FieldBuffer> {
    pub(crate) stride_bytes: usize,
    pub(crate) alpha_bytes: Vec<u8>,
    pub(crate) u_t_bytes: Vec<u8>,
    pub(crate) pivot_of_row: Vec<u32>,
    pub(crate) pivot_of_col: Vec<u32>,
    pub(crate) pivot_rows: Vec<usize>,
    pub(crate) pivot_cols: Vec<usize>,
    pub(crate) pivot_inv: Vec<Elem<F>>,
    pub(crate) sorted_perm: Vec<usize>,
    pub(crate) loc_coeffs: Vec<Elem<F>>,
    pub(crate) erased_s_raw: Vec<Elem<F>>,
}

impl<F: FieldBuffer> WbScratch<F> {
    pub(crate) fn new(
        row_count: usize,
        col_count: usize,
        t_cap: usize,
        erasure_cap: usize,
        with_locators: bool,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        if t_cap == 0 {
            return Ok(Self {
                stride_bytes: 0,
                alpha_bytes: Vec::new(),
                u_t_bytes: Vec::new(),
                pivot_of_row: Vec::new(),
                pivot_of_col: Vec::new(),
                pivot_rows: Vec::new(),
                pivot_cols: Vec::new(),
                pivot_inv: Vec::new(),
                sorted_perm: Vec::new(),
                loc_coeffs: Vec::new(),
                erased_s_raw: Vec::new(),
            });
        }

        let stride_bytes = checked_mul(t_cap, F::BYTES, "matrix wb stride")?;
        let alpha_len = checked_mul(row_count, stride_bytes, "matrix wb alpha")?;
        let u_t_len = checked_mul(col_count, stride_bytes, "matrix wb u_t")?;
        let piv_row_map_bytes = vec_bytes::<u32>(row_count, "matrix wb pivot_of_row")?;
        let piv_col_map_bytes = vec_bytes::<u32>(col_count, "matrix wb pivot_of_col")?;
        let piv_idx_bytes = vec_bytes::<usize>(t_cap, "matrix wb pivot indices")?;
        let piv_inv_bytes = vec_bytes::<Elem<F>>(t_cap, "matrix wb pivot inverses")?;
        let erased_raw_len = checked_mul(erasure_cap, col_count, "matrix wb erased raw rows")?;
        let erased_raw_bytes = vec_bytes::<Elem<F>>(erased_raw_len, "matrix wb erased raw rows")?;

        charge_bytes(budget, alpha_len, "matrix wb alpha", limits)?;
        charge_bytes(budget, u_t_len, "matrix wb u_t", limits)?;
        charge_bytes(budget, piv_row_map_bytes, "matrix wb pivot_of_row", limits)?;
        charge_bytes(budget, piv_col_map_bytes, "matrix wb pivot_of_col", limits)?;
        charge_bytes(budget, piv_idx_bytes, "matrix wb pivot_rows", limits)?;
        charge_bytes(budget, piv_idx_bytes, "matrix wb pivot_cols", limits)?;
        charge_bytes(budget, piv_inv_bytes, "matrix wb pivot_inv", limits)?;
        charge_bytes(
            budget,
            erased_raw_bytes,
            "matrix wb erased raw rows",
            limits,
        )?;

        let (sorted_perm, loc_coeffs) = if with_locators {
            charge_bytes(budget, piv_idx_bytes, "matrix wb sorted_perm", limits)?;
            charge_bytes(budget, piv_inv_bytes, "matrix wb loc_coeffs", limits)?;
            (
                try_reserve_vec(t_cap, "matrix wb sorted_perm")?,
                try_vec_with_elem(Elem::<F>::ZERO, t_cap, "matrix wb loc_coeffs")?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            stride_bytes,
            alpha_bytes: try_vec_with_elem(0u8, alpha_len, "matrix wb alpha")?,
            u_t_bytes: try_vec_with_elem(0u8, u_t_len, "matrix wb u_t")?,
            pivot_of_row: try_vec_with_elem(NO_PIVOT, row_count, "matrix wb pivot_of_row")?,
            pivot_of_col: try_vec_with_elem(NO_PIVOT, col_count, "matrix wb pivot_of_col")?,
            pivot_rows: try_reserve_vec(t_cap, "matrix wb pivot_rows")?,
            pivot_cols: try_reserve_vec(t_cap, "matrix wb pivot_cols")?,
            pivot_inv: try_reserve_vec(t_cap, "matrix wb pivot_inv")?,
            sorted_perm,
            loc_coeffs,
            erased_s_raw: try_vec_with_elem(
                Elem::<F>::ZERO,
                erased_raw_len,
                "matrix wb erased raw rows",
            )?,
        })
    }

    #[inline]
    pub(crate) fn get_alpha(&self, row: usize, piv: usize) -> Elem<F> {
        let off = row * self.stride_bytes + piv * F::BYTES;
        F::decode(&self.alpha_bytes[off..off + F::BYTES])
    }

    #[inline]
    pub(crate) fn set_alpha(&mut self, row: usize, piv: usize, val: Elem<F>) {
        let off = row * self.stride_bytes + piv * F::BYTES;
        F::encode(&mut self.alpha_bytes[off..off + F::BYTES], val);
    }

    #[inline]
    pub(crate) fn set_u_t(&mut self, col: usize, piv: usize, val: Elem<F>) {
        let off = col * self.stride_bytes + piv * F::BYTES;
        F::encode(&mut self.u_t_bytes[off..off + F::BYTES], val);
    }

    #[inline]
    pub(crate) fn dot(&self, row: usize, col: usize, r: usize) -> Elem<F> {
        if r == 0 {
            return Elem::<F>::ZERO;
        }
        let width = r * F::BYTES;
        let a_off = row * self.stride_bytes;
        let u_off = col * self.stride_bytes;
        dot_product_fast::<F>(
            &self.alpha_bytes[a_off..a_off + width],
            &self.u_t_bytes[u_off..u_off + width],
        )
    }
}

/// Pre-allocated scratch for [`OrderKind::WeaklyWellBehaving`] exact local prefix-rank voting.
pub(crate) struct WwbScratch<F: FieldBuffer> {
    pub(crate) s_mat: Vec<Elem<F>>,
    pub(crate) usable_rows: Vec<usize>,
    pub(crate) local_cols: Vec<usize>,
    pub(crate) echelon: Vec<Elem<F>>,
    pub(crate) b_piv: Vec<Elem<F>>,
    pub(crate) echelon_piv_cols: Vec<usize>,
    pub(crate) row_work: Vec<Elem<F>>,
    pub(crate) pivots: Vec<usize>,
    pub(crate) trans: Vec<Elem<F>>,
    pub(crate) loc_coeffs: Vec<Elem<F>>,
    pub(crate) cur_comb: Vec<Elem<F>>,
}

impl<F: FieldBuffer> WwbScratch<F> {
    pub(crate) fn new(
        row_count: usize,
        col_count: usize,
        t_cap: usize,
        with_locators: bool,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        if t_cap == 0 {
            return Ok(Self {
                s_mat: Vec::new(),
                usable_rows: Vec::new(),
                local_cols: Vec::new(),
                echelon: Vec::new(),
                b_piv: Vec::new(),
                echelon_piv_cols: Vec::new(),
                row_work: Vec::new(),
                pivots: Vec::new(),
                trans: Vec::new(),
                loc_coeffs: Vec::new(),
                cur_comb: Vec::new(),
            });
        }

        let s_len = checked_mul(row_count, col_count, "matrix wwb s_mat")?;
        let s_bytes = vec_bytes::<Elem<F>>(s_len, "matrix wwb s_mat")?;
        let usable_bytes = vec_bytes::<usize>(row_count, "matrix wwb usable_rows")?;
        let cols_idx_bytes = vec_bytes::<usize>(col_count, "matrix wwb local_cols")?;
        let ech_len = checked_mul(t_cap, col_count, "matrix wwb echelon")?;
        let ech_bytes = vec_bytes::<Elem<F>>(ech_len, "matrix wwb echelon")?;
        let t_elem_bytes = vec_bytes::<Elem<F>>(t_cap, "matrix wwb b_piv")?;
        let t_idx_bytes = vec_bytes::<usize>(t_cap, "matrix wwb pivot indices")?;
        let row_work_bytes = vec_bytes::<Elem<F>>(col_count, "matrix wwb row_work")?;

        charge_bytes(budget, s_bytes, "matrix wwb s_mat", limits)?;
        charge_bytes(budget, usable_bytes, "matrix wwb usable_rows", limits)?;
        charge_bytes(budget, cols_idx_bytes, "matrix wwb local_cols", limits)?;
        charge_bytes(budget, ech_bytes, "matrix wwb echelon", limits)?;
        charge_bytes(budget, t_elem_bytes, "matrix wwb b_piv", limits)?;
        charge_bytes(budget, t_idx_bytes, "matrix wwb echelon_piv_cols", limits)?;
        charge_bytes(budget, row_work_bytes, "matrix wwb row_work", limits)?;
        charge_bytes(budget, t_idx_bytes, "matrix wwb pivots", limits)?;

        let (trans, loc_coeffs, cur_comb) = if with_locators {
            let trans_len = checked_mul(t_cap, t_cap, "matrix wwb locator transform")?;
            let trans_bytes = vec_bytes::<Elem<F>>(trans_len, "matrix wwb locator transform")?;
            charge_bytes(budget, trans_bytes, "matrix wwb locator transform", limits)?;
            charge_bytes(budget, t_elem_bytes, "matrix wwb loc_coeffs", limits)?;
            charge_bytes(budget, t_elem_bytes, "matrix wwb cur_comb", limits)?;
            (
                try_vec_with_elem(Elem::<F>::ZERO, trans_len, "matrix wwb locator transform")?,
                try_vec_with_elem(Elem::<F>::ZERO, t_cap, "matrix wwb loc_coeffs")?,
                try_vec_with_elem(Elem::<F>::ZERO, t_cap, "matrix wwb cur_comb")?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            s_mat: try_vec_with_elem(Elem::<F>::ZERO, s_len, "matrix wwb s_mat")?,
            usable_rows: try_reserve_vec(row_count, "matrix wwb usable_rows")?,
            local_cols: try_reserve_vec(col_count, "matrix wwb local_cols")?,
            echelon: try_vec_with_elem(Elem::<F>::ZERO, ech_len, "matrix wwb echelon")?,
            b_piv: try_vec_with_elem(Elem::<F>::ZERO, t_cap, "matrix wwb b_piv")?,
            echelon_piv_cols: try_reserve_vec(t_cap, "matrix wwb echelon_piv_cols")?,
            row_work: try_vec_with_elem(Elem::<F>::ZERO, col_count, "matrix wwb row_work")?,
            pivots: try_reserve_vec(t_cap, "matrix wwb pivots")?,
            trans,
            loc_coeffs,
            cur_comb,
        })
    }
}

/// Mode-specialized completion scratch selected from [`OrderTable::kind`].
pub(crate) enum ModeScratch<F: FieldBuffer> {
    Wb(WbScratch<F>),
    Wwb(WwbScratch<F>),
}

/// Shared syndrome-completion scratch used by both [`CompleterWorkspace`] and [`Workspace`].
pub(crate) struct CompletionScratch<F: FieldBuffer> {
    pub(crate) syndromes: Vec<Elem<F>>,
    pub(crate) footprint_indices: Vec<usize>,
    pub(crate) votes: Vec<Elem<F>>,
    pub(crate) mode: ModeScratch<F>,
}

impl<F: FieldBuffer> CompletionScratch<F> {
    pub(crate) fn new(
        table: &OrderTable<F>,
        t_cap: usize,
        max_stage_len: usize,
        erasure_cap: usize,
        with_locators: bool,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let horizon = table.syndrome_horizon();
        let syn_bytes = vec_bytes::<Elem<F>>(horizon, "matrix completed syndromes")?;
        let fp_bytes = vec_bytes::<usize>(t_cap, "matrix footprint indices")?;
        let votes_cap = if t_cap > 0 { max_stage_len } else { 0 };
        let vote_bytes = vec_bytes::<Elem<F>>(votes_cap, "matrix stage votes")?;

        charge_bytes(budget, syn_bytes, "matrix completed syndromes", limits)?;
        charge_bytes(budget, fp_bytes, "matrix footprint indices", limits)?;
        charge_bytes(budget, vote_bytes, "matrix stage votes", limits)?;

        let mode = match table.kind() {
            OrderKind::WellBehaving => ModeScratch::Wb(WbScratch::new(
                table.row_count(),
                table.col_count(),
                t_cap,
                erasure_cap,
                with_locators,
                budget,
                limits,
            )?),
            OrderKind::WeaklyWellBehaving => ModeScratch::Wwb(WwbScratch::new(
                table.row_count(),
                table.col_count(),
                t_cap,
                with_locators,
                budget,
                limits,
            )?),
        };

        Ok(Self {
            syndromes: try_vec_with_elem(Elem::<F>::ZERO, horizon, "matrix completed syndromes")?,
            footprint_indices: try_reserve_vec(t_cap, "matrix footprint indices")?,
            votes: try_reserve_vec(votes_cap, "matrix stage votes")?,
            mode,
        })
    }
}

/// Opaque pre-allocated workspace for [`crate::matrix::Completer`].
///
/// Allocated once via [`crate::matrix::Completer::workspace`] and reused across
/// calls to [`crate::matrix::Completer::complete_syndromes_into`] with zero
/// steady-state heap allocations.
pub struct CompleterWorkspace<F: FieldBuffer> {
    pub(crate) token: EngineToken,
    pub(crate) horizon: usize,
    pub(crate) t_cap: usize,
    pub(crate) scratch: CompletionScratch<F>,
}

impl<F: FieldBuffer> fmt::Debug for CompleterWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompleterWorkspace")
            .field("field", &F::NAME)
            .field("horizon", &self.horizon)
            .field("max_errors", &self.t_cap)
            .finish_non_exhaustive()
    }
}

/// Inner mutable scratch of [`Workspace`], separated from `known_buf` and `seen_bits`
/// so syndrome extraction and decoding execute with disjoint borrows and zero copying.
pub(crate) struct DecoderWorkspaceInner<F: FieldBuffer> {
    pub(crate) scratch: CompletionScratch<F>,
    pub(crate) sorted_erased: Vec<usize>,
    pub(crate) erasure_scratch: ErasureScratch<F>,
    pub(crate) erasure_transform: ErasureTransform<F>,
    pub(crate) locator_terms: Vec<(usize, Elem<F>)>,
    pub(crate) locate_scratch: Option<LocateScratch<F>>,
    pub(crate) combined_footprint: Vec<usize>,
    pub(crate) footprint_syndromes: Vec<Elem<F>>,
    pub(crate) solved_values: Vec<Elem<F>>,
    pub(crate) solve_ladder: SolveLadder<F>,
    pub(crate) recon_rhs: Matrix<F>,
    pub(crate) recon_out: Matrix<F>,
    pub(crate) recon_scratch: SolveScratch<F>,
    pub(crate) recon_values: Vec<Elem<F>>,
    pub(crate) all_positions: Vec<usize>,
    pub(crate) out_positions: Vec<usize>,
    pub(crate) out_magnitudes: Vec<Elem<F>>,
}

/// Opaque pre-allocated workspace for [`crate::matrix::Decoder`].
///
/// Allocated once via [`crate::matrix::Decoder::workspace`] and reused across
/// syndrome completion, single-frame decoding, and batch decoding with zero
/// steady-state heap allocations.
pub struct Workspace<F: FieldBuffer> {
    pub(crate) token: EngineToken,
    pub(crate) point_count: usize,
    pub(crate) max_errors: usize,
    pub(crate) max_erasures: usize,
    pub(crate) known_buf: Vec<Elem<F>>,
    pub(crate) seen_bits: Vec<u64>,
    pub(crate) inner: DecoderWorkspaceInner<F>,
}

impl<F: FieldBuffer> fmt::Debug for Workspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("field", &F::NAME)
            .field("point_count", &self.point_count)
            .field("max_errors", &self.max_errors)
            .field("max_erasures", &self.max_erasures)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Workspace<F> {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn allocate(
        token: EngineToken,
        table: &OrderTable<F>,
        check_count: usize,
        point_count: usize,
        max_errors: usize,
        max_erasures: usize,
        max_stage_len: usize,
        recon_ple: &Ple<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut budget = 0usize;

        let known_bytes = vec_bytes::<Elem<F>>(check_count, "matrix known syndromes buffer")?;
        let bit_words = bitset_words(point_count);
        let bit_bytes = vec_bytes::<u64>(bit_words, "matrix erasure bitset")?;
        let sorted_er_bytes = vec_bytes::<usize>(max_erasures, "matrix sorted erasures")?;
        let fp_idx_bytes = vec_bytes::<usize>(max_erasures, "matrix combined footprint")?;
        let fp_syn_bytes = vec_bytes::<Elem<F>>(max_erasures, "matrix footprint syndromes")?;
        let out_pos_bytes = vec_bytes::<usize>(point_count, "matrix output positions")?;
        let out_mag_bytes = vec_bytes::<Elem<F>>(point_count, "matrix output magnitudes")?;

        charge_bytes(
            &mut budget,
            known_bytes,
            "matrix known syndromes buffer",
            limits,
        )?;
        charge_bytes(&mut budget, bit_bytes, "matrix erasure bitset", limits)?;
        charge_bytes(
            &mut budget,
            sorted_er_bytes,
            "matrix sorted erasures",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            fp_idx_bytes,
            "matrix combined footprint",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            fp_syn_bytes,
            "matrix footprint syndromes",
            limits,
        )?;
        charge_bytes(&mut budget, fp_syn_bytes, "matrix solved values", limits)?;
        charge_bytes(
            &mut budget,
            out_pos_bytes,
            "matrix output positions",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            out_mag_bytes,
            "matrix output magnitudes",
            limits,
        )?;

        let erasure_cap_wb = if max_errors > 0 { max_erasures } else { 0 };
        let scratch = CompletionScratch::new(
            table,
            max_errors,
            max_stage_len,
            erasure_cap_wb,
            max_errors > 0,
            &mut budget,
            limits,
        )?;

        let erasure_scratch = ErasureScratch::new(max_erasures, &mut budget, limits)?;
        let erasure_transform = ErasureTransform::new(
            table.row_count(),
            max_erasures,
            max_errors > 0,
            &mut budget,
            limits,
        )?;

        let (locator_terms, locate_scratch) = if max_errors > 0 {
            let max_terms = 1usize
                .saturating_add(max_errors)
                .saturating_add(max_erasures)
                .min(table.row_count());
            let term_bytes = vec_bytes::<(usize, Elem<F>)>(max_terms, "matrix locator terms")?;
            charge_bytes(&mut budget, term_bytes, "matrix locator terms", limits)?;
            (
                try_reserve_vec(max_terms, "matrix locator terms")?,
                Some(LocateScratch::new(
                    point_count,
                    max_terms,
                    &mut budget,
                    limits,
                )?),
            )
        } else {
            (Vec::new(), None)
        };

        let solve_ladder = SolveLadder::new(max_erasures, &mut budget, limits)?;

        // Pre-allocated and pre-warmed direct-reconstruction buffers (`point_count x 1`).
        let rhs_bytes = estimate_gfm_matrix_bytes::<F>(point_count, 1, "matrix recon rhs")?;
        let scratch_meta = checked_mul(point_count, 2 * size_of::<usize>(), "matrix recon meta")?;
        charge_bytes(&mut budget, rhs_bytes, "matrix recon rhs", limits)?;
        charge_bytes(&mut budget, rhs_bytes, "matrix recon out", limits)?;
        charge_bytes(&mut budget, rhs_bytes, "matrix recon scratch", limits)?;
        charge_bytes(
            &mut budget,
            scratch_meta,
            "matrix recon scratch meta",
            limits,
        )?;
        charge_bytes(&mut budget, out_mag_bytes, "matrix recon values", limits)?;
        charge_bytes(&mut budget, out_pos_bytes, "matrix all positions", limits)?;

        let recon_rhs =
            Matrix::<F>::zeros(point_count, 1).map_err(|_| Error::GeometryOverflow {
                resource: "matrix recon rhs",
            })?;
        let mut recon_out =
            Matrix::<F>::zeros(point_count, 1).map_err(|_| Error::GeometryOverflow {
                resource: "matrix recon out",
            })?;
        let mut recon_scratch = SolveScratch::<F>::new();
        // Pre-warm `recon_scratch` once at workspace construction so steady-state
        // direct reconstruction executes with zero heap allocations.
        let _ = recon_ple.solve_into(&recon_rhs, &mut recon_out, &mut recon_scratch);

        let recon_values = try_vec_with_elem(Elem::<F>::ZERO, point_count, "matrix recon values")?;
        let mut all_positions = try_reserve_vec(point_count, "matrix all positions")?;
        for pos in 0..point_count {
            all_positions.push(pos);
        }

        let inner = DecoderWorkspaceInner {
            scratch,
            sorted_erased: try_reserve_vec(max_erasures, "matrix sorted erasures")?,
            erasure_scratch,
            erasure_transform,
            locator_terms,
            locate_scratch,
            combined_footprint: try_reserve_vec(max_erasures, "matrix combined footprint")?,
            footprint_syndromes: try_reserve_vec(max_erasures, "matrix footprint syndromes")?,
            solved_values: try_reserve_vec(max_erasures, "matrix solved values")?,
            solve_ladder,
            recon_rhs,
            recon_out,
            recon_scratch,
            recon_values,
            all_positions,
            out_positions: try_reserve_vec(point_count, "matrix output positions")?,
            out_magnitudes: try_reserve_vec(point_count, "matrix output magnitudes")?,
        };

        Ok(Self {
            token,
            point_count,
            max_errors,
            max_erasures,
            known_buf: try_reserve_vec(check_count, "matrix known syndromes buffer")?,
            seen_bits: try_vec_with_elem(0u64, bit_words, "matrix erasure bitset")?,
            inner,
        })
    }
}
