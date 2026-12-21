//! Pre-allocated zero-steady-state-allocation workspaces for [`crate::monomial`].

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::{MultiIndex, Term};

use super::validate::WorkspaceProfile;
use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::SolveLadder;
use crate::geometry::{
    bitset_words, charge_bytes, checked_add, checked_mul, try_reserve_vec, try_vec_with_elem,
    vec_bytes,
};
use crate::identity::EngineToken;
use crate::locate::LocateScratch;
use crate::params::Limits;

/// Compact pre-allocated `u64` bitset over `0..bits`.
#[derive(Clone, Debug)]
pub(crate) struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    pub(crate) fn new(
        bits: usize,
        resource: &'static str,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let word_count = bitset_words(bits);
        let bytes = vec_bytes::<u64>(word_count, resource)?;
        charge_bytes(budget, bytes, resource, limits)?;
        Ok(Self {
            words: try_vec_with_elem(0u64, word_count, resource)?,
        })
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    pub(crate) fn copy_from(&mut self, other: &Self) {
        self.words.copy_from_slice(&other.words);
    }

    #[inline]
    pub(crate) fn contains(&self, idx: usize) -> bool {
        (self.words[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    pub(crate) fn insert(&mut self, idx: usize) {
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(crate) fn remove(&mut self, idx: usize) {
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    pub(crate) fn collect_indices_into(&self, out: &mut Vec<usize>) {
        out.clear();
        for (word_idx, &word) in self.words.iter().enumerate() {
            let mut bits = word;
            let base = word_idx << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                out.push(base + tz);
                bits &= bits - 1;
            }
        }
    }
}

/// Flat CSR arena storing monic interior locator polynomials over `0..grid_len`.
pub(crate) struct PolyArena<F: FieldBuffer> {
    heads: Vec<usize>,
    offsets: Vec<usize>,
    terms: Vec<(u32, Elem<F>)>,
}

impl<F: FieldBuffer> PolyArena<F> {
    pub(crate) fn new(
        max_polys: usize,
        max_terms_per_poly: usize,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let offsets_cap = checked_add(max_polys, 1, "monomial locator arena offsets")?;
        let terms_cap = checked_mul(
            max_polys,
            max_terms_per_poly,
            "monomial locator arena terms",
        )?;

        charge_bytes(
            budget,
            vec_bytes::<usize>(max_polys, "monomial locator heads")?,
            "monomial locator heads",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(offsets_cap, "monomial locator offsets")?,
            "monomial locator offsets",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<(u32, Elem<F>)>(terms_cap, "monomial locator terms")?,
            "monomial locator terms",
            limits,
        )?;

        let heads = try_reserve_vec(max_polys, "monomial locator heads")?;
        let mut offsets = try_reserve_vec(offsets_cap, "monomial locator offsets")?;
        offsets.push(0);
        let terms = try_reserve_vec(terms_cap, "monomial locator terms")?;
        Ok(Self {
            heads,
            offsets,
            terms,
        })
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.heads.clear();
        self.offsets.clear();
        self.offsets.push(0);
        self.terms.clear();
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.heads.len()
    }

    #[inline]
    pub(crate) fn capacity_polys(&self) -> usize {
        self.heads.capacity()
    }

    #[inline]
    pub(crate) fn head(&self, idx: usize) -> usize {
        self.heads[idx]
    }

    #[inline]
    pub(crate) fn terms_of(&self, idx: usize) -> &[(u32, Elem<F>)] {
        &self.terms[self.offsets[idx]..self.offsets[idx + 1]]
    }

    #[inline]
    pub(crate) fn push_term(&mut self, basis_idx: u32, coeff: Elem<F>) {
        self.terms.push((basis_idx, coeff));
    }

    #[inline]
    pub(crate) fn finish_poly(&mut self, head: usize) {
        self.heads.push(head);
        self.offsets.push(self.terms.len());
    }

    #[inline]
    pub(crate) fn copy_poly_from(&mut self, src: &Self, src_idx: usize) {
        self.terms.extend_from_slice(src.terms_of(src_idx));
        self.finish_poly(src.head(src_idx));
    }
}

/// Flat CSR arena storing maximal failure witnesses `g_mu` in `G`.
pub(crate) struct WitnessArena<F: FieldBuffer> {
    mus: Vec<usize>,
    discrep_invs: Vec<Elem<F>>,
    offsets: Vec<usize>,
    terms: Vec<(u32, Elem<F>)>,
}

impl<F: FieldBuffer> WitnessArena<F> {
    pub(crate) fn new(
        max_witnesses: usize,
        max_terms_per_poly: usize,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let offsets_cap = checked_add(max_witnesses, 1, "monomial witness offsets")?;
        let terms_cap = checked_mul(max_witnesses, max_terms_per_poly, "monomial witness terms")?;

        charge_bytes(
            budget,
            vec_bytes::<usize>(max_witnesses, "monomial witness mus")?,
            "monomial witness mus",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<Elem<F>>(max_witnesses, "monomial witness discrepancies")?,
            "monomial witness discrepancies",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(offsets_cap, "monomial witness offsets")?,
            "monomial witness offsets",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<(u32, Elem<F>)>(terms_cap, "monomial witness terms")?,
            "monomial witness terms",
            limits,
        )?;

        let mus = try_reserve_vec(max_witnesses, "monomial witness mus")?;
        let discrep_invs = try_reserve_vec(max_witnesses, "monomial witness discrepancies")?;
        let mut offsets = try_reserve_vec(offsets_cap, "monomial witness offsets")?;
        offsets.push(0);
        let terms = try_reserve_vec(terms_cap, "monomial witness terms")?;

        Ok(Self {
            mus,
            discrep_invs,
            offsets,
            terms,
        })
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.mus.clear();
        self.discrep_invs.clear();
        self.offsets.clear();
        self.offsets.push(0);
        self.terms.clear();
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.mus.len()
    }

    #[inline]
    pub(crate) fn mu(&self, idx: usize) -> usize {
        self.mus[idx]
    }

    #[inline]
    pub(crate) fn discrep_inv(&self, idx: usize) -> Elem<F> {
        self.discrep_invs[idx]
    }

    #[inline]
    pub(crate) fn terms_of(&self, idx: usize) -> &[(u32, Elem<F>)] {
        &self.terms[self.offsets[idx]..self.offsets[idx + 1]]
    }

    #[inline]
    pub(crate) fn push_from_poly_arena(
        &mut self,
        mu: usize,
        discrep_inv: Elem<F>,
        src: &PolyArena<F>,
        src_idx: usize,
    ) {
        self.terms.extend_from_slice(src.terms_of(src_idx));
        self.mus.push(mu);
        self.discrep_invs.push(discrep_inv);
        self.offsets.push(self.terms.len());
    }

    #[inline]
    pub(crate) fn push_from_witness_arena(&mut self, src: &Self, src_idx: usize) {
        self.terms.extend_from_slice(src.terms_of(src_idx));
        self.mus.push(src.mu(src_idx));
        self.discrep_invs.push(src.discrep_inv(src_idx));
        self.offsets.push(self.terms.len());
    }
}

/// Opaque pre-allocated workspace for [`crate::monomial::Completer`].
///
/// Created via [`crate::monomial::Completer::workspace`] and reusable across
/// arbitrarily many syndrome-completion and locator-synthesis calls with zero
/// steady-state heap allocations.
pub struct CompleterWorkspace<F: FieldBuffer, const R: usize> {
    pub(crate) token: EngineToken,
    pub(crate) s_grid: Vec<Elem<F>>,
    pub(crate) footprint_indices: Vec<usize>,
    pub(crate) delta_tot: BitSet,
    pub(crate) delta_tot_next: BitSet,
    pub(crate) delta_tot_count: usize,
    pub(crate) delta_err: BitSet,
    pub(crate) delta_err_next: BitSet,
    pub(crate) delta_err_count: usize,
    pub(crate) seen_corners: BitSet,
    pub(crate) f_cur: PolyArena<F>,
    pub(crate) f_next: PolyArena<F>,
    pub(crate) g_cur: WitnessArena<F>,
    pub(crate) g_next: WitnessArena<F>,
    pub(crate) f_votes: Vec<usize>,
    pub(crate) pred_val: Vec<Elem<F>>,
    pub(crate) discrep_beta: Vec<u32>,
    pub(crate) discrep_val: Vec<Elem<F>>,
    pub(crate) new_b_indices: Vec<usize>,
    pub(crate) cand_corners: Vec<usize>,
    pub(crate) poly_acc: Vec<Elem<F>>,
    pub(crate) acc_touched: Vec<usize>,
    pub(crate) acc_marked: BitSet,
    pub(crate) basis_lms: Vec<MultiIndex<R>>,
    pub(crate) basis_offsets: Vec<usize>,
    pub(crate) basis_terms: Vec<Term<F, R>>,
}

impl<F: FieldBuffer, const R: usize> fmt::Debug for CompleterWorkspace<F, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompleterWorkspace")
            .field("grid_len", &self.s_grid.len())
            .field("max_locators", &self.f_cur.capacity_polys())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer, const R: usize> CompleterWorkspace<F, R> {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(
        token: EngineToken,
        profile: WorkspaceProfile,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let n = profile.grid_len;
        let f_max = profile.max_f_count;
        let g_max = profile.max_g_count;
        let s_max = profile.max_sigma_terms;
        let d_max = profile.max_delta_tot;

        charge_bytes(
            budget,
            vec_bytes::<Elem<F>>(n, "monomial syndrome grid")?,
            "monomial syndrome grid",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(d_max, "monomial footprint indices")?,
            "monomial footprint indices",
            limits,
        )?;

        let delta_tot = BitSet::new(n, "monomial delta_tot bitset", budget, limits)?;
        let delta_tot_next = BitSet::new(n, "monomial delta_tot_next bitset", budget, limits)?;
        let delta_err = BitSet::new(n, "monomial delta_err bitset", budget, limits)?;
        let delta_err_next = BitSet::new(n, "monomial delta_err_next bitset", budget, limits)?;
        let seen_corners = BitSet::new(n, "monomial seen_corners bitset", budget, limits)?;

        let f_cur = PolyArena::new(f_max, s_max, budget, limits)?;
        let f_next = PolyArena::new(f_max, s_max, budget, limits)?;
        let g_cur = WitnessArena::new(g_max, s_max, budget, limits)?;
        let g_next = WitnessArena::new(g_max, s_max, budget, limits)?;

        charge_bytes(
            budget,
            vec_bytes::<usize>(f_max, "monomial vote counts")?,
            "monomial vote counts",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<Elem<F>>(f_max, "monomial vote predictions")?,
            "monomial vote predictions",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<u32>(f_max, "monomial discrepancy betas")?,
            "monomial discrepancy betas",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<Elem<F>>(f_max, "monomial discrepancy values")?,
            "monomial discrepancy values",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(g_max, "monomial case-b indices")?,
            "monomial case-b indices",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(f_max, "monomial candidate corners")?,
            "monomial candidate corners",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<Elem<F>>(s_max, "monomial poly accumulator")?,
            "monomial poly accumulator",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(s_max, "monomial poly touched indices")?,
            "monomial poly touched indices",
            limits,
        )?;
        let acc_marked = BitSet::new(s_max, "monomial poly marked bitset", budget, limits)?;

        let basis_off_cap = checked_add(f_max, 1, "monomial basis offsets")?;
        let basis_terms_cap = checked_mul(f_max, s_max, "monomial basis terms")?;
        charge_bytes(
            budget,
            vec_bytes::<MultiIndex<R>>(f_max, "monomial basis leading monomials")?,
            "monomial basis leading monomials",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<usize>(basis_off_cap, "monomial basis offsets")?,
            "monomial basis offsets",
            limits,
        )?;
        charge_bytes(
            budget,
            vec_bytes::<Term<F, R>>(basis_terms_cap, "monomial basis terms")?,
            "monomial basis terms",
            limits,
        )?;

        Ok(Self {
            token,
            s_grid: try_vec_with_elem(Elem::<F>::ZERO, n, "monomial syndrome grid")?,
            footprint_indices: try_reserve_vec(d_max, "monomial footprint indices")?,
            delta_tot,
            delta_tot_next,
            delta_tot_count: 0,
            delta_err,
            delta_err_next,
            delta_err_count: 0,
            seen_corners,
            f_cur,
            f_next,
            g_cur,
            g_next,
            f_votes: try_vec_with_elem(0usize, f_max, "monomial vote counts")?,
            pred_val: try_vec_with_elem(Elem::<F>::ZERO, f_max, "monomial vote predictions")?,
            discrep_beta: try_vec_with_elem(u32::MAX, f_max, "monomial discrepancy betas")?,
            discrep_val: try_vec_with_elem(Elem::<F>::ZERO, f_max, "monomial discrepancy values")?,
            new_b_indices: try_reserve_vec(g_max, "monomial case-b indices")?,
            cand_corners: try_reserve_vec(f_max, "monomial candidate corners")?,
            poly_acc: try_vec_with_elem(Elem::<F>::ZERO, s_max, "monomial poly accumulator")?,
            acc_touched: try_reserve_vec(s_max, "monomial poly touched indices")?,
            acc_marked,
            basis_lms: try_reserve_vec(f_max, "monomial basis leading monomials")?,
            basis_offsets: try_reserve_vec(basis_off_cap, "monomial basis offsets")?,
            basis_terms: try_reserve_vec(basis_terms_cap, "monomial basis terms")?,
        })
    }

    /// Clear all touched slots of the dense polynomial accumulator in `O(nnz)`.
    #[inline]
    pub(crate) fn acc_clear(&mut self) {
        for &idx in &self.acc_touched {
            self.poly_acc[idx] = Elem::<F>::ZERO;
            self.acc_marked.remove(idx);
        }
        self.acc_touched.clear();
    }

    /// Drain the dense accumulator into `self.f_next` as a monic polynomial with
    /// head `expected_head`, sorting nonzero terms in ascending `grid.order()`.
    pub(crate) fn acc_finish_into_f_next(&mut self, expected_head: usize) -> Result<(), Error> {
        self.acc_touched.sort_unstable();
        let mut last_nonzero = None;
        let mut last_coeff = Elem::<F>::ZERO;
        for &idx in &self.acc_touched {
            let c = self.poly_acc[idx];
            self.poly_acc[idx] = Elem::<F>::ZERO;
            self.acc_marked.remove(idx);
            if !c.is_zero() {
                self.f_next.push_term(idx as u32, c);
                last_nonzero = Some(idx);
                last_coeff = c;
            }
        }
        self.acc_touched.clear();

        if last_nonzero != Some(expected_head) || !last_coeff.is_one() {
            return Err(Error::DecodingFailed);
        }
        self.f_next.finish_poly(expected_head);
        Ok(())
    }
}

/// Opaque pre-allocated workspace for [`crate::monomial::Decoder`].
///
/// Created via [`crate::monomial::Decoder::workspace`] and reusable across
/// arbitrarily many completion, synthesis, single-frame, and batch decoding
/// calls with zero steady-state heap allocations.
pub struct Workspace<F: FieldBuffer, const R: usize> {
    pub(crate) token: EngineToken,
    pub(crate) completer_ws: CompleterWorkspace<F, R>,
    pub(crate) known_buf: Vec<Elem<F>>,
    pub(crate) erased_bits: Vec<u64>,
    pub(crate) sorted_erased: Vec<usize>,
    pub(crate) erasure: ErasureScratch<F>,
    pub(crate) locate: LocateScratch<F>,
    pub(crate) loc_order: Vec<usize>,
    pub(crate) loc_terms: Vec<(usize, Elem<F>)>,
    pub(crate) rhs_syndromes: Vec<Elem<F>>,
    pub(crate) solved_values: Vec<Elem<F>>,
    pub(crate) solver: SolveLadder<F>,
    pub(crate) out_positions: Vec<usize>,
    pub(crate) out_magnitudes: Vec<Elem<F>>,
}

impl<F: FieldBuffer, const R: usize> fmt::Debug for Workspace<F, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("grid_len", &self.completer_ws.s_grid.len())
            .field("max_erasures", &self.out_positions.capacity())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer, const R: usize> Workspace<F, R> {
    pub(crate) fn new(
        token: EngineToken,
        completer_token: EngineToken,
        profile: WorkspaceProfile,
        point_count: usize,
        check_count: usize,
        max_erasures: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut budget = 0usize;
        let completer_ws = CompleterWorkspace::new(completer_token, profile, &mut budget, limits)?;

        charge_bytes(
            &mut budget,
            vec_bytes::<Elem<F>>(check_count, "monomial decoder known syndromes")?,
            "monomial decoder known syndromes",
            limits,
        )?;
        let erased_words = bitset_words(point_count);
        charge_bytes(
            &mut budget,
            vec_bytes::<u64>(erased_words, "monomial decoder erased bitset")?,
            "monomial decoder erased bitset",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            vec_bytes::<usize>(max_erasures, "monomial decoder sorted erasures")?,
            "monomial decoder sorted erasures",
            limits,
        )?;

        let erasure = ErasureScratch::new(max_erasures, &mut budget, limits)?;
        let locate = LocateScratch::new(point_count, profile.max_sigma_terms, &mut budget, limits)?;

        charge_bytes(
            &mut budget,
            vec_bytes::<usize>(profile.max_f_count, "monomial locator sort order")?,
            "monomial locator sort order",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            vec_bytes::<(usize, Elem<F>)>(profile.max_sigma_terms, "monomial locator eval terms")?,
            "monomial locator eval terms",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            vec_bytes::<Elem<F>>(max_erasures, "monomial solver rhs")?,
            "monomial solver rhs",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            vec_bytes::<Elem<F>>(max_erasures, "monomial solver output")?,
            "monomial solver output",
            limits,
        )?;

        let solver = SolveLadder::new(max_erasures, &mut budget, limits)?;

        charge_bytes(
            &mut budget,
            vec_bytes::<usize>(max_erasures, "monomial output positions")?,
            "monomial output positions",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            vec_bytes::<Elem<F>>(max_erasures, "monomial output magnitudes")?,
            "monomial output magnitudes",
            limits,
        )?;

        Ok(Self {
            token,
            completer_ws,
            known_buf: try_reserve_vec(check_count, "monomial decoder known syndromes")?,
            erased_bits: try_vec_with_elem(0u64, erased_words, "monomial decoder erased bitset")?,
            sorted_erased: try_reserve_vec(max_erasures, "monomial decoder sorted erasures")?,
            erasure,
            locate,
            loc_order: try_reserve_vec(profile.max_f_count, "monomial locator sort order")?,
            loc_terms: try_reserve_vec(profile.max_sigma_terms, "monomial locator eval terms")?,
            rhs_syndromes: try_reserve_vec(max_erasures, "monomial solver rhs")?,
            solved_values: try_reserve_vec(max_erasures, "monomial solver output")?,
            solver,
            out_positions: try_reserve_vec(max_erasures, "monomial output positions")?,
            out_magnitudes: try_reserve_vec(max_erasures, "monomial output magnitudes")?,
        })
    }
}
