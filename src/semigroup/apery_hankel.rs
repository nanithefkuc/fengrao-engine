//! Apéry block-Hankel Berlekamp–Massey–Sakata (BMS) + closed-form `O(m1)`
//! majority voting engine (`C5-A`, `C10`).

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use order_domain::eval::EvaluationTable;
use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};

use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::dot_product_fast;
use crate::geometry::{charge_bytes, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes};
use crate::params::Limits;

use super::basis::LocatorStorage;
use super::validate::{ABSENT, AperyPlan};

#[inline]
const fn pair_slot(m1: usize, r1: usize, r2: usize) -> usize {
    let m = m1 - 1;
    let i = r1 - 1;
    let j = r2 - 1;
    let total = m * (m + 1) / 2;
    let rem = (m - i) * (m - i + 1) / 2;
    total - rem + (j - i)
}

/// Pre-allocated L1-friendly workspace for the Apéry block-Hankel BMS engine.
pub(crate) struct AperyWorkspace<F: FieldBuffer> {
    m1: usize,
    k_bms: usize,
    k_ext: usize,
    k_sigma: usize,
    /// Identity syndrome strips `T[0, r][0..k_ext]` for `0 <= r < m1`.
    t_id: Vec<u8>,
    /// Upper-triangular syndrome strips `T[r1, r2][0..k_bms]` for `1 <= r1 <= r2 < m1`.
    t_upper: Vec<u8>,
    /// Double-buffered boundary locators `F` (`m1` polys x `m1` strips x `k_sigma` elems).
    f_cur: Vec<u8>,
    f_next: Vec<u8>,
    /// Double-buffered maximal witnesses `G` (up to `m1` polys).
    g_cur: Vec<u8>,
    g_next: Vec<u8>,
    g_cur_len: usize,
    g_next_len: usize,
    g_cur_mu: Vec<usize>,
    g_next_mu: Vec<usize>,
    g_cur_ord: Vec<usize>,
    g_next_ord: Vec<usize>,
    g_cur_disc_inv: Vec<Elem<F>>,
    g_next_disc_inv: Vec<Elem<F>>,
    sigma_tot: Vec<usize>,
    sigma_tot_next: Vec<usize>,
    sigma_err: Vec<usize>,
    sigma_err_next: Vec<usize>,
    discrepancies: Vec<Elem<F>>,
    has_test: Vec<bool>,
    has_voted: Vec<bool>,
    is_case_b: Vec<bool>,
    is_minimal: Vec<bool>,
    min_classes: Vec<usize>,
    stage_pairs: Vec<(usize, usize, usize, Elem<F>)>,
    votes: Vec<(Elem<F>, usize)>,
}

impl<F: FieldBuffer> fmt::Debug for AperyWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AperyWorkspace")
            .field("m1", &self.m1)
            .field("k_bms", &self.k_bms)
            .field("k_ext", &self.k_ext)
            .field("k_sigma", &self.k_sigma)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> AperyWorkspace<F> {
    /// Allocate all Apéry block-Hankel scratch buffers charged against `limits`.
    pub(crate) fn new(
        plan: &AperyPlan<F>,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let m1 = plan.multiplicity;
        let k_bms = plan.k_bms;
        let k_ext = plan.k_ext;
        let k_sigma = plan.k_sigma;
        let b = F::BYTES;

        let t_id_bytes = checked_mul(
            checked_mul(m1, k_ext, "apery T[0,r]")?,
            b,
            "apery T[0,r] bytes",
        )?;
        let pair_count = checked_mul(m1, m1 - 1, "apery upper pair count")? / 2;
        let t_upper_bytes = checked_mul(
            checked_mul(pair_count, k_bms, "apery T[r1,r2]")?,
            b,
            "apery T[r1,r2] bytes",
        )?;
        let m1_sq = checked_mul(m1, m1, "apery poly strips")?;
        let poly_buf_bytes = checked_mul(
            checked_mul(m1_sq, k_sigma, "apery poly buf")?,
            b,
            "apery poly buf bytes",
        )?;

        let idx_bytes = vec_bytes::<usize>(m1, "apery threshold vec")?;
        let elem_bytes = vec_bytes::<Elem<F>>(m1, "apery scalar vec")?;
        let bool_bytes = vec_bytes::<bool>(m1, "apery flag vec")?;
        let pair_scratch_cap = m1 / 2 + 1;
        let pair_scratch_bytes =
            vec_bytes::<(usize, usize, usize, Elem<F>)>(pair_scratch_cap, "apery stage pairs")?;
        let vote_bytes = vec_bytes::<(Elem<F>, usize)>(m1, "apery votes vec")?;

        charge_bytes(budget, t_id_bytes, "apery T[0,r] table", limits)?;
        charge_bytes(budget, t_upper_bytes, "apery T[r1,r2] table", limits)?;
        for _ in 0..4 {
            charge_bytes(budget, poly_buf_bytes, "apery F/G poly buffer", limits)?;
        }
        for _ in 0..9 {
            charge_bytes(budget, idx_bytes, "apery index scratch", limits)?;
        }
        for _ in 0..3 {
            charge_bytes(budget, elem_bytes, "apery elem scratch", limits)?;
        }
        for _ in 0..4 {
            charge_bytes(budget, bool_bytes, "apery bool scratch", limits)?;
        }
        charge_bytes(budget, pair_scratch_bytes, "apery stage pairs", limits)?;
        charge_bytes(budget, vote_bytes, "apery vote scratch", limits)?;

        Ok(Self {
            m1,
            k_bms,
            k_ext,
            k_sigma,
            t_id: try_vec_with_elem(0u8, t_id_bytes, "apery T[0,r] table")?,
            t_upper: try_vec_with_elem(0u8, t_upper_bytes, "apery T[r1,r2] table")?,
            f_cur: try_vec_with_elem(0u8, poly_buf_bytes, "apery F cur")?,
            f_next: try_vec_with_elem(0u8, poly_buf_bytes, "apery F next")?,
            g_cur: try_vec_with_elem(0u8, poly_buf_bytes, "apery G cur")?,
            g_next: try_vec_with_elem(0u8, poly_buf_bytes, "apery G next")?,
            g_cur_len: 0,
            g_next_len: 0,
            g_cur_mu: try_vec_with_elem(0usize, m1, "apery G cur mu")?,
            g_next_mu: try_vec_with_elem(0usize, m1, "apery G next mu")?,
            g_cur_ord: try_vec_with_elem(0usize, m1, "apery G cur ord")?,
            g_next_ord: try_vec_with_elem(0usize, m1, "apery G next ord")?,
            g_cur_disc_inv: try_vec_with_elem(Elem::<F>::ZERO, m1, "apery G cur disc inv")?,
            g_next_disc_inv: try_vec_with_elem(Elem::<F>::ZERO, m1, "apery G next disc inv")?,
            sigma_tot: try_vec_with_elem(0usize, m1, "apery sigma_tot")?,
            sigma_tot_next: try_vec_with_elem(0usize, m1, "apery sigma_tot_next")?,
            sigma_err: try_vec_with_elem(0usize, m1, "apery sigma_err")?,
            sigma_err_next: try_vec_with_elem(0usize, m1, "apery sigma_err_next")?,
            discrepancies: try_vec_with_elem(Elem::<F>::ZERO, m1, "apery discrepancies")?,
            has_test: try_vec_with_elem(false, m1, "apery has_test")?,
            has_voted: try_vec_with_elem(false, m1, "apery has_voted")?,
            is_case_b: try_vec_with_elem(false, m1, "apery is_case_b")?,
            is_minimal: try_vec_with_elem(false, m1, "apery is_minimal")?,
            min_classes: try_reserve_vec(m1, "apery min classes")?,
            stage_pairs: try_reserve_vec(pair_scratch_cap, "apery stage pairs")?,
            votes: try_reserve_vec(m1, "apery votes")?,
        })
    }

    #[inline]
    fn poly_stride_bytes(&self) -> usize {
        self.m1 * self.k_sigma * F::BYTES
    }

    #[inline]
    fn strip_stride_bytes(&self) -> usize {
        self.k_sigma * F::BYTES
    }

    #[inline]
    fn t_strip(&self, r1: usize, r2: usize) -> &[u8] {
        let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
        let b = F::BYTES;
        if lo == 0 {
            let stride = self.k_ext * b;
            &self.t_id[hi * stride..(hi + 1) * stride]
        } else {
            let stride = self.k_bms * b;
            let slot = pair_slot(self.m1, lo, hi);
            &self.t_upper[slot * stride..(slot + 1) * stride]
        }
    }

    #[inline]
    fn t_get(&self, r1: usize, r2: usize, k: usize) -> Elem<F> {
        let b = F::BYTES;
        let strip = self.t_strip(r1, r2);
        F::decode(&strip[k * b..(k + 1) * b])
    }

    #[inline]
    fn t_set(&mut self, r1: usize, r2: usize, k: usize, val: Elem<F>) {
        let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
        let b = F::BYTES;
        if lo == 0 {
            let off = (hi * self.k_ext + k) * b;
            F::encode(&mut self.t_id[off..off + b], val);
        } else {
            let slot = pair_slot(self.m1, lo, hi);
            let off = (slot * self.k_bms + k) * b;
            F::encode(&mut self.t_upper[off..off + b], val);
        }
    }

    /// Read the completed syndrome at canonical nongap index `idx` (after BMS).
    #[inline]
    pub(crate) fn syndrome_at_index(&self, plan: &AperyPlan<F>, idx: usize) -> Elem<F> {
        let (r, k) = plan.ext_apery_rk[idx];
        self.t_get(0, r, k)
    }

    /// Initialize fresh zero-erasure BMS state (`Delta_tot = Delta_err = empty`).
    pub(crate) fn init_no_erasures(&mut self, plan: &AperyPlan<F>) {
        let m1 = self.m1;
        let b = F::BYTES;
        let poly_stride = self.poly_stride_bytes();
        let strip_stride = self.strip_stride_bytes();

        self.f_cur.fill(0);
        self.g_cur_len = 0;
        self.sigma_tot.copy_from_slice(&plan.apery_set);
        self.sigma_err.copy_from_slice(&plan.apery_set);

        // f^{(r)} = 1 * x^0 * psi_r (leading term at strip r, k = 0).
        for r in 0..m1 {
            let off = r * poly_stride + r * strip_stride;
            F::encode(&mut self.f_cur[off..off + b], Elem::<F>::ONE);
        }
    }

    /// Seed BMS state from deterministic erasure echelon `erasure` (`rho > 0`, `t_max >= 1`).
    pub(crate) fn init_from_erasures(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        plan: &AperyPlan<F>,
        eval: &EvaluationTable<F>,
        erasure: &mut ErasureScratch<F>,
        sorted_erased: &[usize],
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let apery = algebra.apery_relations().ok_or(Error::DecodingFailed)?;
        let m1 = self.m1;
        let b = F::BYTES;
        let poly_stride = self.poly_stride_bytes();
        let strip_stride = self.strip_stride_bytes();

        self.sigma_tot.copy_from_slice(&plan.apery_set);
        self.sigma_err.copy_from_slice(&plan.apery_set);
        self.g_cur_len = 0;

        for &basis_idx in erasure.pivot_rows() {
            let val = sg.nongap(basis_idx);
            let r = val % m1;
            if val != self.sigma_tot[r] {
                return Err(Error::DecodingFailed);
            }
            let next_sigma = val + m1;
            if next_sigma > plan.sigma_max {
                return Err(Error::DecodingFailed);
            }
            self.sigma_tot[r] = next_sigma;
        }

        // Identify preceq_Gamma-minimal thresholds F_min(U).
        self.compute_minimal_flags(sg);
        self.f_cur.fill(0);

        for r in 0..m1 {
            if !self.is_minimal[r] {
                continue;
            }
            let sigma = self.sigma_tot[r];
            let Some(head_idx) = plan.ext_index_of(sg, sigma) else {
                return Err(Error::DecodingFailed);
            };
            if head_idx >= eval.basis_count() {
                return Err(Error::DecodingFailed);
            }
            if erasure
                .express_dependent(eval, head_idx, sorted_erased)
                .is_none()
            {
                return Err(Error::DecodingFailed);
            }
            let head_k = (sigma - plan.apery_set[r]) / m1;
            let lead_off = r * poly_stride + r * strip_stride + head_k * b;
            F::encode(&mut self.f_cur[lead_off..lead_off + b], Elem::<F>::ONE);

            let comb = erasure.last_combination();
            for (&piv_idx, &c) in erasure.pivot_rows().iter().zip(comb.iter()) {
                if c.is_zero() {
                    continue;
                }
                debug_assert!(piv_idx < head_idx);
                let (pr, pk) = plan.ext_apery_rk[piv_idx];
                let term_off = r * poly_stride + pr * strip_stride + pk * b;
                F::encode(&mut self.f_cur[term_off..term_off + b], c.neg());
            }
        }

        // Algebraically canonicalize all non-minimal Apéry generators from F_min(U).
        self.canonicalize_non_minimal(sg, apery, plan);
        Ok(())
    }

    /// Run BMS + closed-form majority voting through `u_min` and canonicalize `F`.
    pub(crate) fn run_bms(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        plan: &AperyPlan<F>,
        known_syndromes: &[Elem<F>],
        t_max: usize,
    ) -> Result<usize, Error> {
        let sg = algebra.semigroup();
        let apery = algebra.apery_relations().ok_or(Error::DecodingFailed)?;
        let mut delta_err_size = 0usize;

        for stage_idx in 0..plan.bms_stage_count {
            let u = plan.ext_nongaps[stage_idx];
            let (r_u, k_u) = plan.ext_apery_rk[stage_idx];
            let known_pos = plan.known_pos_of_stage[stage_idx];

            let s_u = if known_pos == ABSENT {
                let voted = self.vote_and_fill_unknown_stage(apery, plan, u, r_u, k_u)?;
                delta_err_size =
                    self.bms_update_stage(sg, apery, plan, u, voted, true, t_max, delta_err_size)?;
                continue;
            } else {
                let known = known_syndromes[known_pos];
                self.fill_stage_known(apery, plan, u, r_u, k_u, known);
                known
            };

            delta_err_size =
                self.bms_update_stage(sg, apery, plan, u, s_u, false, t_max, delta_err_size)?;
        }

        self.compute_minimal_flags(sg);
        self.canonicalize_non_minimal(sg, apery, plan);
        Ok(delta_err_size)
    }

    /// Extrapolate syndromes past `u_min` up to `algebra.horizon_count()` via pure
    /// linear recurrence from the canonicalized boundary basis `F`, then copy
    /// `0..alg_horizon` into `out_syndromes`.
    pub(crate) fn extrapolate_and_export_syndromes(
        &mut self,
        plan: &AperyPlan<F>,
        alg_horizon: usize,
        out_syndromes: &mut Vec<Elem<F>>,
    ) {
        let m1 = self.m1;
        let poly_stride = self.poly_stride_bytes();

        for stage_idx in plan.bms_stage_count..alg_horizon {
            let u = plan.ext_nongaps[stage_idx];
            let (r, k_u) = plan.ext_apery_rk[stage_idx];
            let sigma = self.sigma_tot[r];
            debug_assert!(u >= sigma);
            let k1 = (u - sigma) / m1;
            let d0 = self.eval_discrepancy_excluding_lead(plan, r, sigma, 0, k1, poly_stride);
            self.t_set(0, r, k_u, d0.neg());
        }

        out_syndromes.clear();
        for &(r, k) in plan.ext_apery_rk.iter().take(alg_horizon) {
            out_syndromes.push(self.t_get(0, r, k));
        }
    }

    /// Collect strictly ascending canonical nongap indices of `Delta_tot`.
    pub(crate) fn collect_footprint_indices(
        &self,
        plan: &AperyPlan<F>,
        out_footprint: &mut Vec<usize>,
    ) {
        out_footprint.clear();
        for idx in 0..plan.bms_stage_count {
            let val = plan.ext_nongaps[idx];
            let r = plan.ext_apery_rk[idx].0;
            if val < self.sigma_tot[r] {
                out_footprint.push(idx);
            }
        }
    }

    /// Materialize the $\preceq_\Gamma$-minimal monic locator basis `F_min` and
    /// full Apéry thresholds into `storage`.
    pub(crate) fn materialize_basis(
        &mut self,
        plan: &AperyPlan<F>,
        storage: &mut LocatorStorage<F>,
    ) {
        let m1 = self.m1;
        let b = F::BYTES;
        let poly_stride = self.poly_stride_bytes();
        let strip_stride = self.strip_stride_bytes();

        storage.clear();
        storage.set_apery_thresholds(&self.sigma_tot);

        self.min_classes.clear();
        for r in 0..m1 {
            if self.is_minimal[r] {
                self.min_classes.push(r);
            }
        }
        let sigma_tot = &self.sigma_tot;
        self.min_classes.sort_unstable_by_key(|&r| sigma_tot[r]);

        for &r in &self.min_classes {
            let sigma = self.sigma_tot[r];
            let poly_off = r * poly_stride;
            for idx in 0..plan.bms_stage_count {
                let val = plan.ext_nongaps[idx];
                if val > sigma {
                    break;
                }
                let (r2, k2) = plan.ext_apery_rk[idx];
                let off = poly_off + r2 * strip_stride + k2 * b;
                let c = F::decode(&self.f_cur[off..off + b]);
                if !c.is_zero() {
                    storage.push_term(idx, c);
                }
            }
            storage.finish_generator(sigma);
        }
    }

    #[inline]
    fn eval_discrepancy_of_class(
        &self,
        plan: &AperyPlan<F>,
        class_r: usize,
        sigma: usize,
        beta_r: usize,
        beta_k: usize,
        poly_stride: usize,
    ) -> Elem<F> {
        let poly_bytes = &self.f_cur[class_r * poly_stride..(class_r + 1) * poly_stride];
        self.eval_discrepancy_slice(plan, poly_bytes, sigma, beta_r, beta_k)
    }

    #[inline]
    fn eval_discrepancy_excluding_lead(
        &self,
        plan: &AperyPlan<F>,
        class_r: usize,
        sigma: usize,
        beta_r: usize,
        beta_k: usize,
        poly_stride: usize,
    ) -> Elem<F> {
        let b = F::BYTES;
        let m1 = self.m1;
        let strip_bytes = self.k_sigma * b;
        let poly_bytes = &self.f_cur[class_r * poly_stride..(class_r + 1) * poly_stride];
        let mut acc = Elem::<F>::ZERO;
        for (r2, &a_r2) in plan.apery_set.iter().enumerate().take(m1) {
            if sigma < a_r2 {
                continue;
            }
            let len = (sigma - a_r2) / m1 + 1;
            let eff_len = if r2 == class_r { len - 1 } else { len };
            if eff_len == 0 {
                continue;
            }
            let p_off = r2 * strip_bytes;
            let p_slice = &poly_bytes[p_off..p_off + eff_len * b];
            let t_strip = self.t_strip(beta_r, r2);
            let t_slice = &t_strip[beta_k * b..(beta_k + eff_len) * b];
            acc = acc.add(dot_product_fast::<F>(p_slice, t_slice));
        }
        acc
    }

    #[inline]
    fn eval_discrepancy_slice(
        &self,
        plan: &AperyPlan<F>,
        poly_bytes: &[u8],
        sigma: usize,
        beta_r: usize,
        beta_k: usize,
    ) -> Elem<F> {
        let b = F::BYTES;
        let m1 = self.m1;
        let strip_bytes = self.k_sigma * b;
        let mut acc = Elem::<F>::ZERO;
        for (r2, &a_r2) in plan.apery_set.iter().enumerate().take(m1) {
            if sigma < a_r2 {
                continue;
            }
            let len = (sigma - a_r2) / m1 + 1;
            let p_off = r2 * strip_bytes;
            let p_slice = &poly_bytes[p_off..p_off + len * b];
            let t_strip = self.t_strip(beta_r, r2);
            let t_slice = &t_strip[beta_k * b..(beta_k + len) * b];
            acc = acc.add(dot_product_fast::<F>(p_slice, t_slice));
        }
        acc
    }

    fn fill_stage_known(
        &mut self,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        u: usize,
        r_u: usize,
        k_u: usize,
        s_u: Elem<F>,
    ) {
        self.t_set(0, r_u, k_u, s_u);
        let m1 = self.m1;
        let u_mod = u % m1;
        for r1 in 1..m1 {
            let r2 = if u_mod >= r1 {
                u_mod - r1
            } else {
                m1 + u_mod - r1
            };
            if r2 < r1 {
                continue;
            }
            let sum_a = plan.apery_set[r1] + plan.apery_set[r2];
            if u < sum_a {
                continue;
            }
            let k = (u - sum_a) / m1;
            let mut acc = Elem::<F>::ZERO;
            for &term in apery.relation_terms(r1, r2) {
                let s_val = self.t_get(0, term.residue(), k + term.x_power());
                acc = acc.add(term.coeff().mul(s_val));
            }
            self.t_set(r1, r2, k, acc);
        }
    }

    #[inline]
    fn record_unknown_vote(
        &mut self,
        plan: &AperyPlan<F>,
        u: usize,
        r: usize,
        r_prime: usize,
        t_tail: Elem<F>,
        poly_stride: usize,
        total_weight: &mut usize,
    ) {
        let sum = self.sigma_tot[r] + self.sigma_err[r_prime];
        if u < sum {
            return;
        }
        let weight = (u - sum) / self.m1 + 1;
        let beta_k = (u - self.sigma_tot[r] - plan.apery_set[r_prime]) / self.m1;
        let d0 = self
            .eval_discrepancy_excluding_lead(
                plan,
                r,
                self.sigma_tot[r],
                r_prime,
                beta_k,
                poly_stride,
            )
            .add(t_tail);
        let s_hat = d0.neg().mul(plan.c_lead_inv_at(r, r_prime));
        self.discrepancies[r] = d0;
        self.has_voted[r] = true;
        self.votes.push((s_hat, weight));
        *total_weight += weight;
    }

    /// Fuse unknown-stage relation tails, discrepancy voting, and final `T`
    /// writes into a single pass over unordered residue pairs `{r1, r2}` while
    /// caching base discrepancies `d0[r]` for immediate reuse in BMS updates.
    fn vote_and_fill_unknown_stage(
        &mut self,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        u: usize,
        r_u: usize,
        k_u: usize,
    ) -> Result<Elem<F>, Error> {
        let m1 = self.m1;
        let u_mod = u % m1;
        let poly_stride = self.poly_stride_bytes();
        self.votes.clear();
        self.stage_pairs.clear();
        self.has_voted.fill(false);
        let mut total_weight = 0usize;

        for r1 in 0..m1 {
            let r2 = if u_mod >= r1 {
                u_mod - r1
            } else {
                m1 + u_mod - r1
            };
            if r2 < r1 {
                continue;
            }
            let sum_a = plan.apery_set[r1] + plan.apery_set[r2];
            if u < sum_a {
                continue;
            }
            let k = (u - sum_a) / m1;
            let t_tail = if r1 == 0 {
                Elem::<F>::ZERO
            } else {
                let mut acc = Elem::<F>::ZERO;
                for &term in &apery.relation_terms(r1, r2)[1..] {
                    let s_val = self.t_get(0, term.residue(), k + term.x_power());
                    acc = acc.add(term.coeff().mul(s_val));
                }
                self.stage_pairs.push((r1, r2, k, acc));
                acc
            };

            self.record_unknown_vote(plan, u, r1, r2, t_tail, poly_stride, &mut total_weight);
            if r2 != r1 {
                self.record_unknown_vote(plan, u, r2, r1, t_tail, poly_stride, &mut total_weight);
            }
        }

        if total_weight == 0 {
            return Err(Error::DecodingFailed);
        }

        // Weighted Boyer-Moore majority candidate pass.
        let mut cand = Elem::<F>::ZERO;
        let mut balance = 0usize;
        for &(val, w) in &self.votes {
            if balance == 0 {
                cand = val;
                balance = w;
            } else if val == cand {
                balance += w;
            } else if w > balance {
                cand = val;
                balance = w - balance;
            } else {
                balance -= w;
            }
        }

        // Exact weight verification pass (strict majority: 2 * cand_weight > total_weight).
        let mut cand_weight = 0usize;
        for &(val, w) in &self.votes {
            if val == cand {
                cand_weight += w;
            }
        }
        if cand_weight <= total_weight - cand_weight {
            return Err(Error::DecodingFailed);
        }

        self.t_set(0, r_u, k_u, cand);
        if cand.is_zero() {
            for i in 0..self.stage_pairs.len() {
                let (r1, r2, k, t_tail) = self.stage_pairs[i];
                self.t_set(r1, r2, k, t_tail);
            }
        } else {
            for i in 0..self.stage_pairs.len() {
                let (r1, r2, k, t_tail) = self.stage_pairs[i];
                let val = t_tail.add(plan.c_lead_at(r1, r2).mul(cand));
                self.t_set(r1, r2, k, val);
            }
        }
        Ok(cand)
    }

    fn bms_update_stage(
        &mut self,
        sg: &NumericalSemigroup,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        u: usize,
        s_u: Elem<F>,
        reuse_votes: bool,
        t_max: usize,
        delta_err_size: usize,
    ) -> Result<usize, Error> {
        let m1 = self.m1;
        let u_mod = u % m1;
        let poly_stride = self.poly_stride_bytes();
        let mut any_case_b = false;

        // Pass 1: evaluate remaining discrepancies against immutable F_cur and T.
        for r in 0..m1 {
            if reuse_votes && self.has_voted[r] {
                let r_prime = if u_mod >= r {
                    u_mod - r
                } else {
                    m1 + u_mod - r
                };
                self.has_test[r] = true;
                let d = self.discrepancies[r].add(plan.c_lead_at(r, r_prime).mul(s_u));
                self.discrepancies[r] = d;
                let case_b = !d.is_zero();
                self.is_case_b[r] = case_b;
                any_case_b |= case_b;
                continue;
            }
            let sigma = self.sigma_tot[r];
            if u < sigma {
                self.has_test[r] = false;
                self.is_case_b[r] = false;
                self.discrepancies[r] = Elem::<F>::ZERO;
                continue;
            }
            let beta = u - sigma;
            let Some((beta_r, beta_k)) = sg.apery_decompose(beta) else {
                self.has_test[r] = false;
                self.is_case_b[r] = false;
                self.discrepancies[r] = Elem::<F>::ZERO;
                continue;
            };
            self.has_test[r] = true;
            let d = self.eval_discrepancy_of_class(plan, r, sigma, beta_r, beta_k, poly_stride);
            self.discrepancies[r] = d;
            let in_err = beta < self.sigma_err[beta_r];
            let case_b = !d.is_zero() && !in_err;
            self.is_case_b[r] = case_b;
            any_case_b |= case_b;
        }

        if !any_case_b {
            self.apply_pure_case_a(sg, apery, plan, u, poly_stride)?;
            return Ok(delta_err_size);
        }

        let delta_err_new_size = self.advance_footprints_case_b(plan, u, t_max)?;

        // Rebuild maximal witness set G_next from G_cur and failing F_cur.
        self.rebuild_witnesses(sg, plan, u, poly_stride)?;

        // Build promoted / updated F_next against immutable F_cur and G_cur.
        self.build_next_locators(sg, apery, plan, u, poly_stride)?;

        core::mem::swap(&mut self.f_cur, &mut self.f_next);
        core::mem::swap(&mut self.g_cur, &mut self.g_next);
        core::mem::swap(&mut self.g_cur_mu, &mut self.g_next_mu);
        core::mem::swap(&mut self.g_cur_ord, &mut self.g_next_ord);
        core::mem::swap(&mut self.g_cur_disc_inv, &mut self.g_next_disc_inv);
        self.g_cur_len = self.g_next_len;
        core::mem::swap(&mut self.sigma_tot, &mut self.sigma_tot_next);
        core::mem::swap(&mut self.sigma_err, &mut self.sigma_err_next);

        Ok(delta_err_new_size)
    }

    fn apply_pure_case_a(
        &mut self,
        sg: &NumericalSemigroup,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        u: usize,
        poly_stride: usize,
    ) -> Result<(), Error> {
        let m1 = self.m1;
        for r in 0..m1 {
            if !self.has_test[r] || self.discrepancies[r].is_zero() {
                continue;
            }
            let beta = u - self.sigma_tot[r];
            let d_r = self.discrepancies[r];
            let Some(w) = find_witness(sg, &self.g_cur_mu, self.g_cur_len, beta) else {
                return Err(Error::DecodingFailed);
            };
            let eps = self.g_cur_mu[w] - beta;
            let (r_eps, k_eps) = sg.apery_decompose(eps).ok_or(Error::DecodingFailed)?;
            let r_beta = beta % m1;
            let scale = d_r
                .mul(plan.c_lead_inv_at(r_eps, r_beta))
                .mul(self.g_cur_disc_inv[w]);
            let dst = &mut self.f_cur[r * poly_stride..(r + 1) * poly_stride];
            let src = &self.g_cur[w * poly_stride..(w + 1) * poly_stride];
            sub_shifted_apery_poly(
                dst,
                scale,
                r_eps,
                k_eps,
                src,
                self.g_cur_ord[w],
                self.k_sigma,
                apery,
                plan,
            );
        }
        Ok(())
    }

    fn advance_footprints_case_b(
        &mut self,
        plan: &AperyPlan<F>,
        u: usize,
        t_max: usize,
    ) -> Result<usize, Error> {
        let m1 = self.m1;
        self.sigma_err_next.copy_from_slice(&self.sigma_err);
        for r in 0..m1 {
            if !self.is_case_b[r] {
                continue;
            }
            let beta_r = u - self.sigma_tot[r];
            let beta_mod = beta_r % m1;
            for q in 0..m1 {
                let r_eps = if beta_mod >= q {
                    beta_mod - q
                } else {
                    m1 + beta_mod - q
                };
                let sum_a = plan.apery_set[q] + plan.apery_set[r_eps];
                if beta_r >= sum_a {
                    let cand_sigma = (beta_r - plan.apery_set[r_eps]) + m1;
                    if cand_sigma > self.sigma_err_next[q] {
                        self.sigma_err_next[q] = cand_sigma;
                    }
                }
            }
        }

        let mut delta_err_new_size = 0usize;
        for q in 0..m1 {
            delta_err_new_size += (self.sigma_err_next[q] - plan.apery_set[q]) / m1;
        }
        if delta_err_new_size > t_max {
            return Err(Error::DecodingFailed);
        }

        self.sigma_tot_next.copy_from_slice(&self.sigma_tot);
        let u_mod = u % m1;
        for q in 0..m1 {
            if self.sigma_err_next[q] > self.sigma_err[q] {
                let p = if u_mod >= q {
                    u_mod - q
                } else {
                    m1 + u_mod - q
                };
                let advance = self.sigma_err_next[q] - self.sigma_err[q];
                if u + m1 < self.sigma_err_next[q]
                    || u + m1 - self.sigma_err_next[q] != self.sigma_tot[p]
                {
                    return Err(Error::DecodingFailed);
                }
                let next_sigma = self.sigma_tot[p] + advance;
                if next_sigma > plan.sigma_max {
                    return Err(Error::DecodingFailed);
                }
                self.sigma_tot_next[p] = next_sigma;
            }
        }
        Ok(delta_err_new_size)
    }

    fn rebuild_witnesses(
        &mut self,
        sg: &NumericalSemigroup,
        plan: &AperyPlan<F>,
        u: usize,
        poly_stride: usize,
    ) -> Result<(), Error> {
        let m1 = self.m1;
        let u_mod = u % m1;
        self.g_next_len = 0;

        for q in 0..m1 {
            if self.sigma_err_next[q] <= plan.apery_set[q] {
                continue;
            }
            let mu = self.sigma_err_next[q] - m1;
            if !is_maximal_in_err(sg, plan, &self.sigma_err_next, mu) {
                continue;
            }
            let dst_slot = self.g_next_len;
            self.g_next_len += 1;
            let dst = &mut self.g_next[dst_slot * poly_stride..(dst_slot + 1) * poly_stride];

            if mu < self.sigma_err[q] {
                let found = self
                    .g_cur_mu
                    .iter()
                    .take(self.g_cur_len)
                    .position(|&old_mu| old_mu == mu);
                let Some(old_w) = found else {
                    return Err(Error::DecodingFailed);
                };
                let old_ord = self.g_cur_ord[old_w];
                copy_active_apery_poly::<F>(
                    dst,
                    &self.g_cur[old_w * poly_stride..(old_w + 1) * poly_stride],
                    old_ord,
                    self.k_sigma,
                    &plan.apery_set,
                );
                self.g_next_mu[dst_slot] = self.g_cur_mu[old_w];
                self.g_next_ord[dst_slot] = old_ord;
                self.g_next_disc_inv[dst_slot] = self.g_cur_disc_inv[old_w];
            } else {
                let r = if u_mod >= q {
                    u_mod - q
                } else {
                    m1 + u_mod - q
                };
                if !self.is_case_b[r] || u - self.sigma_tot[r] != mu {
                    return Err(Error::DecodingFailed);
                }
                let ord = self.sigma_tot[r];
                copy_active_apery_poly::<F>(
                    dst,
                    &self.f_cur[r * poly_stride..(r + 1) * poly_stride],
                    ord,
                    self.k_sigma,
                    &plan.apery_set,
                );
                self.g_next_mu[dst_slot] = mu;
                self.g_next_ord[dst_slot] = ord;
                self.g_next_disc_inv[dst_slot] = self.discrepancies[r].inv();
            }
        }
        Ok(())
    }

    fn build_next_locators(
        &mut self,
        sg: &NumericalSemigroup,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        u: usize,
        poly_stride: usize,
    ) -> Result<(), Error> {
        let m1 = self.m1;
        for r in 0..m1 {
            let old_sigma = self.sigma_tot[r];
            let new_sigma = self.sigma_tot_next[r];
            let delta_k = (new_sigma - old_sigma) / m1;
            let dst_off = r * poly_stride;

            if delta_k == 0 {
                copy_active_apery_poly::<F>(
                    &mut self.f_next[dst_off..dst_off + poly_stride],
                    &self.f_cur[dst_off..dst_off + poly_stride],
                    old_sigma,
                    self.k_sigma,
                    &plan.apery_set,
                );
                if self.has_test[r] && !self.discrepancies[r].is_zero() {
                    let beta = u - old_sigma;
                    let d_r = self.discrepancies[r];
                    self.cancel_f_next_class(sg, apery, plan, dst_off, poly_stride, beta, d_r)?;
                }
            } else {
                self.promote_and_cancel_class(
                    sg,
                    apery,
                    plan,
                    dst_off,
                    poly_stride,
                    old_sigma,
                    new_sigma,
                    delta_k,
                    u,
                )?;
            }
        }
        Ok(())
    }

    fn cancel_f_next_class(
        &mut self,
        sg: &NumericalSemigroup,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        dst_off: usize,
        poly_stride: usize,
        beta: usize,
        disc: Elem<F>,
    ) -> Result<(), Error> {
        let Some(w) = find_witness(sg, &self.g_cur_mu, self.g_cur_len, beta) else {
            return Err(Error::DecodingFailed);
        };
        let eps = self.g_cur_mu[w] - beta;
        let (r_eps, k_eps) = sg.apery_decompose(eps).ok_or(Error::DecodingFailed)?;
        let r_beta = beta % self.m1;
        let scale = disc
            .mul(plan.c_lead_inv_at(r_eps, r_beta))
            .mul(self.g_cur_disc_inv[w]);
        let dst = &mut self.f_next[dst_off..dst_off + poly_stride];
        let src = &self.g_cur[w * poly_stride..(w + 1) * poly_stride];
        sub_shifted_apery_poly(
            dst,
            scale,
            r_eps,
            k_eps,
            src,
            self.g_cur_ord[w],
            self.k_sigma,
            apery,
            plan,
        );
        Ok(())
    }

    fn promote_and_cancel_class(
        &mut self,
        sg: &NumericalSemigroup,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
        dst_off: usize,
        poly_stride: usize,
        old_sigma: usize,
        new_sigma: usize,
        delta_k: usize,
        u: usize,
    ) -> Result<(), Error> {
        let m1 = self.m1;
        let b = F::BYTES;
        let strip_bytes = self.k_sigma * b;

        for (r2, &a_r2) in plan.apery_set.iter().enumerate().take(m1) {
            if new_sigma < a_r2 {
                continue;
            }
            let strip_off = dst_off + r2 * strip_bytes;
            if old_sigma < a_r2 {
                let new_len = (new_sigma - a_r2) / m1 + 1;
                self.f_next[strip_off..strip_off + new_len * b].fill(0);
            } else {
                let old_len = (old_sigma - a_r2) / m1 + 1;
                self.f_next[strip_off..strip_off + delta_k * b].fill(0);
                let dst_start = strip_off + delta_k * b;
                self.f_next[dst_start..dst_start + old_len * b]
                    .copy_from_slice(&self.f_cur[strip_off..strip_off + old_len * b]);
            }
        }

        if u >= new_sigma
            && let Some((beta_r, beta_k)) = sg.apery_decompose(u - new_sigma)
        {
            let beta_new = u - new_sigma;
            if beta_new < self.sigma_err[beta_r] {
                let d_new = self.eval_discrepancy_slice(
                    plan,
                    &self.f_next[dst_off..dst_off + poly_stride],
                    new_sigma,
                    beta_r,
                    beta_k,
                );
                if !d_new.is_zero() {
                    self.cancel_f_next_class(
                        sg,
                        apery,
                        plan,
                        dst_off,
                        poly_stride,
                        beta_new,
                        d_new,
                    )?;
                }
            } else {
                debug_assert!(
                    self.eval_discrepancy_slice(
                        plan,
                        &self.f_next[dst_off..dst_off + poly_stride],
                        new_sigma,
                        beta_r,
                        beta_k,
                    )
                    .is_zero()
                );
            }
        }
        Ok(())
    }

    fn compute_minimal_flags(&mut self, sg: &NumericalSemigroup) {
        let m1 = self.m1;
        for r in 0..m1 {
            let sr = self.sigma_tot[r];
            let mut minimal = true;
            for (r2, &sr2) in self.sigma_tot.iter().enumerate().take(m1) {
                if r2 != r && sr2 < sr && sg.contains(sr - sr2) {
                    minimal = false;
                    break;
                }
            }
            self.is_minimal[r] = minimal;
        }
    }

    fn canonicalize_non_minimal(
        &mut self,
        sg: &NumericalSemigroup,
        apery: &AperyRelations<F>,
        plan: &AperyPlan<F>,
    ) {
        let m1 = self.m1;
        let b = F::BYTES;
        let poly_stride = self.poly_stride_bytes();
        let strip_bytes = self.k_sigma * b;

        for r in 0..m1 {
            if self.is_minimal[r] {
                continue;
            }
            let sr = self.sigma_tot[r];
            let mut chosen = None;
            for r_star in 0..m1 {
                if self.is_minimal[r_star]
                    && self.sigma_tot[r_star] < sr
                    && sg.contains(sr - self.sigma_tot[r_star])
                {
                    chosen = Some(r_star);
                    break;
                }
            }
            let Some(r_star) = chosen else {
                continue;
            };
            let sigma_star = self.sigma_tot[r_star];
            let delta = sr - sigma_star;
            let Some((r_d, k_d)) = sg.apery_decompose(delta) else {
                continue;
            };
            let inv_lead = plan.c_lead_inv_at(r_d, r_star);

            let (dst_poly, src_poly): (&mut [u8], &[u8]) = if r < r_star {
                let (left, right) = self.f_cur.split_at_mut(r_star * poly_stride);
                (
                    &mut left[r * poly_stride..(r + 1) * poly_stride],
                    &right[..poly_stride],
                )
            } else {
                let (left, right) = self.f_cur.split_at_mut(r * poly_stride);
                (
                    &mut right[..poly_stride],
                    &left[r_star * poly_stride..(r_star + 1) * poly_stride],
                )
            };

            for (r2, &a_r2) in plan.apery_set.iter().enumerate().take(m1) {
                if sr < a_r2 {
                    continue;
                }
                let dst_len = (sr - a_r2) / m1 + 1;
                let off = r2 * strip_bytes;
                dst_poly[off..off + dst_len * b].fill(0);
            }
            for r2 in 0..m1 {
                let a_r2 = plan.apery_set[r2];
                if sigma_star < a_r2 {
                    continue;
                }
                let len = (sigma_star - a_r2) / m1 + 1;
                let src = &src_poly[r2 * strip_bytes..r2 * strip_bytes + len * b];
                for &term in apery.relation_terms(r_d, r2) {
                    let coeff = inv_lead.mul(term.coeff());
                    if coeff.is_zero() {
                        continue;
                    }
                    let r3 = term.residue();
                    let shift_k = k_d + term.x_power();
                    let dst_off = r3 * strip_bytes + shift_k * b;
                    ops::mul_add::<F>(&mut dst_poly[dst_off..dst_off + len * b], coeff, src);
                }
            }
        }
    }
}

#[inline]
fn find_witness(
    sg: &NumericalSemigroup,
    g_mu: &[usize],
    g_len: usize,
    beta: usize,
) -> Option<usize> {
    for (w, &mu) in g_mu.iter().enumerate().take(g_len) {
        if mu >= beta && sg.contains(mu - beta) {
            return Some(w);
        }
    }
    None
}

#[inline]
fn is_maximal_in_err<F: FieldBuffer>(
    sg: &NumericalSemigroup,
    plan: &AperyPlan<F>,
    sigma_err_next: &[usize],
    mu: usize,
) -> bool {
    let m1 = plan.multiplicity;
    for q in 0..m1 {
        if sigma_err_next[q] <= plan.apery_set[q] {
            continue;
        }
        let mu_q = sigma_err_next[q] - m1;
        if mu_q > mu && sg.contains(mu_q - mu) {
            return false;
        }
    }
    true
}

#[inline]
fn copy_active_apery_poly<F: FieldBuffer>(
    dst_poly: &mut [u8],
    src_poly: &[u8],
    ord: usize,
    k_sigma: usize,
    apery_set: &[usize],
) {
    let b = F::BYTES;
    let m1 = apery_set.len();
    let strip_bytes = k_sigma * b;
    for (r2, &a_r2) in apery_set.iter().enumerate() {
        if ord < a_r2 {
            continue;
        }
        let len_bytes = ((ord - a_r2) / m1 + 1) * b;
        let off = r2 * strip_bytes;
        dst_poly[off..off + len_bytes].copy_from_slice(&src_poly[off..off + len_bytes]);
    }
}

#[inline]
fn sub_shifted_apery_poly<F: FieldBuffer>(
    dst_poly: &mut [u8],
    scale: Elem<F>,
    r_eps: usize,
    k_eps: usize,
    witness_poly: &[u8],
    witness_ord: usize,
    k_sigma: usize,
    apery: &AperyRelations<F>,
    plan: &AperyPlan<F>,
) {
    if scale.is_zero() {
        return;
    }
    let b = F::BYTES;
    let m1 = plan.multiplicity;
    let strip_bytes = k_sigma * b;
    for r2 in 0..m1 {
        let a_r2 = plan.apery_set[r2];
        if witness_ord < a_r2 {
            continue;
        }
        let len = (witness_ord - a_r2) / m1 + 1;
        let src = &witness_poly[r2 * strip_bytes..r2 * strip_bytes + len * b];
        for &term in apery.relation_terms(r_eps, r2) {
            let coeff = scale.mul(term.coeff());
            if coeff.is_zero() {
                continue;
            }
            let r3 = term.residue();
            let shift_k = k_eps + term.x_power();
            let dst_off = r3 * strip_bytes + shift_k * b;
            ops::mul_add::<F>(&mut dst_poly[dst_off..dst_off + len * b], coeff.neg(), src);
        }
    }
}
