//! General generator-CSR numerical-semigroup BMS + majority voting fallback
//! (`C5-A`, `C10`) with zero steady-state allocations.

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use order_domain::eval::EvaluationTable;
use order_domain::semigroup::{NumericalSemigroup, SemigroupAlgebra};

use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::dot_product_fast;
use crate::geometry::{charge_bytes, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes};
use crate::params::Limits;

use super::basis::LocatorStorage;
use super::validate::{ABSENT, CsrPlan};

/// Pre-allocated workspace for the general generator-CSR BMS fallback engine.
pub(crate) struct GeneralCsrWorkspace<F: FieldBuffer> {
    m1: usize,
    bms_stage_count: usize,
    alg_horizon: usize,
    /// Packed 2D syndrome slab `S[beta_idx, alpha_idx]` (`bms_stage_count^2 * F::BYTES`).
    slab: Vec<u8>,
    /// Double-buffered boundary locators `F` (`m1 * bms_stage_count * F::BYTES`).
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
    sigma_tot: Vec<usize>,
    sigma_tot_next: Vec<usize>,
    sigma_err: Vec<usize>,
    sigma_err_next: Vec<usize>,
    discrepancies: Vec<Elem<F>>,
    has_test: Vec<bool>,
    is_case_b: Vec<bool>,
    is_minimal: Vec<bool>,
    min_classes: Vec<usize>,
    votes: Vec<(Elem<F>, usize)>,
    /// Scratch polynomials of length `alg_horizon` for generator-chain multiplication.
    poly_tmp_a: Vec<Elem<F>>,
    poly_tmp_b: Vec<Elem<F>>,
    /// Packed byte scratch of length `bms_stage_count * F::BYTES` for SIMD `dot`/`mul_add`.
    poly_bytes_tmp: Vec<u8>,
}

impl<F: FieldBuffer> fmt::Debug for GeneralCsrWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeneralCsrWorkspace")
            .field("m1", &self.m1)
            .field("bms_stage_count", &self.bms_stage_count)
            .field("alg_horizon", &self.alg_horizon)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> GeneralCsrWorkspace<F> {
    /// Allocate all general-CSR scratch buffers charged against `limits`.
    pub(crate) fn new(
        plan: &CsrPlan,
        alg_horizon: usize,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let m1 = plan.multiplicity;
        let n_bms = plan.bms_stage_count;
        let b = F::BYTES;

        let slab_elems = checked_mul(n_bms, n_bms, "csr syndrome slab")?;
        let slab_bytes = checked_mul(slab_elems, b, "csr syndrome slab bytes")?;
        let poly_elems = checked_mul(m1, n_bms, "csr poly buffer")?;
        let poly_bytes = checked_mul(poly_elems, b, "csr poly buffer bytes")?;
        let row_bytes = checked_mul(n_bms, b, "csr temp packed poly")?;
        let tmp_poly_bytes = vec_bytes::<Elem<F>>(alg_horizon, "csr generator chain scratch")?;
        let idx_bytes = vec_bytes::<usize>(m1, "csr threshold vec")?;
        let elem_bytes = vec_bytes::<Elem<F>>(m1, "csr discrepancies vec")?;
        let bool_bytes = vec_bytes::<bool>(m1, "csr flags vec")?;
        let vote_bytes = vec_bytes::<(Elem<F>, usize)>(m1, "csr votes vec")?;

        charge_bytes(budget, slab_bytes, "csr syndrome slab", limits)?;
        for _ in 0..4 {
            charge_bytes(budget, poly_bytes, "csr F/G poly buffer", limits)?;
        }
        charge_bytes(budget, tmp_poly_bytes, "csr poly scratch A", limits)?;
        charge_bytes(budget, tmp_poly_bytes, "csr poly scratch B", limits)?;
        charge_bytes(budget, row_bytes, "csr packed poly scratch", limits)?;
        for _ in 0..9 {
            charge_bytes(budget, idx_bytes, "csr index scratch", limits)?;
        }
        charge_bytes(budget, elem_bytes, "csr discrepancies scratch", limits)?;
        for _ in 0..3 {
            charge_bytes(budget, bool_bytes, "csr bool scratch", limits)?;
        }
        charge_bytes(budget, vote_bytes, "csr vote scratch", limits)?;

        Ok(Self {
            m1,
            bms_stage_count: n_bms,
            alg_horizon,
            slab: try_vec_with_elem(0u8, slab_bytes, "csr syndrome slab")?,
            f_cur: try_vec_with_elem(0u8, poly_bytes, "csr F cur")?,
            f_next: try_vec_with_elem(0u8, poly_bytes, "csr F next")?,
            g_cur: try_vec_with_elem(0u8, poly_bytes, "csr G cur")?,
            g_next: try_vec_with_elem(0u8, poly_bytes, "csr G next")?,
            g_cur_len: 0,
            g_next_len: 0,
            g_cur_mu: try_vec_with_elem(0usize, m1, "csr G cur mu")?,
            g_next_mu: try_vec_with_elem(0usize, m1, "csr G next mu")?,
            g_cur_ord: try_vec_with_elem(0usize, m1, "csr G cur ord")?,
            g_next_ord: try_vec_with_elem(0usize, m1, "csr G next ord")?,
            sigma_tot: try_vec_with_elem(0usize, m1, "csr sigma_tot")?,
            sigma_tot_next: try_vec_with_elem(0usize, m1, "csr sigma_tot_next")?,
            sigma_err: try_vec_with_elem(0usize, m1, "csr sigma_err")?,
            sigma_err_next: try_vec_with_elem(0usize, m1, "csr sigma_err_next")?,
            discrepancies: try_vec_with_elem(Elem::<F>::ZERO, m1, "csr discrepancies")?,
            has_test: try_vec_with_elem(false, m1, "csr has_test")?,
            is_case_b: try_vec_with_elem(false, m1, "csr is_case_b")?,
            is_minimal: try_vec_with_elem(false, m1, "csr is_minimal")?,
            min_classes: try_reserve_vec(m1, "csr min classes")?,
            votes: try_reserve_vec(m1, "csr votes")?,
            poly_tmp_a: try_vec_with_elem(Elem::<F>::ZERO, alg_horizon, "csr poly scratch A")?,
            poly_tmp_b: try_vec_with_elem(Elem::<F>::ZERO, alg_horizon, "csr poly scratch B")?,
            poly_bytes_tmp: try_vec_with_elem(0u8, row_bytes, "csr packed poly scratch")?,
        })
    }

    #[inline]
    fn poly_stride_bytes(&self) -> usize {
        self.bms_stage_count * F::BYTES
    }

    #[inline]
    fn slab_get(&self, beta_idx: usize, alpha_idx: usize) -> Elem<F> {
        let b = F::BYTES;
        let off = (beta_idx * self.bms_stage_count + alpha_idx) * b;
        F::decode(&self.slab[off..off + b])
    }

    #[inline]
    fn slab_set(&mut self, beta_idx: usize, alpha_idx: usize, val: Elem<F>) {
        let b = F::BYTES;
        let off = (beta_idx * self.bms_stage_count + alpha_idx) * b;
        F::encode(&mut self.slab[off..off + b], val);
    }

    /// Read the completed syndrome at canonical nongap index `idx` (within `0..bms_stage_count`).
    #[inline]
    pub(crate) fn syndrome_at_index(&self, idx: usize) -> Elem<F> {
        self.slab_get(0, idx)
    }

    /// Initialize fresh zero-erasure BMS state (`Delta_tot = Delta_err = empty`).
    pub(crate) fn init_no_erasures(
        &mut self,
        sg: &NumericalSemigroup,
        plan: &CsrPlan,
    ) -> Result<(), Error> {
        let m1 = self.m1;
        let b = F::BYTES;
        let stride = self.poly_stride_bytes();

        self.f_cur.fill(0);
        self.g_cur_len = 0;
        self.sigma_tot.copy_from_slice(&plan.apery_set);
        self.sigma_err.copy_from_slice(&plan.apery_set);

        for (r, &a_r) in plan.apery_set.iter().enumerate().take(m1) {
            let idx = sg
                .index_of(a_r)
                .filter(|&i| i < self.bms_stage_count)
                .ok_or(Error::DecodingFailed)?;
            let off = r * stride + idx * b;
            F::encode(&mut self.f_cur[off..off + b], Elem::<F>::ONE);
        }
        Ok(())
    }

    /// Seed BMS state from deterministic erasure echelon (`rho > 0`, `t_max >= 1`).
    pub(crate) fn init_from_erasures(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        plan: &CsrPlan,
        eval: &EvaluationTable<F>,
        erasure: &mut ErasureScratch<F>,
        sorted_erased: &[usize],
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let m1 = self.m1;
        let b = F::BYTES;
        let stride = self.poly_stride_bytes();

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
            if sg
                .index_of(next_sigma)
                .is_none_or(|idx| idx >= self.bms_stage_count)
            {
                return Err(Error::DecodingFailed);
            }
            self.sigma_tot[r] = next_sigma;
        }

        self.compute_minimal_flags(sg);
        self.f_cur.fill(0);

        for r in 0..m1 {
            if !self.is_minimal[r] {
                continue;
            }
            let sigma = self.sigma_tot[r];
            let Some(head_idx) = sg
                .index_of(sigma)
                .filter(|&i| i < self.bms_stage_count && i < eval.basis_count())
            else {
                return Err(Error::DecodingFailed);
            };
            if erasure
                .express_dependent(eval, head_idx, sorted_erased)
                .is_none()
            {
                return Err(Error::DecodingFailed);
            }
            let lead_off = r * stride + head_idx * b;
            F::encode(&mut self.f_cur[lead_off..lead_off + b], Elem::<F>::ONE);

            let comb = erasure.last_combination();
            for (&piv_idx, &c) in erasure.pivot_rows().iter().zip(comb.iter()) {
                if c.is_zero() {
                    continue;
                }
                debug_assert!(piv_idx < head_idx);
                let term_off = r * stride + piv_idx * b;
                F::encode(&mut self.f_cur[term_off..term_off + b], c.neg());
            }
        }

        self.canonicalize_non_minimal(algebra)?;
        Ok(())
    }

    /// Run BMS + closed-form majority voting through `u_min` and canonicalize `F`.
    pub(crate) fn run_bms(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        plan: &CsrPlan,
        known_syndromes: &[Elem<F>],
        t_max: usize,
    ) -> Result<usize, Error> {
        let sg = algebra.semigroup();
        let mut delta_err_size = 0usize;

        for stage_idx in 0..plan.bms_stage_count {
            let u = sg.nongap(stage_idx);
            let known_pos = plan.known_pos_of_stage[stage_idx];

            if known_pos == ABSENT {
                self.fill_stage_slab(algebra, stage_idx, Elem::<F>::ZERO)?;
                let s_u = self.vote_unknown_stage(algebra, u)?;
                if !s_u.is_zero() {
                    self.fill_stage_slab(algebra, stage_idx, s_u)?;
                }
            } else {
                let s_u = known_syndromes[known_pos];
                self.fill_stage_slab(algebra, stage_idx, s_u)?;
            }

            delta_err_size = self.bms_update_stage(algebra, plan, u, t_max, delta_err_size)?;
        }

        self.compute_minimal_flags(sg);
        self.canonicalize_non_minimal(algebra)?;
        Ok(delta_err_size)
    }

    /// Extrapolate syndromes past `u_min` up to `algebra.horizon_count()` via pure
    /// generator-chain linear recurrence from `F`, writing all `alg_horizon`
    /// syndromes into `out_syndromes`.
    pub(crate) fn extrapolate_and_export_syndromes(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        out_syndromes: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let m1 = self.m1;
        let stride = self.poly_stride_bytes();

        out_syndromes.clear();
        for idx in 0..self.bms_stage_count {
            out_syndromes.push(self.slab_get(0, idx));
        }

        for stage_idx in self.bms_stage_count..self.alg_horizon {
            let u = sg.nongap(stage_idx);
            let r = u % m1;
            let sigma = self.sigma_tot[r];
            let sigma_idx = sg.index_of(sigma).ok_or(Error::DecodingFailed)?;
            let delta = u.checked_sub(sigma).ok_or(Error::DecodingFailed)?;
            let delta_idx = sg.index_of(delta).ok_or(Error::DecodingFailed)?;

            let out_max = self.mul_f_cur_by_gen_chain(algebra, r, stride, sigma_idx, delta_idx)?;
            debug_assert_eq!(out_max, stage_idx);
            let lc = self.poly_tmp_a[stage_idx];
            if lc.is_zero() {
                return Err(Error::DecodingFailed);
            }
            let mut acc = Elem::<F>::ZERO;
            for (j, &s_j) in out_syndromes.iter().enumerate() {
                let c = self.poly_tmp_a[j];
                if !c.is_zero() {
                    acc = acc.add(c.mul(s_j));
                }
            }
            out_syndromes.push(acc.neg().mul(lc.inv()));
        }
        Ok(())
    }

    /// Collect strictly ascending canonical nongap indices of `Delta_tot`.
    pub(crate) fn collect_footprint_indices(
        &self,
        sg: &NumericalSemigroup,
        out_footprint: &mut Vec<usize>,
    ) {
        let m1 = self.m1;
        out_footprint.clear();
        for idx in 0..self.bms_stage_count {
            let val = sg.nongap(idx);
            if val < self.sigma_tot[val % m1] {
                out_footprint.push(idx);
            }
        }
    }

    /// Materialize the $\preceq_\Gamma$-minimal monic locator basis `F_min` and
    /// full Apéry thresholds into `storage`.
    pub(crate) fn materialize_basis(
        &mut self,
        sg: &NumericalSemigroup,
        storage: &mut LocatorStorage<F>,
    ) -> Result<(), Error> {
        let m1 = self.m1;
        let b = F::BYTES;
        let stride = self.poly_stride_bytes();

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
            let sigma_idx = sg.index_of(sigma).ok_or(Error::DecodingFailed)?;
            let poly_off = r * stride;
            for idx in 0..=sigma_idx {
                let off = poly_off + idx * b;
                let c = F::decode(&self.f_cur[off..off + b]);
                if !c.is_zero() {
                    storage.push_term(idx, c);
                }
            }
            storage.finish_generator(sigma);
        }
        Ok(())
    }

    #[inline]
    fn eval_discrepancy_slice(
        &self,
        poly_bytes: &[u8],
        sigma_idx: usize,
        beta_idx: usize,
    ) -> Elem<F> {
        let b = F::BYTES;
        let len_bytes = (sigma_idx + 1) * b;
        let slab_off = beta_idx * self.bms_stage_count * b;
        dot_product_fast::<F>(
            &poly_bytes[..len_bytes],
            &self.slab[slab_off..slab_off + len_bytes],
        )
    }

    fn fill_stage_slab(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        stage_idx: usize,
        s_u: Elem<F>,
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let u = sg.nongap(stage_idx);
        self.slab_set(0, stage_idx, s_u);

        for beta in 1..=stage_idx {
            let g_beta = sg.nongap(beta);
            if g_beta > u {
                break;
            }
            let Some(alpha) = sg.index_of(u - g_beta) else {
                continue;
            };
            let step = algebra
                .decomposition_step(beta)
                .ok_or(Error::DecodingFailed)?;
            let slot = step.generator_slot();
            let pred = step.predecessor();

            let (prod_idx, prod_coeff) = algebra
                .generator_product(slot, alpha)
                .ok_or(Error::DecodingFailed)?;
            let mut acc = Elem::<F>::ZERO;
            for (&lam, &d_lam) in prod_idx.iter().zip(prod_coeff.iter()) {
                acc = acc.add(d_lam.mul(self.slab_get(pred, lam)));
            }

            let (gen_idx, gen_coeff) = algebra
                .generator_product(slot, pred)
                .ok_or(Error::DecodingFailed)?;
            for (&eta, &c_eta) in gen_idx[1..].iter().zip(gen_coeff[1..].iter()) {
                acc = acc.sub(c_eta.mul(self.slab_get(eta, alpha)));
            }

            self.slab_set(beta, alpha, acc.mul(step.inv_leading_coeff()));
        }
        Ok(())
    }

    fn vote_unknown_stage(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        u: usize,
    ) -> Result<Elem<F>, Error> {
        let sg = algebra.semigroup();
        let m1 = self.m1;
        let u_mod = u % m1;
        let stride = self.poly_stride_bytes();
        self.votes.clear();
        let mut total_weight = 0usize;

        for r in 0..m1 {
            let r_prime = if u_mod >= r {
                u_mod - r
            } else {
                m1 + u_mod - r
            };
            let sum_sigma = self.sigma_tot[r] + self.sigma_err[r_prime];
            if u < sum_sigma {
                continue;
            }
            let weight = (u - sum_sigma) / m1 + 1;
            let sigma = self.sigma_tot[r];
            let beta = u - sigma;
            let sigma_idx = sg.index_of(sigma).ok_or(Error::DecodingFailed)?;
            let beta_idx = sg.index_of(beta).ok_or(Error::DecodingFailed)?;
            let poly_bytes = &self.f_cur[r * stride..(r + 1) * stride];
            let d0 = self.eval_discrepancy_slice(poly_bytes, sigma_idx, beta_idx);
            let c_lead = algebra
                .leading_coeff(beta_idx, sigma_idx)
                .ok_or(Error::DecodingFailed)?;
            if c_lead.is_zero() {
                return Err(Error::DecodingFailed);
            }
            let s_hat = d0.neg().mul(c_lead.inv());
            self.votes.push((s_hat, weight));
            total_weight += weight;
        }

        if total_weight == 0 {
            return Err(Error::DecodingFailed);
        }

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

        let mut cand_weight = 0usize;
        for &(val, w) in &self.votes {
            if val == cand {
                cand_weight += w;
            }
        }
        if cand_weight <= total_weight - cand_weight {
            return Err(Error::DecodingFailed);
        }
        Ok(cand)
    }

    #[allow(clippy::too_many_lines)]
    fn bms_update_stage(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        plan: &CsrPlan,
        u: usize,
        t_max: usize,
        delta_err_size: usize,
    ) -> Result<usize, Error> {
        let sg = algebra.semigroup();
        let m1 = self.m1;
        let stride = self.poly_stride_bytes();
        let mut any_case_b = false;

        for r in 0..m1 {
            let sigma = self.sigma_tot[r];
            if u < sigma {
                self.has_test[r] = false;
                self.is_case_b[r] = false;
                self.discrepancies[r] = Elem::<F>::ZERO;
                continue;
            }
            let beta = u - sigma;
            let Some(beta_idx) = sg.index_of(beta) else {
                self.has_test[r] = false;
                self.is_case_b[r] = false;
                self.discrepancies[r] = Elem::<F>::ZERO;
                continue;
            };
            let sigma_idx = sg.index_of(sigma).ok_or(Error::DecodingFailed)?;
            self.has_test[r] = true;
            let poly_bytes = &self.f_cur[r * stride..(r + 1) * stride];
            let d = self.eval_discrepancy_slice(poly_bytes, sigma_idx, beta_idx);
            self.discrepancies[r] = d;
            let in_err = beta < self.sigma_err[beta % m1];
            let case_b = !d.is_zero() && !in_err;
            self.is_case_b[r] = case_b;
            any_case_b |= case_b;
        }

        if !any_case_b {
            for r in 0..m1 {
                if !self.has_test[r] || self.discrepancies[r].is_zero() {
                    continue;
                }
                let beta = u - self.sigma_tot[r];
                let d_r = self.discrepancies[r];
                self.cancel_against_g_cur(algebra, true, r, beta, d_r)?;
            }
            return Ok(delta_err_size);
        }

        // Case B: downward closure of failing beta_r.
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

        // Dual-footprint update (C10).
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
                if sg
                    .index_of(next_sigma)
                    .is_none_or(|idx| idx >= self.bms_stage_count)
                {
                    return Err(Error::DecodingFailed);
                }
                self.sigma_tot_next[p] = next_sigma;
            }
        }

        // Rebuild maximal witnesses G_next.
        self.rebuild_witnesses(sg, plan, u, stride)?;

        // Build next boundary locators F_next.
        self.build_next_locators(algebra, u, stride)?;

        core::mem::swap(&mut self.f_cur, &mut self.f_next);
        core::mem::swap(&mut self.g_cur, &mut self.g_next);
        core::mem::swap(&mut self.g_cur_mu, &mut self.g_next_mu);
        core::mem::swap(&mut self.g_cur_ord, &mut self.g_next_ord);
        self.g_cur_len = self.g_next_len;
        core::mem::swap(&mut self.sigma_tot, &mut self.sigma_tot_next);
        core::mem::swap(&mut self.sigma_err, &mut self.sigma_err_next);

        Ok(delta_err_new_size)
    }

    fn rebuild_witnesses(
        &mut self,
        sg: &NumericalSemigroup,
        plan: &CsrPlan,
        u: usize,
        stride: usize,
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
            let dst = &mut self.g_next[dst_slot * stride..(dst_slot + 1) * stride];

            if mu < self.sigma_err[q] {
                let found = self
                    .g_cur_mu
                    .iter()
                    .take(self.g_cur_len)
                    .position(|&old_mu| old_mu == mu);
                let Some(old_w) = found else {
                    return Err(Error::DecodingFailed);
                };
                dst.copy_from_slice(&self.g_cur[old_w * stride..(old_w + 1) * stride]);
                self.g_next_mu[dst_slot] = self.g_cur_mu[old_w];
                self.g_next_ord[dst_slot] = self.g_cur_ord[old_w];
            } else {
                let r = if u_mod >= q {
                    u_mod - q
                } else {
                    m1 + u_mod - q
                };
                if !self.is_case_b[r] || u - self.sigma_tot[r] != mu {
                    return Err(Error::DecodingFailed);
                }
                dst.copy_from_slice(&self.f_cur[r * stride..(r + 1) * stride]);
                self.g_next_mu[dst_slot] = mu;
                self.g_next_ord[dst_slot] = self.sigma_tot[r];
            }
        }
        Ok(())
    }

    fn build_next_locators(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        u: usize,
        stride: usize,
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let m1 = self.m1;
        let b = F::BYTES;

        for r in 0..m1 {
            let old_sigma = self.sigma_tot[r];
            let new_sigma = self.sigma_tot_next[r];
            let dst_off = r * stride;

            if new_sigma == old_sigma {
                self.f_next[dst_off..dst_off + stride]
                    .copy_from_slice(&self.f_cur[dst_off..dst_off + stride]);
                if self.has_test[r] && !self.discrepancies[r].is_zero() {
                    let beta = u - old_sigma;
                    let d_r = self.discrepancies[r];
                    self.cancel_against_g_cur(algebra, false, r, beta, d_r)?;
                }
            } else {
                // Promote f^{(r)} <- monic(Psi_{new_sigma - old_sigma}(f_cur[r])).
                let old_idx = sg.index_of(old_sigma).ok_or(Error::DecodingFailed)?;
                let delta_idx = sg
                    .index_of(new_sigma - old_sigma)
                    .ok_or(Error::DecodingFailed)?;
                let new_idx =
                    self.mul_f_cur_by_gen_chain(algebra, r, stride, old_idx, delta_idx)?;
                let lc = self.poly_tmp_a[new_idx];
                if lc.is_zero() {
                    return Err(Error::DecodingFailed);
                }
                let inv_lc = lc.inv();
                self.f_next[dst_off..dst_off + stride].fill(0);
                for i in 0..=new_idx {
                    let v = self.poly_tmp_a[i].mul(inv_lc);
                    if !v.is_zero() {
                        let off = dst_off + i * b;
                        F::encode(&mut self.f_next[off..off + b], v);
                    }
                }

                // Cancel promoted polynomial against G_cur iff u - new_sigma in Delta_err_old.
                if u >= new_sigma
                    && let Some(beta_idx) = sg.index_of(u - new_sigma)
                {
                    let beta_new = u - new_sigma;
                    if beta_new < self.sigma_err[beta_new % m1] {
                        let d_new = self.eval_discrepancy_slice(
                            &self.f_next[dst_off..dst_off + stride],
                            new_idx,
                            beta_idx,
                        );
                        if !d_new.is_zero() {
                            self.cancel_against_g_cur(algebra, false, r, beta_new, d_new)?;
                        }
                    } else {
                        debug_assert!(
                            self.eval_discrepancy_slice(
                                &self.f_next[dst_off..dst_off + stride],
                                new_idx,
                                beta_idx,
                            )
                            .is_zero()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn cancel_against_g_cur(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        target_is_cur: bool,
        target_r: usize,
        beta: usize,
        disc: Elem<F>,
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let b = F::BYTES;
        let stride = self.poly_stride_bytes();

        let found_w = self
            .g_cur_mu
            .iter()
            .take(self.g_cur_len)
            .position(|&mu| mu >= beta && sg.contains(mu - beta));
        let Some(w) = found_w else {
            return Err(Error::DecodingFailed);
        };

        let eps = self.g_cur_mu[w] - beta;
        let eps_idx = sg.index_of(eps).ok_or(Error::DecodingFailed)?;
        let g_ord_idx = sg
            .index_of(self.g_cur_ord[w])
            .ok_or(Error::DecodingFailed)?;
        let beta_idx = sg.index_of(beta).ok_or(Error::DecodingFailed)?;

        let shifted_max = self.mul_g_cur_by_gen_chain(algebra, w, stride, g_ord_idx, eps_idx)?;
        if shifted_max >= self.bms_stage_count {
            return Err(Error::DecodingFailed);
        }
        let len_bytes = (shifted_max + 1) * b;
        ops::pack::<F>(
            &mut self.poly_bytes_tmp[..len_bytes],
            &self.poly_tmp_a[..=shifted_max],
        );

        let slab_off = beta_idx * self.bms_stage_count * b;
        let d_witness = dot_product_fast::<F>(
            &self.poly_bytes_tmp[..len_bytes],
            &self.slab[slab_off..slab_off + len_bytes],
        );
        if d_witness.is_zero() {
            return Err(Error::DecodingFailed);
        }
        let scale = disc.mul(d_witness.inv());
        let dst_off = target_r * stride;
        let dst_buf = if target_is_cur {
            &mut self.f_cur[dst_off..dst_off + len_bytes]
        } else {
            &mut self.f_next[dst_off..dst_off + len_bytes]
        };
        ops::mul_add::<F>(dst_buf, scale.neg(), &self.poly_bytes_tmp[..len_bytes]);
        Ok(())
    }

    fn mul_f_cur_by_gen_chain(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        class_r: usize,
        stride: usize,
        src_max: usize,
        delta_idx: usize,
    ) -> Result<usize, Error> {
        let b = F::BYTES;
        let poly_off = class_r * stride;
        ops::unpack::<F>(
            &mut self.poly_tmp_a[..=src_max],
            &self.f_cur[poly_off..poly_off + (src_max + 1) * b],
        );
        self.apply_gen_chain_in_place(algebra, src_max, delta_idx)
    }

    fn mul_g_cur_by_gen_chain(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        witness_w: usize,
        stride: usize,
        src_max: usize,
        delta_idx: usize,
    ) -> Result<usize, Error> {
        let b = F::BYTES;
        let poly_off = witness_w * stride;
        ops::unpack::<F>(
            &mut self.poly_tmp_a[..=src_max],
            &self.g_cur[poly_off..poly_off + (src_max + 1) * b],
        );
        self.apply_gen_chain_in_place(algebra, src_max, delta_idx)
    }

    fn apply_gen_chain_in_place(
        &mut self,
        algebra: &SemigroupAlgebra<F>,
        mut cur_max: usize,
        mut cur_delta: usize,
    ) -> Result<usize, Error> {
        let sg = algebra.semigroup();
        while cur_delta > 0 {
            let step = algebra
                .decomposition_step(cur_delta)
                .ok_or(Error::DecodingFailed)?;
            let slot = step.generator_slot();
            let gen_order = sg.nongap(step.generator_basis_index());
            let next_order = sg.nongap(cur_max) + gen_order;
            let next_max = sg.index_of(next_order).ok_or(Error::DecodingFailed)?;
            self.poly_tmp_b[..=next_max].fill(Elem::<F>::ZERO);

            for i in 0..=cur_max {
                let c = self.poly_tmp_a[i];
                if c.is_zero() {
                    continue;
                }
                let (t_idx, t_coeff) = algebra
                    .generator_product(slot, i)
                    .ok_or(Error::DecodingFailed)?;
                for (&idx, &tc) in t_idx.iter().zip(t_coeff.iter()) {
                    self.poly_tmp_b[idx] = self.poly_tmp_b[idx].add(c.mul(tc));
                }
            }
            core::mem::swap(&mut self.poly_tmp_a, &mut self.poly_tmp_b);
            cur_max = next_max;
            cur_delta = step.predecessor();
        }
        Ok(cur_max)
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

    fn canonicalize_non_minimal(&mut self, algebra: &SemigroupAlgebra<F>) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let m1 = self.m1;
        let b = F::BYTES;
        let stride = self.poly_stride_bytes();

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
            let sigma_star_idx = sg.index_of(sigma_star).ok_or(Error::DecodingFailed)?;
            let delta_idx = sg.index_of(sr - sigma_star).ok_or(Error::DecodingFailed)?;
            let sr_idx =
                self.mul_f_cur_by_gen_chain(algebra, r_star, stride, sigma_star_idx, delta_idx)?;
            let lc = self.poly_tmp_a[sr_idx];
            if lc.is_zero() {
                return Err(Error::DecodingFailed);
            }
            let inv_lc = lc.inv();
            let dst_off = r * stride;
            self.f_cur[dst_off..dst_off + stride].fill(0);
            for i in 0..=sr_idx {
                let v = self.poly_tmp_a[i].mul(inv_lc);
                if !v.is_zero() {
                    let off = dst_off + i * b;
                    F::encode(&mut self.f_cur[off..off + b], v);
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn is_maximal_in_err(
    sg: &NumericalSemigroup,
    plan: &CsrPlan,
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
