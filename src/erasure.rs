//! Zero-allocation deterministic echelon erasure seeding shared across all engines.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::geometry::{charge_bytes, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes};
use crate::params::Limits;

/// Pre-allocated workspace scratch for sweeping evaluation rows over an erased
/// coordinate set `U` (`|U| = rho <= max_erasures`), discovering the ordered
/// independent erasure footprint `Delta_U` (`|Delta_U| = r_U <= rho`), and
/// computing exact monic erasure locators / row-elimination combinations with
/// zero steady-state heap allocations (`A4`).
///
/// Maintains:
/// - `echelon[k, c]` (`0 <= k < rank`, `0 <= c < rho`): reduced pivot rows
///   with `echelon[k, pivot_cols[k]] == 1` and `echelon[k, pivot_cols[j]] == 0`
///   for all `j < k`.
/// - `trans[k, a]` (`0 <= a <= k`): lower-triangular row-operation matrix such
///   that `echelon[k, .] == sum_{a <= k} trans[k, a] * eval[pivot_rows[a], U]`.
#[derive(Clone, Debug)]
pub(crate) struct ErasureScratch<F: FieldBuffer> {
    max_erasures: usize,
    rho: usize,
    pivot_rows: Vec<usize>,
    pivot_cols: Vec<usize>,
    /// Row-major `max_erasures x max_erasures` buffer (stride = `rho` during active sweep).
    echelon: Vec<Elem<F>>,
    /// Row-major `max_erasures x max_erasures` transformation matrix (stride = `rho`).
    trans: Vec<Elem<F>>,
    /// Temporary row values over `U` (length `<= max_erasures`).
    cur_vals: Vec<Elem<F>>,
    /// Temporary linear-combination coefficients over `pivot_rows[0..rank]`.
    cur_comb: Vec<Elem<F>>,
}

impl<F: FieldBuffer> ErasureScratch<F> {
    /// Allocate reusable erasure-seeding scratch for up to `max_erasures` erased coordinates.
    pub(crate) fn new(
        max_erasures: usize,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let sq = checked_mul(max_erasures, max_erasures, "erasure echelon matrix")?;
        let mat_bytes = vec_bytes::<Elem<F>>(sq, "erasure echelon matrix")?;
        let vec_elem_bytes = vec_bytes::<Elem<F>>(max_erasures, "erasure scratch vector")?;
        let idx_bytes = vec_bytes::<usize>(max_erasures, "erasure pivot indices")?;

        charge_bytes(budget, mat_bytes, "erasure echelon matrix", limits)?;
        charge_bytes(budget, mat_bytes, "erasure transform matrix", limits)?;
        charge_bytes(budget, vec_elem_bytes, "erasure row buffer", limits)?;
        charge_bytes(budget, vec_elem_bytes, "erasure combination buffer", limits)?;
        charge_bytes(budget, idx_bytes, "erasure pivot rows", limits)?;
        charge_bytes(budget, idx_bytes, "erasure pivot cols", limits)?;

        Ok(Self {
            max_erasures,
            rho: 0,
            pivot_rows: try_reserve_vec(max_erasures, "erasure pivot rows")?,
            pivot_cols: try_reserve_vec(max_erasures, "erasure pivot cols")?,
            echelon: try_vec_with_elem(Elem::<F>::ZERO, sq, "erasure echelon matrix")?,
            trans: try_vec_with_elem(Elem::<F>::ZERO, sq, "erasure transform matrix")?,
            cur_vals: try_vec_with_elem(Elem::<F>::ZERO, max_erasures, "erasure row buffer")?,
            cur_comb: try_vec_with_elem(Elem::<F>::ZERO, max_erasures, "erasure comb buffer")?,
        })
    }

    /// Reset the echelon basis for a new erasure set of size `rho <= max_erasures`.
    #[inline]
    pub(crate) fn reset(&mut self, rho: usize) {
        debug_assert!(rho <= self.max_erasures);
        self.rho = rho;
        self.pivot_rows.clear();
        self.pivot_cols.clear();
    }

    /// Number of linearly independent erasure pivot rows discovered so far.
    #[inline]
    pub(crate) fn rank(&self) -> usize {
        self.pivot_rows.len()
    }

    /// Strictly ascending basis indices of the discovered erasure pivot rows (`Delta_U`).
    #[inline]
    pub(crate) fn pivot_rows(&self) -> &[usize] {
        &self.pivot_rows
    }

    /// Attempt to insert `basis_row` evaluated on `erased` (`len == self.rho`) into the
    /// incremental row-echelon basis.
    ///
    /// - If `eval[basis_row, erased]` increases rank, appends `basis_row` to `pivot_rows`
    ///   and returns `true`.
    /// - If `eval[basis_row, erased]` lies in the span of existing `pivot_rows[0..rank]`,
    ///   leaves `pivot_rows` unchanged, stores the exact linear-combination weights
    ///   `c[0..rank]` in `self.last_combination()` satisfying
    ///   `eval[basis_row, U] == sum_{a < rank} c[a] * eval[pivot_rows[a], U]`,
    ///   and returns `false`.
    pub(crate) fn offer_row(
        &mut self,
        eval: &EvaluationTable<F>,
        basis_row: usize,
        erased: &[usize],
    ) -> bool {
        let rho = self.rho;
        debug_assert_eq!(erased.len(), rho);
        let rank = self.pivot_rows.len();

        for (c, &pos) in erased.iter().enumerate() {
            self.cur_vals[c] = eval.eval_at(basis_row, pos);
        }
        self.cur_comb[..rank].fill(Elem::<F>::ZERO);

        for k in 0..rank {
            let pcol = self.pivot_cols[k];
            let factor = self.cur_vals[pcol];
            if factor.is_zero() {
                continue;
            }
            let ech_off = k * rho;
            for c in 0..rho {
                let prod = factor.mul(self.echelon[ech_off + c]);
                self.cur_vals[c] = self.cur_vals[c].sub(prod);
            }
            let tr_off = k * rho;
            for a in 0..=k {
                let prod = factor.mul(self.trans[tr_off + a]);
                self.cur_comb[a] = self.cur_comb[a].add(prod);
            }
        }

        // Find first nonzero entry in reduced `cur_vals[0..rho]`.
        let pcol = self.cur_vals[..rho].iter().position(|v| !v.is_zero());
        let Some(pcol) = pcol else {
            return false;
        };

        let inv = self.cur_vals[pcol].inv();
        let ech_off = rank * rho;
        for c in 0..rho {
            self.echelon[ech_off + c] = self.cur_vals[c].mul(inv);
        }
        let tr_off = rank * rho;
        for a in 0..rank {
            self.trans[tr_off + a] = self.cur_comb[a].neg().mul(inv);
        }
        self.trans[tr_off + rank] = inv;

        self.pivot_rows.push(basis_row);
        self.pivot_cols.push(pcol);
        true
    }

    /// Express a dependent `basis_row` as a linear combination of the current
    /// `pivot_rows[0..rank]` on `erased`.
    ///
    /// Returns `Some(&[Elem<F>])` of length `rank` with weights `c` satisfying
    /// `eval[basis_row, U] == sum_{a < rank} c[a] * eval[pivot_rows[a], U]`
    /// (so `phi_{basis_row} - sum c[a] * phi_{pivot_rows[a]}` vanishes on `U`),
    /// or `None` if `basis_row` is NOT in the span of `pivot_rows`.
    pub(crate) fn express_dependent(
        &mut self,
        eval: &EvaluationTable<F>,
        basis_row: usize,
        erased: &[usize],
    ) -> Option<&[Elem<F>]> {
        let rho = self.rho;
        debug_assert_eq!(erased.len(), rho);
        let rank = self.pivot_rows.len();

        for (c, &pos) in erased.iter().enumerate() {
            self.cur_vals[c] = eval.eval_at(basis_row, pos);
        }
        self.cur_comb[..rank].fill(Elem::<F>::ZERO);

        for k in 0..rank {
            let pcol = self.pivot_cols[k];
            let factor = self.cur_vals[pcol];
            if factor.is_zero() {
                continue;
            }
            let ech_off = k * rho;
            for c in 0..rho {
                let prod = factor.mul(self.echelon[ech_off + c]);
                self.cur_vals[c] = self.cur_vals[c].sub(prod);
            }
            let tr_off = k * rho;
            for a in 0..=k {
                let prod = factor.mul(self.trans[tr_off + a]);
                self.cur_comb[a] = self.cur_comb[a].add(prod);
            }
        }

        if self.cur_vals[..rho].iter().any(|v| !v.is_zero()) {
            return None;
        }
        Some(&self.cur_comb[..rank])
    }

    /// Combination weights `c[0..rank]` populated by the most recent dependent
    /// [`Self::offer_row`] call (returning `false`).
    #[inline]
    pub(crate) fn last_combination(&self) -> &[Elem<F>] {
        &self.cur_comb[..self.pivot_rows.len()]
    }

    /// Sweep `0..row_limit` in ascending order, collecting up to `erased.len()`
    /// linearly independent pivot rows into `self.pivot_rows()`.
    ///
    /// Returns `true` if full rank `erased.len()` was achieved (stopping early
    /// as soon as `rank == erased.len()`), or `false` if the columns on `erased`
    /// are rank-deficient across `0..row_limit`.
    pub(crate) fn sweep_full_rank(
        &mut self,
        eval: &EvaluationTable<F>,
        row_limit: usize,
        erased: &[usize],
    ) -> bool {
        self.reset(erased.len());
        if erased.is_empty() {
            return true;
        }
        for row in 0..row_limit {
            let _ = self.offer_row(eval, row, erased);
            if self.pivot_rows.len() == erased.len() {
                return true;
            }
        }
        self.pivot_rows.len() == erased.len()
    }
}
