//! Progressive early-exit locator root finding over [`EvaluationTable`].

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::geometry::{charge_bytes, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes};
use crate::params::Limits;

const GATHER_CHUNK: usize = 16;

/// Evaluate `sum_{(row, coeff)} coeff * eval[row, .]` into `dst` (`point_count * F::BYTES`)
/// using chunked slice-gather SIMD kernels with zero heap allocation.
///
/// Returns `true` if at least one nonzero term was accumulated, or `false` if
/// all terms were zero (in which case `dst` is filled with canonical zero lanes).
pub(crate) fn eval_linear_combination_slices<F: FieldBuffer>(
    dst: &mut [u8],
    eval: &EvaluationTable<F>,
    terms: impl IntoIterator<Item = (usize, Elem<F>)>,
) -> bool {
    let mut initialized = false;
    let mut chunk_coeffs = [Elem::<F>::ZERO; GATHER_CHUNK];
    let mut chunk_srcs: [&[u8]; GATHER_CHUNK] = [&[]; GATHER_CHUNK];
    let mut count = 0usize;

    for (row, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        chunk_coeffs[count] = coeff;
        chunk_srcs[count] = eval.basis_row(row);
        count += 1;
        if count == GATHER_CHUNK {
            if initialized {
                ops::mul_add_gather::<F>(dst, &chunk_coeffs[..count], &chunk_srcs[..count]);
            } else {
                ops::mul_into_gather::<F>(dst, &chunk_coeffs[..count], &chunk_srcs[..count]);
                initialized = true;
            }
            count = 0;
        }
    }
    if count > 0 {
        if initialized {
            ops::mul_add_gather::<F>(dst, &chunk_coeffs[..count], &chunk_srcs[..count]);
        } else {
            ops::mul_into_gather::<F>(dst, &chunk_coeffs[..count], &chunk_srcs[..count]);
            initialized = true;
        }
    }
    if !initialized {
        for lane in dst.chunks_exact_mut(F::BYTES) {
            F::encode(lane, Elem::<F>::ZERO);
        }
    }
    initialized
}

/// Pre-allocated scratch buffers for progressive locator evaluation and root
/// filtering across all `point_count` evaluation points (`A4` zero steady-state alloc).
#[derive(Clone, Debug)]
pub(crate) struct LocateScratch<F: FieldBuffer> {
    point_count: usize,
    /// Packed `point_count * F::BYTES` evaluation buffer for the first locator.
    eval_buf: Vec<u8>,
    /// Pre-allocated offsets for `fgf::ops::mul_into_gather_offsets`.
    offsets: Vec<u32>,
    /// Pre-allocated coefficients parallel to `offsets`.
    coeffs: Vec<Elem<F>>,
    /// Surviving candidate root positions (strictly ascending).
    candidates: Vec<usize>,
    /// Secondary buffer for double-buffered filtering.
    next_candidates: Vec<usize>,
}

impl<F: FieldBuffer> LocateScratch<F> {
    /// Allocate locator-evaluation scratch for `point_count` points and up to
    /// `max_terms` terms per locator polynomial.
    pub(crate) fn new(
        point_count: usize,
        max_terms: usize,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let eval_bytes = checked_mul(point_count, F::BYTES, "locator eval buffer")?;
        let off_bytes = vec_bytes::<u32>(max_terms, "locator gather offsets")?;
        let coeff_bytes = vec_bytes::<Elem<F>>(max_terms, "locator gather coeffs")?;
        let cand_bytes = vec_bytes::<usize>(point_count, "locator candidate positions")?;

        charge_bytes(budget, eval_bytes, "locator eval buffer", limits)?;
        charge_bytes(budget, off_bytes, "locator gather offsets", limits)?;
        charge_bytes(budget, coeff_bytes, "locator gather coeffs", limits)?;
        charge_bytes(budget, cand_bytes, "locator candidate positions", limits)?;
        charge_bytes(
            budget,
            cand_bytes,
            "locator next candidate positions",
            limits,
        )?;

        Ok(Self {
            point_count,
            eval_buf: try_vec_with_elem(0u8, eval_bytes, "locator eval buffer")?,
            offsets: try_reserve_vec(max_terms, "locator gather offsets")?,
            coeffs: try_reserve_vec(max_terms, "locator gather coeffs")?,
            candidates: try_reserve_vec(point_count, "locator candidate positions")?,
            next_candidates: try_reserve_vec(point_count, "locator next candidate positions")?,
        })
    }

    /// Evaluate the first locator `sum_{(row, c)} c * Phi[row, .]` across all
    /// `point_count` coordinates using SIMD gather kernels, and populate
    /// `self.candidates` with every coordinate `k` whose decoded value is zero.
    ///
    /// Decodes each lane via `F::decode(...).is_zero()` so noncanonical prime-field
    /// zero aliases are handled accurately.
    pub(crate) fn evaluate_first(&mut self, eval: &EvaluationTable<F>, terms: &[(usize, Elem<F>)]) {
        self.candidates.clear();
        if terms.is_empty() {
            for k in 0..self.point_count {
                self.candidates.push(k);
            }
            return;
        }

        let pitch = eval.pitch_bytes();
        let max_row = terms.iter().map(|&(r, _)| r).max().unwrap_or(0);
        let max_off = max_row.checked_mul(pitch);
        let use_offsets = max_off.is_some_and(|off| u32::try_from(off).is_ok());

        if use_offsets && terms.len() <= self.offsets.capacity() {
            self.offsets.clear();
            self.coeffs.clear();
            for &(row, coeff) in terms {
                if !coeff.is_zero() {
                    self.offsets.push((row * pitch) as u32);
                    self.coeffs.push(coeff);
                }
            }
            if self.coeffs.is_empty() {
                for k in 0..self.point_count {
                    self.candidates.push(k);
                }
                return;
            }
            ops::mul_into_gather_offsets::<F>(
                &mut self.eval_buf,
                &self.coeffs,
                &self.offsets,
                eval.region(),
            );
        } else if !eval_linear_combination_slices(&mut self.eval_buf, eval, terms.iter().copied()) {
            for k in 0..self.point_count {
                self.candidates.push(k);
            }
            return;
        }

        let b = F::BYTES;
        for k in 0..self.point_count {
            let lane = &self.eval_buf[k * b..(k + 1) * b];
            if F::decode(lane).is_zero() {
                self.candidates.push(k);
            }
        }
    }

    /// Filter the surviving `self.candidates` against an additional locator
    /// `sum_{(row, c)} c * Phi[row, k] == 0`.
    pub(crate) fn filter_next(&mut self, eval: &EvaluationTable<F>, terms: &[(usize, Elem<F>)]) {
        if self.candidates.is_empty() || terms.is_empty() {
            return;
        }
        self.next_candidates.clear();
        for &k in &self.candidates {
            let mut acc = Elem::<F>::ZERO;
            for &(row, coeff) in terms {
                if !coeff.is_zero() {
                    acc = acc.add(coeff.mul(eval.eval_at(row, k)));
                }
            }
            if acc.is_zero() {
                self.next_candidates.push(k);
            }
        }
        core::mem::swap(&mut self.candidates, &mut self.next_candidates);
    }

    /// Surviving strictly ascending candidate error positions.
    #[inline]
    pub(crate) fn candidates(&self) -> &[usize] {
        &self.candidates
    }

    /// Verify exact support cardinality `|E| == expected_cardinality` AND
    /// complete inclusion `erased subseteq E`.
    #[inline]
    pub(crate) fn verify_cardinality_and_erasures(
        &self,
        expected_cardinality: usize,
        erased: &[usize],
    ) -> bool {
        if self.candidates.len() != expected_cardinality {
            return false;
        }
        for &pos in erased {
            if self.candidates.binary_search(&pos).is_err() {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::prime::Residue;
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use order_domain::eval::EvaluationTable;
    use order_domain::params::Limits as OdLimits;

    use super::{LocateScratch, eval_linear_combination_slices};
    use crate::params::Limits;

    type F29 = FiniteField<29, 1, Residue>;

    #[test]
    fn locate_slice_gather_chunks_empty_and_zero_terms() {
        let n = 8;
        let m = 20;
        let mut rows: Vec<Vec<Elem<F29>>> = Vec::with_capacity(m);
        for r in 0..m {
            rows.push(
                (0..n)
                    .map(|k| Elem::<F29>::from_index(((r + 1) * (k + 1) % 29) as u128).expect("e"))
                    .collect(),
            );
        }
        let slices: Vec<&[Elem<F29>]> = rows.iter().map(Vec::as_slice).collect();
        let eval = EvaluationTable::from_rows(&slices, OdLimits::default()).expect("eval");

        // 1. >16 terms + embedded zero coeff exercises multi-chunk mul_into_gather + mul_add_gather.
        let mut terms: Vec<(usize, Elem<F29>)> = (0..18)
            .map(|r| (r, Elem::<F29>::from_index((r as u128 % 28) + 1).expect("c")))
            .collect();
        terms.push((18, Elem::<F29>::ZERO));
        terms.push((19, Elem::<F29>::ONE));
        let mut dst = vec![0u8; n * F29::BYTES];
        assert!(eval_linear_combination_slices(
            &mut dst,
            &eval,
            terms.iter().copied()
        ));
        for k in 0..n {
            let mut expected = Elem::<F29>::ZERO;
            for &(r, c) in &terms {
                expected = expected.add(c.mul(eval.eval_at(r, k)));
            }
            let got = F29::decode(&dst[k * F29::BYTES..(k + 1) * F29::BYTES]);
            assert_eq!(got, expected);
        }

        // 2. All-zero terms returns false and zeroes destination lanes.
        assert!(!eval_linear_combination_slices(
            &mut dst,
            &eval,
            [(0usize, Elem::<F29>::ZERO), (1usize, Elem::<F29>::ZERO)]
        ));
        for k in 0..n {
            assert!(F29::decode(&dst[k * F29::BYTES..(k + 1) * F29::BYTES]).is_zero());
        }

        // 3. LocateScratch with tiny offset capacity exercises fallback, empty, all-zero, and filter_next.
        let mut budget = 0usize;
        let mut scratch =
            LocateScratch::<F29>::new(n, 1, &mut budget, Limits::default()).expect("s");
        scratch.evaluate_first(&eval, &[]);
        assert_eq!(scratch.candidates().len(), n);

        scratch.evaluate_first(&eval, &[(0, Elem::<F29>::ZERO)]);
        assert_eq!(scratch.candidates().len(), n);

        scratch.evaluate_first(&eval, &[(0, Elem::<F29>::ZERO), (1, Elem::<F29>::ZERO)]);
        assert_eq!(scratch.candidates().len(), n);

        // Fallback path (`terms.len() > offsets.capacity() == 1`) with nonzero terms.
        scratch.evaluate_first(&eval, &[(0, Elem::<F29>::ONE), (1, Elem::<F29>::ONE)]);
        assert!(!scratch.verify_cardinality_and_erasures(3, &[0]));

        // `verify_cardinality_and_erasures` missing erasure check.
        scratch.evaluate_first(&eval, &[]);
        assert!(scratch.verify_cardinality_and_erasures(n, &[0, 3]));
        assert!(!scratch.verify_cardinality_and_erasures(n, &[99]));
        scratch.filter_next(&eval, &[]);
        assert_eq!(scratch.candidates().len(), n);
    }
}
