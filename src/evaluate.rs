//! Zero-allocation pre-warmed `Ple` error-value solver ladder, syndrome
//! extraction, full-check verification, and transactional word correction (`C7-A`, `C8`).

use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use gfm::dense::{Matrix, Ple, SolveScratch};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::geometry::{charge_bytes, checked_add, checked_mul, try_reserve_vec, vec_bytes};
use crate::outcome::DecodeReport;
use crate::params::Limits;

/// One pre-warmed `gfm::dense::Ple` solver bucket of exact square dimension `order`.
///
/// Each bucket owns its own `rhs` (`order x 1`), `out` (`order x 1`), and
/// pre-warmed `SolveScratch` so alternating bucket sizes across frames never
/// triggers `SolveScratch::ensure` reallocations (`C7-A`, `A4`).
#[derive(Debug)]
pub(crate) struct SolveSlot<F: FieldBuffer> {
    order: usize,
    ple: Ple<F>,
    rhs: Matrix<F>,
    out: Matrix<F>,
    scratch: SolveScratch<F>,
}

impl<F: FieldBuffer> SolveSlot<F> {
    /// Estimate the memory footprint of a `SolveSlot` of square size `order`.
    pub(crate) fn estimate_bytes(order: usize) -> Result<usize, Error> {
        let sq = checked_mul(order, order, "solver ple matrix")?;
        let lu_bytes = checked_mul(sq, F::BYTES, "solver ple matrix")?;
        let vec_bytes_f = checked_mul(order, F::BYTES, "solver vector")?;
        // rhs + out + SolveScratch workspace + 4 permutation/profile usize vecs.
        let vecs = checked_mul(3, vec_bytes_f, "solver scratch vectors")?;
        let perms = checked_mul(
            4,
            vec_bytes::<usize>(order, "solver perms")?,
            "solver perms",
        )?;
        let sum = checked_add(lu_bytes, vecs, "solver slot")?;
        checked_add(sum, perms, "solver slot")
    }

    /// Construct and pre-warm a `SolveSlot` of dimension `order >= 1`.
    pub(crate) fn new(order: usize, budget: &mut usize, limits: Limits) -> Result<Self, Error> {
        debug_assert!(order >= 1);
        let est = Self::estimate_bytes(order)?;
        charge_bytes(budget, est, "ple solver bucket", limits)?;

        let id = Matrix::<F>::identity(order).map_err(|_| Error::GeometryOverflow {
            resource: "solver identity matrix",
        })?;
        let ple = Ple::decompose(id);
        let rhs = Matrix::<F>::zeros(order, 1).map_err(|_| Error::GeometryOverflow {
            resource: "solver rhs vector",
        })?;
        let mut out = Matrix::<F>::zeros(order, 1).map_err(|_| Error::GeometryOverflow {
            resource: "solver out vector",
        })?;
        let mut scratch = SolveScratch::<F>::new();
        // Pre-warm `SolveScratch` once at workspace construction so steady-state
        // `solve_into` performs zero heap allocations.
        let _ = ple.solve_into(&rhs, &mut out, &mut scratch);

        Ok(Self {
            order,
            ple,
            rhs,
            out,
            scratch,
        })
    }

    /// Solve a full-rank `tau x tau` system (`1 <= tau <= self.order`) by
    /// identity-padding to `self.order`, verifying `ple.rank() == self.order`,
    /// and writing `tau` solution elements into `out_values`.
    pub(crate) fn solve_padded(
        &mut self,
        eval: &EvaluationTable<F>,
        footprint_rows: &[usize],
        positions: &[usize],
        syndromes_at_footprint: &[Elem<F>],
        out_values: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        let tau = positions.len();
        debug_assert_eq!(tau, footprint_rows.len());
        debug_assert_eq!(tau, syndromes_at_footprint.len());
        debug_assert!(tau >= 1 && tau <= self.order);

        let order = self.order;
        self.ple.redecompose(|view| {
            for (r, &basis_row) in footprint_rows.iter().enumerate() {
                for (c, &pos) in positions.iter().enumerate() {
                    view.set(r, c, eval.eval_at(basis_row, pos));
                }
            }
            for k in tau..order {
                view.set(k, k, Elem::<F>::ONE);
            }
        });

        // Mandatory full-rank guard: `Ple::solve_into` silently zeroes free
        // variables on consistent singular systems (`C7-A`).
        if self.ple.rank() != order {
            return Err(Error::DecodingFailed);
        }

        for (r, &syn) in syndromes_at_footprint.iter().enumerate() {
            self.rhs.set(r, 0, syn);
        }
        for r in tau..order {
            self.rhs.set(r, 0, Elem::<F>::ZERO);
        }

        self.ple
            .solve_into(&self.rhs, &mut self.out, &mut self.scratch)
            .map_err(|_| Error::DecodingFailed)?;

        out_values.clear();
        for r in 0..tau {
            out_values.push(self.out.get(r, 0));
        }
        Ok(())
    }
}

/// Power-of-two ladder of pre-warmed [`SolveSlot`] buckets covering every
/// support size `1..=max_tau` (`4, 8, 16, 32, 64, 128, ... < max_tau` plus an
/// exact top bucket at `max_tau`).
#[derive(Debug)]
pub(crate) struct SolveLadder<F: FieldBuffer> {
    max_tau: usize,
    slots: Vec<SolveSlot<F>>,
}

impl<F: FieldBuffer> SolveLadder<F> {
    /// Allocate and pre-warm all buckets needed for `tau in 1..=max_tau`.
    pub(crate) fn new(max_tau: usize, budget: &mut usize, limits: Limits) -> Result<Self, Error> {
        if max_tau == 0 {
            return Ok(Self {
                max_tau: 0,
                slots: Vec::new(),
            });
        }

        let mut sizes = Vec::new();
        let mut cur = 4usize;
        while cur < max_tau {
            sizes.push(cur);
            match cur.checked_mul(2) {
                Some(next) => cur = next,
                None => break,
            }
        }
        sizes.push(max_tau);

        let mut slots = try_reserve_vec(sizes.len(), "solver ladder")?;
        for k in sizes {
            slots.push(SolveSlot::new(k, budget, limits)?);
        }

        Ok(Self { max_tau, slots })
    }

    /// Solve `sum_{c in 0..tau} Phi[footprint_rows[r], positions[c]] * e_c = syndromes[r]`.
    pub(crate) fn solve_error_values(
        &mut self,
        eval: &EvaluationTable<F>,
        footprint_rows: &[usize],
        positions: &[usize],
        syndromes_at_footprint: &[Elem<F>],
        out_values: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        let tau = positions.len();
        if tau == 0 {
            out_values.clear();
            return Ok(());
        }
        if tau > self.max_tau {
            return Err(Error::DecodingFailed);
        }
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.order >= tau)
            .ok_or(Error::DecodingFailed)?;
        slot.solve_padded(
            eval,
            footprint_rows,
            positions,
            syndromes_at_footprint,
            out_values,
        )
    }
}

/// Field inner product `sum(a[i] * b[i])` using an inline scalar loop below
/// 16 bytes to avoid short-slice SIMD dispatch overhead (`nanithefkuc/fgf#242`).
///
/// Remove the short-slice branch once `fgf 4.5.2+` adds it upstream.
#[inline]
pub(crate) fn dot_product_fast<F: FieldBuffer>(a: &[u8], b: &[u8]) -> Elem<F> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % F::BYTES, 0);
    if a.len() < 16 {
        let mut acc = Elem::<F>::ZERO;
        for (x, y) in a.chunks_exact(F::BYTES).zip(b.chunks_exact(F::BYTES)) {
            acc = acc.add(F::decode(x).mul(F::decode(y)));
        }
        acc
    } else {
        dot_product_simd::<F>(a, b)
    }
}

#[inline(never)]
fn dot_product_simd<F: FieldBuffer>(a: &[u8], b: &[u8]) -> Elem<F> {
    ops::dot_product::<F>(a, b)
}

/// Extract all known syndromes `s_i = dot_product(Phi[i, .], word)` for `i in checks`.
#[inline]
pub(crate) fn extract_known_syndromes<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    checks: &CheckMask,
    word: &[u8],
    out: &mut Vec<Elem<F>>,
) {
    out.clear();
    for &basis_idx in checks.known_indices() {
        out.push(dot_product_fast::<F>(eval.basis_row(basis_idx), word));
    }
}

/// Returns `true` iff every element of `known` is zero.
#[inline]
pub(crate) fn all_syndromes_zero<F: FieldBuffer>(known: &[Elem<F>]) -> bool {
    known.iter().all(|e| e.is_zero())
}

/// Filter recovered `(positions, values)` to nonzero magnitudes, enforce the
/// certified bounded-distance inequality `2 * unflagged + |U| < d_FR`, and
/// verify every known syndrome in `checks` against `known_syndromes` (`C8`).
///
/// Leaves `out_positions` and `out_magnitudes` populated ONLY on `Ok`.
#[allow(clippy::too_many_lines)]
pub(crate) fn verify_and_finalize<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    checks: &CheckMask,
    known_syndromes: &[Elem<F>],
    erased: &[usize],
    erased_bits: &mut [u64],
    positions: &[usize],
    values: &[Elem<F>],
    designed_distance: usize,
    out_positions: &mut Vec<usize>,
    out_magnitudes: &mut Vec<Elem<F>>,
) -> Result<DecodeReport, Error> {
    debug_assert_eq!(positions.len(), values.len());
    debug_assert_eq!(checks.check_count(), known_syndromes.len());

    // Mark erased coordinates temporarily to count `|supp(e) \ U|` in O(1) per position.
    for &pos in erased {
        erased_bits[pos >> 6] |= 1u64 << (pos & 63);
    }

    out_positions.clear();
    out_magnitudes.clear();
    let mut unflagged_errors = 0usize;

    for (&pos, &mag) in positions.iter().zip(values.iter()) {
        if mag.is_zero() {
            continue;
        }
        out_positions.push(pos);
        out_magnitudes.push(mag);
        if (erased_bits[pos >> 6] & (1u64 << (pos & 63))) == 0 {
            unflagged_errors += 1;
        }
    }

    for &pos in erased {
        erased_bits[pos >> 6] &= !(1u64 << (pos & 63));
    }

    // Strict bounded-distance radius check: `2 * unflagged + erasures < d_FR`.
    let cost = unflagged_errors
        .saturating_mul(2)
        .saturating_add(erased.len());
    if cost >= designed_distance {
        out_positions.clear();
        out_magnitudes.clear();
        return Err(Error::DecodingFailed);
    }

    // Mandatory full-K known-syndrome verification across every check index.
    for (&basis_idx, &expected) in checks.known_indices().iter().zip(known_syndromes.iter()) {
        let mut acc = Elem::<F>::ZERO;
        for (&pos, &mag) in out_positions.iter().zip(out_magnitudes.iter()) {
            acc = acc.add(eval.eval_at(basis_idx, pos).mul(mag));
        }
        if acc != expected {
            out_positions.clear();
            out_magnitudes.clear();
            return Err(Error::DecodingFailed);
        }
    }

    Ok(DecodeReport::new(
        out_positions.len(),
        unflagged_errors,
        erased.len(),
    ))
}

/// Apply verified corrections (`word[pos] -= mag`) and canonicalize every erased
/// lane (even when `e_k == 0`). Call ONLY after [`verify_and_finalize`] succeeds.
pub(crate) fn apply_correction_and_canonicalize<F: FieldBuffer>(
    word: &mut [u8],
    positions: &[usize],
    magnitudes: &[Elem<F>],
    erased: &[usize],
) {
    let b = F::BYTES;
    for &pos in erased {
        let lane = &mut word[pos * b..(pos + 1) * b];
        let val = F::decode(lane);
        F::encode(lane, val);
    }
    for (&pos, &mag) in positions.iter().zip(magnitudes.iter()) {
        let lane = &mut word[pos * b..(pos + 1) * b];
        let fixed = F::decode(lane).sub(mag);
        F::encode(lane, fixed);
    }
}

/// Estimate byte size of a `Matrix<F>` of shape `rows x cols` (including alignment overhead).
#[inline]
pub(crate) fn estimate_gfm_matrix_bytes<F: FieldBuffer>(
    rows: usize,
    cols: usize,
    resource: &'static str,
) -> Result<usize, Error> {
    let row_bytes = checked_mul(cols, F::BYTES, resource)?;
    // Round up to 32-byte gfm row alignment.
    let aligned = row_bytes
        .checked_add(31)
        .map(|x| x & !31usize)
        .ok_or(Error::GeometryOverflow { resource })?;
    let stride = aligned.max(32);
    let data = checked_mul(rows, stride, resource)?;
    let meta = checked_mul(rows, size_of::<usize>(), resource)?;
    checked_add(data, meta, resource)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldElem, FiniteField};
    use order_domain::eval::EvaluationTable;
    use order_domain::params::Limits as OdLimits;

    use super::*;

    type Gf7 = FiniteField<7, 1>;
    type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
    type Gf64 = FiniteField<2, 6, BinaryPoly<0x43>>;
    type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

    fn assert_dot_product_fast_parity<F: FieldBuffer>(modulus: u128) {
        let mut a_elems = Vec::with_capacity(64);
        let mut b_elems = Vec::with_capacity(64);
        for i in 0..64usize {
            let av = ((i as u128).wrapping_mul(17).wrapping_add(5)) % modulus;
            let bv = ((i as u128).wrapping_mul(29).wrapping_add(11)) % modulus;
            a_elems.push(Elem::<F>::from_index(av).expect("a"));
            b_elems.push(Elem::<F>::from_index(bv).expect("b"));
        }
        let mut a_bytes = vec![0u8; 64 * F::BYTES];
        let mut b_bytes = vec![0u8; 64 * F::BYTES];
        ops::pack::<F>(&mut a_bytes, &a_elems);
        ops::pack::<F>(&mut b_bytes, &b_elems);
        for len in 0..=64usize {
            let end = len * F::BYTES;
            assert_eq!(
                dot_product_fast::<F>(&a_bytes[..end], &b_bytes[..end]),
                ops::dot_product::<F>(&a_bytes[..end], &b_bytes[..end]),
                "parity mismatch for {} at len={len}",
                F::NAME
            );
        }
    }

    #[test]
    fn dot_product_fast_matches_fgf_across_fields_and_lengths() {
        assert_dot_product_fast_parity::<Gf16>(16);
        assert_dot_product_fast_parity::<Gf64>(64);
        assert_dot_product_fast_parity::<Gf256>(256);
        assert_dot_product_fast_parity::<Gf7>(7);
        assert_dot_product_fast_parity::<Mersenne31>(0x7FFF_FFFF);
    }

    #[test]
    fn solve_ladder_empty_zero_and_over_cap() {
        let mut budget = 0usize;
        let mut ladder0 = SolveLadder::<Gf7>::new(0, &mut budget, Limits::default()).expect("0");
        let eval =
            EvaluationTable::<Gf7>::from_rows(&[&[Elem::<Gf7>::ONE][..]], OdLimits::default())
                .expect("eval");
        let mut out = Vec::new();
        ladder0
            .solve_error_values(&eval, &[], &[], &[], &mut out)
            .expect("tau == 0");
        assert_eq!(out.len(), 0);
        assert_eq!(
            ladder0.solve_error_values(&eval, &[0], &[0], &[Elem::<Gf7>::ONE], &mut out),
            Err(Error::DecodingFailed)
        );
        assert!(estimate_gfm_matrix_bytes::<Gf7>(4, 4, "test").is_ok());
    }
}
