//! [`OrderKind::WeaklyWellBehaving`](order_domain::bounds::OrderKind::WeaklyWellBehaving)
//! exact local prefix-rank $(R1)+(R2)$ majority voting and locator extraction (`C3`).

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::locate::LocateScratch;
use crate::matrix::wb::expand_locator_terms;
use crate::matrix::workspace::{ErasureTransformRef, WwbScratch};

/// Complete all syndromes in `0..table.syndrome_horizon()` for a
/// [`OrderKind::WeaklyWellBehaving`](order_domain::bounds::OrderKind::WeaklyWellBehaving)
/// table via exact local prefix-rank $(R1)+(R2)$ majority voting.
///
/// At each unknown stage `u`, each unmasked cell `(i, j) in table.stage_cells(u)`
/// tests both `(R2)` `S_tilde[I, j] in colspan(S_tilde[I, J_i(u)])` and `(R1)`
/// `S_tilde[i, J_i(u)] in rowspan(S_tilde[I, J_i(u)])` before casting a single
/// well-defined vote. After all stages finish, global pivot rows of `S_tilde`
/// are extracted in strictly ascending order and verified against `<= t_limit`.
#[allow(clippy::too_many_lines)]
pub(crate) fn complete_wwb<F: FieldBuffer>(
    table: &OrderTable<F>,
    checks: &CheckMask,
    known_syndromes: &[Elem<F>],
    t_limit: usize,
    elim: ErasureTransformRef<'_, F>,
    syndromes: &mut [Elem<F>],
    footprint_indices: &mut Vec<usize>,
    votes: &mut Vec<Elem<F>>,
    wwb: &mut WwbScratch<F>,
) -> Result<(), Error> {
    let horizon = table.syndrome_horizon();
    let row_count = table.row_count();
    let col_count = table.col_count();

    syndromes.fill(Elem::<F>::ZERO);
    for (&idx, &val) in checks.known_indices().iter().zip(known_syndromes.iter()) {
        syndromes[idx] = val;
    }

    wwb.s_mat.fill(Elem::<F>::ZERO);

    for u in 0..horizon {
        let cells = table.stage_cells(u);

        if !checks.contains(u) {
            votes.clear();
            let mut candidate = Elem::<F>::ZERO;
            let mut balance = 0usize;

            for &(i_u32, j_u32) in cells {
                let i = i_u32 as usize;
                let j = j_u32 as usize;
                if elim.slot_of(i).is_some() {
                    continue;
                }

                let Some(s_tilde_hat) = predict_wwb_cell(table, i, j, u, t_limit, elim, wwb)?
                else {
                    continue;
                };

                let mut s_raw_hat = s_tilde_hat;
                for (a, &coeff) in elim.row_coeffs(i).iter().enumerate() {
                    if !coeff.is_zero() {
                        let er_row = elim.delta_u[a];
                        s_raw_hat = s_raw_hat.add(coeff.mul(wwb.s_mat[er_row * col_count + j]));
                    }
                }

                let (lead, lower) = table.cell_expansion(i, j);
                let mut lower_sum = Elem::<F>::ZERO;
                for &(v_u32, c) in lower {
                    lower_sum = lower_sum.add(c.mul(syndromes[v_u32 as usize]));
                }
                let numer = s_raw_hat.sub(lower_sum);
                let vote = if lead == Elem::<F>::ONE {
                    numer
                } else {
                    numer.mul(lead.inv())
                };

                votes.push(vote);
                if balance == 0 {
                    candidate = vote;
                    balance = 1;
                } else if vote == candidate {
                    balance += 1;
                } else {
                    balance -= 1;
                }
            }

            let voter_count = votes.len();
            if voter_count == 0 || balance == 0 {
                return Err(Error::DecodingFailed);
            }
            let mut matches = 0usize;
            for &v in votes.iter() {
                if v == candidate {
                    matches += 1;
                }
            }
            if matches <= voter_count - matches {
                return Err(Error::DecodingFailed);
            }
            syndromes[u] = candidate;
        }

        // Populate `s_mat[i, j]`: raw `S[i, j]` for erased rows `i in Delta_U`,
        // transformed `S_tilde[i, j]` for unmasked rows `i not in Delta_U`.
        let s_u = syndromes[u];
        for &(i_u32, j_u32) in cells {
            let i = i_u32 as usize;
            let j = j_u32 as usize;

            let (lead, lower) = table.cell_expansion(i, j);
            let mut raw = if lead == Elem::<F>::ONE {
                s_u
            } else {
                lead.mul(s_u)
            };
            for &(v_u32, c) in lower {
                raw = raw.add(c.mul(syndromes[v_u32 as usize]));
            }

            if elim.slot_of(i).is_some() {
                wwb.s_mat[i * col_count + j] = raw;
            } else {
                let mut s_tilde = raw;
                for (a, &coeff) in elim.row_coeffs(i).iter().enumerate() {
                    if !coeff.is_zero() {
                        let er_row = elim.delta_u[a];
                        s_tilde = s_tilde.sub(coeff.mul(wwb.s_mat[er_row * col_count + j]));
                    }
                }
                wwb.s_mat[i * col_count + j] = s_tilde;
            }
        }
    }

    // Extract global ascending pivot rows of `S_tilde` respecting absent column tails.
    // Reuse the active echelon basis across consecutive unmasked rows sharing `C_def(i)`.
    wwb.pivots.clear();
    wwb.echelon_piv_cols.clear();
    let mut cached_cols_valid = false;
    for i in 0..row_count {
        if elim.slot_of(i).is_some() {
            continue;
        }
        let same_cols = cached_cols_valid && cols_match(table, i, col_count, &wwb.local_cols);
        if !same_cols {
            wwb.local_cols.clear();
            for q in 0..col_count {
                if table.cell_order(i, q).is_some() {
                    wwb.local_cols.push(q);
                }
            }
            cached_cols_valid = true;
            wwb.echelon_piv_cols.clear();
        }
        let k_cols = wwb.local_cols.len();
        if k_cols == 0 {
            continue;
        }

        let local_cols = &wwb.local_cols[..k_cols];
        let row_work = &mut wwb.row_work[..k_cols];

        if !same_cols {
            // Rebuild row-echelon basis of `S_tilde[pivots, C_def(i)]` for the new column set.
            for &piv_row in &wwb.pivots {
                let src_row = s_mat_row(&wwb.s_mat, piv_row, col_count);
                gather_row(src_row, local_cols, row_work);
                let rank = wwb.echelon_piv_cols.len();
                reduce_row_against_echelon(row_work, &wwb.echelon, &wwb.echelon_piv_cols, k_cols);
                if let Some(pcol) = row_work.iter().position(|v| !v.is_zero()) {
                    let inv = row_work[pcol].inv();
                    let ech_off = rank * k_cols;
                    let ech_dst = &mut wwb.echelon[ech_off..ech_off + k_cols];
                    for (dst, &val) in ech_dst.iter_mut().zip(row_work.iter()) {
                        *dst = val.mul(inv);
                    }
                    wwb.echelon_piv_cols.push(pcol);
                }
            }
        }

        // Reduce row `i` on `C_def(i)` against the cached echelon basis.
        let src_row = s_mat_row(&wwb.s_mat, i, col_count);
        gather_row(src_row, local_cols, row_work);
        let rank = wwb.echelon_piv_cols.len();
        reduce_row_against_echelon(row_work, &wwb.echelon, &wwb.echelon_piv_cols, k_cols);

        if let Some(pcol) = row_work.iter().position(|v| !v.is_zero()) {
            if wwb.pivots.len() >= t_limit {
                return Err(Error::DecodingFailed);
            }
            let inv = row_work[pcol].inv();
            let ech_off = rank * k_cols;
            let ech_dst = &mut wwb.echelon[ech_off..ech_off + k_cols];
            for (dst, &val) in ech_dst.iter_mut().zip(row_work.iter()) {
                *dst = val.mul(inv);
            }
            wwb.echelon_piv_cols.push(pcol);
            wwb.pivots.push(i);
        }
    }

    footprint_indices.clear();
    footprint_indices.extend_from_slice(&wwb.pivots);
    Ok(())
}

/// Evaluate exact local prefix-rank tests `(R1)` and `(R2)` for unmasked cell `(i, j)`
/// at unknown stage `u`, returning:
/// - `Ok(Some(s_tilde_hat))` if both `(R1)` and `(R2)` hold,
/// - `Ok(None)` if either `(R1)` or `(R2)` fails (cell abstains),
/// - `Err(Error::DecodingFailed)` if `rank(S_tilde[I, J_i(u)]) > t_limit`.
fn predict_wwb_cell<F: FieldBuffer>(
    table: &OrderTable<F>,
    i: usize,
    j: usize,
    u: usize,
    t_limit: usize,
    elim: ErasureTransformRef<'_, F>,
    wwb: &mut WwbScratch<F>,
) -> Result<Option<Elem<F>>, Error> {
    let col_count = table.col_count();

    wwb.usable_rows.clear();
    for a in 0..i {
        if elim.slot_of(a).is_none() {
            wwb.usable_rows.push(a);
        }
    }

    wwb.local_cols.clear();
    for q in 0..col_count {
        if table.cell_order(i, q).is_some_and(|w| w < u) {
            wwb.local_cols.push(q);
        }
    }

    let m = wwb.usable_rows.len();
    let k_cols = wwb.local_cols.len();

    if m == 0 {
        let row = s_mat_row(&wwb.s_mat, i, col_count);
        for &q in &wwb.local_cols {
            if !row[q].is_zero() {
                return Ok(None);
            }
        }
        return Ok(Some(Elem::<F>::ZERO));
    }

    if k_cols == 0 {
        for &a in &wwb.usable_rows {
            if !s_mat_row(&wwb.s_mat, a, col_count)[j].is_zero() {
                return Ok(None);
            }
        }
        return Ok(Some(Elem::<F>::ZERO));
    }

    // Augmented row-echelon on `[A | b]` where `A = S_tilde[I, J_i(u)]`, `b = S_tilde[I, j]`.
    let local_cols = &wwb.local_cols[..k_cols];
    let row_work = &mut wwb.row_work[..k_cols];
    wwb.echelon_piv_cols.clear();
    for &a in &wwb.usable_rows {
        let src_row = s_mat_row(&wwb.s_mat, a, col_count);
        gather_row(src_row, local_cols, row_work);
        let mut b_val = src_row[j];

        let rank = wwb.echelon_piv_cols.len();
        for (p, &pc) in wwb.echelon_piv_cols.iter().enumerate() {
            let factor = row_work[pc];
            if factor.is_zero() {
                continue;
            }
            let ech_off = p * k_cols;
            let ech_row = &wwb.echelon[ech_off..ech_off + k_cols];
            for (w, &e) in row_work.iter_mut().zip(ech_row.iter()) {
                *w = w.sub(factor.mul(e));
            }
            b_val = b_val.sub(factor.mul(wwb.b_piv[p]));
        }

        if let Some(pcol) = row_work.iter().position(|v| !v.is_zero()) {
            if rank >= t_limit {
                return Err(Error::DecodingFailed);
            }
            let inv = row_work[pcol].inv();
            let ech_off = rank * k_cols;
            let ech_dst = &mut wwb.echelon[ech_off..ech_off + k_cols];
            for (dst, &val) in ech_dst.iter_mut().zip(row_work.iter()) {
                *dst = val.mul(inv);
            }
            wwb.b_piv[rank] = b_val.mul(inv);
            wwb.echelon_piv_cols.push(pcol);
        } else if !b_val.is_zero() {
            // Permanent Farkas certificate that `b not in colspan(A)`: `(R2)` fails.
            return Ok(None);
        }
    }

    // `(R1)` test: reduce `c = S_tilde[i, J_i(u)]` against `echelon[0..rank]`,
    // simultaneously accumulating `pred = sum_p mu_p * b_piv[p] = c * z`.
    let target_row = s_mat_row(&wwb.s_mat, i, col_count);
    gather_row(target_row, local_cols, row_work);
    let mut pred = Elem::<F>::ZERO;
    for (p, &pc) in wwb.echelon_piv_cols.iter().enumerate() {
        let factor = row_work[pc];
        if factor.is_zero() {
            continue;
        }
        let ech_off = p * k_cols;
        let ech_row = &wwb.echelon[ech_off..ech_off + k_cols];
        for (w, &e) in row_work.iter_mut().zip(ech_row.iter()) {
            *w = w.sub(factor.mul(e));
        }
        pred = pred.add(factor.mul(wwb.b_piv[p]));
    }

    if row_work.iter().any(|v| !v.is_zero()) {
        return Ok(None);
    }

    Ok(Some(pred))
}

/// Extract WWB locators for unmasked non-pivot rows `i` whose defined column prefix
/// supports full rank `t'` on the discovered pivot rows, and progressively locate roots.
///
/// Returns `true` if at least one eligible locator was emitted into `locate`.
#[allow(clippy::too_many_lines)]
pub(crate) fn locate_wwb<F: FieldBuffer>(
    table: &OrderTable<F>,
    eval: &EvaluationTable<F>,
    elim: ErasureTransformRef<'_, F>,
    wwb: &mut WwbScratch<F>,
    erasure_term_acc: &mut [Elem<F>],
    locator_terms: &mut Vec<(usize, Elem<F>)>,
    locate: &mut LocateScratch<F>,
) -> bool {
    let t_prime = wwb.pivots.len();
    debug_assert!(t_prime >= 1);

    let row_count = table.row_count();
    let col_count = table.col_count();
    let last_piv = wwb.pivots[t_prime - 1];
    let mut emitted_any = false;
    let mut next_piv = 0usize;
    let mut cached_cols_valid = false;
    let mut cached_full_rank = false;

    for i in 0..row_count {
        if next_piv < t_prime && wwb.pivots[next_piv] == i {
            next_piv += 1;
            continue;
        }
        if elim.slot_of(i).is_some() {
            continue;
        }

        // Contiguous column prefixes guarantee `C_def(max(i, last_piv))` is
        // defined on row `i` and on every discovered pivot row `pivots[0..t']`.
        // Reuse the factored pivot echelon and `trans` whenever that column set repeats.
        let max_row = i.max(last_piv);
        let same_cols = cached_cols_valid && cols_match(table, max_row, col_count, &wwb.local_cols);
        if !same_cols {
            wwb.local_cols.clear();
            for q in 0..col_count {
                if table.cell_order(max_row, q).is_some() {
                    wwb.local_cols.push(q);
                }
            }
            cached_cols_valid = true;

            let k_cols = wwb.local_cols.len();
            if k_cols < t_prime {
                cached_full_rank = false;
                continue;
            }

            // Row-reduce `S_tilde[pivots, local_cols]` tracking lower-triangular `trans`.
            let local_cols = &wwb.local_cols[..k_cols];
            let row_work = &mut wwb.row_work[..k_cols];
            wwb.echelon_piv_cols.clear();
            let mut full_rank = true;
            for a in 0..t_prime {
                let src_row = s_mat_row(&wwb.s_mat, wwb.pivots[a], col_count);
                gather_row(src_row, local_cols, row_work);
                let cur_comb = &mut wwb.cur_comb[..a];
                cur_comb.fill(Elem::<F>::ZERO);

                for (p, &pc) in wwb.echelon_piv_cols.iter().enumerate() {
                    let factor = row_work[pc];
                    if factor.is_zero() {
                        continue;
                    }
                    let ech_off = p * k_cols;
                    let ech_row = &wwb.echelon[ech_off..ech_off + k_cols];
                    for (w, &e) in row_work.iter_mut().zip(ech_row.iter()) {
                        *w = w.sub(factor.mul(e));
                    }
                    let tr_off = p * t_prime;
                    let tr_row = &wwb.trans[tr_off..=tr_off + p];
                    for (cc, &tr) in cur_comb[..=p].iter_mut().zip(tr_row.iter()) {
                        *cc = cc.add(factor.mul(tr));
                    }
                }

                let Some(pcol) = row_work.iter().position(|v| !v.is_zero()) else {
                    full_rank = false;
                    break;
                };
                let inv = row_work[pcol].inv();
                let ech_off = a * k_cols;
                let ech_dst = &mut wwb.echelon[ech_off..ech_off + k_cols];
                for (dst, &val) in ech_dst.iter_mut().zip(row_work.iter()) {
                    *dst = val.mul(inv);
                }
                let tr_off = a * t_prime;
                let tr_dst = &mut wwb.trans[tr_off..=tr_off + a];
                for (dst, &cc) in tr_dst[..a].iter_mut().zip(cur_comb.iter()) {
                    *dst = cc.neg().mul(inv);
                }
                tr_dst[a] = inv;
                wwb.echelon_piv_cols.push(pcol);
            }
            cached_full_rank = full_rank;
        }

        if !cached_full_rank {
            continue;
        }

        let k_cols = wwb.local_cols.len();
        let local_cols = &wwb.local_cols[..k_cols];
        let row_work = &mut wwb.row_work[..k_cols];
        let loc_coeffs = &mut wwb.loc_coeffs[..t_prime];

        // Express row `i` on `local_cols` in terms of `pivots[0..t']`.
        let src_row = s_mat_row(&wwb.s_mat, i, col_count);
        gather_row(src_row, local_cols, row_work);
        loc_coeffs.fill(Elem::<F>::ZERO);
        for (p, &pc) in wwb.echelon_piv_cols.iter().enumerate() {
            let factor = row_work[pc];
            if factor.is_zero() {
                continue;
            }
            let ech_off = p * k_cols;
            let ech_row = &wwb.echelon[ech_off..ech_off + k_cols];
            for (w, &e) in row_work.iter_mut().zip(ech_row.iter()) {
                *w = w.sub(factor.mul(e));
            }
            let tr_off = p * t_prime;
            let tr_row = &wwb.trans[tr_off..=tr_off + p];
            for (lc, &tr) in loc_coeffs[..=p].iter_mut().zip(tr_row.iter()) {
                *lc = lc.add(factor.mul(tr));
            }
        }

        if row_work.iter().any(|v| !v.is_zero()) {
            continue;
        }

        expand_locator_terms(
            i,
            wwb.pivots.iter().copied().zip(loc_coeffs.iter().copied()),
            elim,
            erasure_term_acc,
            locator_terms,
        );

        if emitted_any {
            locate.filter_next(eval, locator_terms);
        } else {
            locate.evaluate_first(eval, locator_terms);
            emitted_any = true;
        }

        if locate.candidates().is_empty() {
            return true;
        }
    }

    emitted_any
}

#[inline]
fn s_mat_row<F: FieldBuffer>(s_mat: &[Elem<F>], row: usize, col_count: usize) -> &[Elem<F>] {
    let off = row * col_count;
    &s_mat[off..off + col_count]
}

#[inline]
fn gather_row<F: FieldBuffer>(src_row: &[Elem<F>], local_cols: &[usize], dst: &mut [Elem<F>]) {
    for (out, &q) in dst.iter_mut().zip(local_cols.iter()) {
        *out = src_row[q];
    }
}

#[inline]
fn cols_match<F: FieldBuffer>(
    table: &OrderTable<F>,
    row: usize,
    col_count: usize,
    cached: &[usize],
) -> bool {
    let mut idx = 0usize;
    for q in 0..col_count {
        if table.cell_order(row, q).is_some() {
            if cached.get(idx) != Some(&q) {
                return false;
            }
            idx += 1;
        }
    }
    idx == cached.len()
}

#[inline]
fn reduce_row_against_echelon<F: FieldBuffer>(
    row_work: &mut [Elem<F>],
    echelon: &[Elem<F>],
    piv_cols: &[usize],
    k_cols: usize,
) {
    for (p, &pc) in piv_cols.iter().enumerate() {
        let factor = row_work[pc];
        if factor.is_zero() {
            continue;
        }
        let ech_off = p * k_cols;
        let ech_row = &echelon[ech_off..ech_off + k_cols];
        for (w, &e) in row_work.iter_mut().zip(ech_row.iter()) {
            *w = w.sub(factor.mul(e));
        }
    }
}
