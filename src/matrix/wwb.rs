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
    wwb.pivots.clear();
    for i in 0..row_count {
        if elim.slot_of(i).is_some() {
            continue;
        }
        wwb.local_cols.clear();
        for q in 0..col_count {
            if table.cell_order(i, q).is_some() {
                wwb.local_cols.push(q);
            }
        }
        let k_cols = wwb.local_cols.len();
        if k_cols == 0 {
            continue;
        }

        // Build row-echelon basis of `S_tilde[pivots, C_def(i)]`.
        wwb.echelon_piv_cols.clear();
        for &piv_row in &wwb.pivots {
            let src_off = piv_row * col_count;
            for (c, &q) in wwb.local_cols.iter().enumerate() {
                wwb.row_work[c] = wwb.s_mat[src_off + q];
            }
            let rank = wwb.echelon_piv_cols.len();
            for p in 0..rank {
                let pc = wwb.echelon_piv_cols[p];
                let factor = wwb.row_work[pc];
                if factor.is_zero() {
                    continue;
                }
                let ech_off = p * k_cols;
                for c in 0..k_cols {
                    wwb.row_work[c] = wwb.row_work[c].sub(factor.mul(wwb.echelon[ech_off + c]));
                }
            }
            if let Some(pcol) = (0..k_cols).find(|&c| !wwb.row_work[c].is_zero()) {
                let inv = wwb.row_work[pcol].inv();
                let ech_off = rank * k_cols;
                for c in 0..k_cols {
                    wwb.echelon[ech_off + c] = wwb.row_work[c].mul(inv);
                }
                wwb.echelon_piv_cols.push(pcol);
            }
        }

        // Reduce row `i` on `C_def(i)` against the echelon basis.
        let src_off = i * col_count;
        for (c, &q) in wwb.local_cols.iter().enumerate() {
            wwb.row_work[c] = wwb.s_mat[src_off + q];
        }
        let rank = wwb.echelon_piv_cols.len();
        for p in 0..rank {
            let pc = wwb.echelon_piv_cols[p];
            let factor = wwb.row_work[pc];
            if factor.is_zero() {
                continue;
            }
            let ech_off = p * k_cols;
            for c in 0..k_cols {
                wwb.row_work[c] = wwb.row_work[c].sub(factor.mul(wwb.echelon[ech_off + c]));
            }
        }

        let independent = (0..k_cols).any(|c| !wwb.row_work[c].is_zero());
        if independent {
            if wwb.pivots.len() >= t_limit {
                return Err(Error::DecodingFailed);
            }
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
        let row_off = i * col_count;
        for &q in &wwb.local_cols {
            if !wwb.s_mat[row_off + q].is_zero() {
                return Ok(None);
            }
        }
        return Ok(Some(Elem::<F>::ZERO));
    }

    if k_cols == 0 {
        for &a in &wwb.usable_rows {
            if !wwb.s_mat[a * col_count + j].is_zero() {
                return Ok(None);
            }
        }
        return Ok(Some(Elem::<F>::ZERO));
    }

    // Augmented row-echelon on `[A | b]` where `A = S_tilde[I, J_i(u)]`, `b = S_tilde[I, j]`.
    wwb.echelon_piv_cols.clear();
    for &a in &wwb.usable_rows {
        let row_off = a * col_count;
        for (c, &q) in wwb.local_cols.iter().enumerate() {
            wwb.row_work[c] = wwb.s_mat[row_off + q];
        }
        let mut b_val = wwb.s_mat[row_off + j];

        let rank = wwb.echelon_piv_cols.len();
        for p in 0..rank {
            let pc = wwb.echelon_piv_cols[p];
            let factor = wwb.row_work[pc];
            if factor.is_zero() {
                continue;
            }
            let ech_off = p * k_cols;
            for c in 0..k_cols {
                wwb.row_work[c] = wwb.row_work[c].sub(factor.mul(wwb.echelon[ech_off + c]));
            }
            b_val = b_val.sub(factor.mul(wwb.b_piv[p]));
        }

        if let Some(pcol) = (0..k_cols).find(|&c| !wwb.row_work[c].is_zero()) {
            if rank >= t_limit {
                return Err(Error::DecodingFailed);
            }
            let inv = wwb.row_work[pcol].inv();
            let ech_off = rank * k_cols;
            for c in 0..k_cols {
                wwb.echelon[ech_off + c] = wwb.row_work[c].mul(inv);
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
    let row_off = i * col_count;
    for (c, &q) in wwb.local_cols.iter().enumerate() {
        wwb.row_work[c] = wwb.s_mat[row_off + q];
    }
    let rank = wwb.echelon_piv_cols.len();
    let mut pred = Elem::<F>::ZERO;
    for p in 0..rank {
        let pc = wwb.echelon_piv_cols[p];
        let factor = wwb.row_work[pc];
        if factor.is_zero() {
            continue;
        }
        let ech_off = p * k_cols;
        for c in 0..k_cols {
            wwb.row_work[c] = wwb.row_work[c].sub(factor.mul(wwb.echelon[ech_off + c]));
        }
        pred = pred.add(factor.mul(wwb.b_piv[p]));
    }

    if wwb.row_work[..k_cols].iter().any(|v| !v.is_zero()) {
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

    for i in 0..row_count {
        if elim.slot_of(i).is_some() || wwb.pivots.binary_search(&i).is_ok() {
            continue;
        }

        // Contiguous column prefixes guarantee `C_def(max(i, last_piv))` is
        // defined on row `i` and on every discovered pivot row `pivots[0..t']`.
        let max_row = i.max(last_piv);
        wwb.local_cols.clear();
        for q in 0..col_count {
            if table.cell_order(max_row, q).is_some() {
                wwb.local_cols.push(q);
            }
        }
        let k_cols = wwb.local_cols.len();
        if k_cols < t_prime {
            continue;
        }

        // Row-reduce `S_tilde[pivots, local_cols]` tracking lower-triangular `trans`.
        wwb.echelon_piv_cols.clear();
        let mut full_rank = true;
        for a in 0..t_prime {
            let piv_row = wwb.pivots[a];
            let src_off = piv_row * col_count;
            for (c, &q) in wwb.local_cols.iter().enumerate() {
                wwb.row_work[c] = wwb.s_mat[src_off + q];
            }
            wwb.cur_comb[..a].fill(Elem::<F>::ZERO);

            for p in 0..a {
                let pc = wwb.echelon_piv_cols[p];
                let factor = wwb.row_work[pc];
                if factor.is_zero() {
                    continue;
                }
                let ech_off = p * k_cols;
                for c in 0..k_cols {
                    wwb.row_work[c] = wwb.row_work[c].sub(factor.mul(wwb.echelon[ech_off + c]));
                }
                let tr_off = p * t_prime;
                for idx in 0..=p {
                    wwb.cur_comb[idx] = wwb.cur_comb[idx].add(factor.mul(wwb.trans[tr_off + idx]));
                }
            }

            let Some(pcol) = (0..k_cols).find(|&c| !wwb.row_work[c].is_zero()) else {
                full_rank = false;
                break;
            };
            let inv = wwb.row_work[pcol].inv();
            let ech_off = a * k_cols;
            for c in 0..k_cols {
                wwb.echelon[ech_off + c] = wwb.row_work[c].mul(inv);
            }
            let tr_off = a * t_prime;
            for idx in 0..a {
                wwb.trans[tr_off + idx] = wwb.cur_comb[idx].neg().mul(inv);
            }
            wwb.trans[tr_off + a] = inv;
            wwb.echelon_piv_cols.push(pcol);
        }

        if !full_rank {
            continue;
        }

        // Express row `i` on `local_cols` in terms of `pivots[0..t']`.
        let src_off = i * col_count;
        for (c, &q) in wwb.local_cols.iter().enumerate() {
            wwb.row_work[c] = wwb.s_mat[src_off + q];
        }
        wwb.loc_coeffs[..t_prime].fill(Elem::<F>::ZERO);
        for p in 0..t_prime {
            let pc = wwb.echelon_piv_cols[p];
            let factor = wwb.row_work[pc];
            if factor.is_zero() {
                continue;
            }
            let ech_off = p * k_cols;
            for c in 0..k_cols {
                wwb.row_work[c] = wwb.row_work[c].sub(factor.mul(wwb.echelon[ech_off + c]));
            }
            let tr_off = p * t_prime;
            for idx in 0..=p {
                wwb.loc_coeffs[idx] = wwb.loc_coeffs[idx].add(factor.mul(wwb.trans[tr_off + idx]));
            }
        }

        if (0..k_cols).any(|c| !wwb.row_work[c].is_zero()) {
            continue;
        }

        expand_locator_terms(
            i,
            (0..t_prime).map(|a| (wwb.pivots[a], wwb.loc_coeffs[a])),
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
