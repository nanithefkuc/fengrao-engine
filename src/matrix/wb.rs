//! [`OrderKind::WellBehaving`](order_domain::bounds::OrderKind::WellBehaving)
//! incremental Schur-complement LU syndrome completion and lazy locator extraction (`C3`).

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::locate::LocateScratch;
use crate::matrix::workspace::{ErasureTransformRef, NO_PIVOT, WbScratch};

/// Complete all syndromes in `0..table.syndrome_horizon()` for a
/// [`OrderKind::WellBehaving`](order_domain::bounds::OrderKind::WellBehaving)
/// table via $O(N_{\text{pairs}} \cdot t)$ incremental Schur-complement LU.
///
/// Enforces unit-lower normalization (`alpha[p_k, k] = 1`, `u_t[q_k, k] = d_k`,
/// `pivot_inv[k] = d_k^{-1}`) and column-pivot-first handling of out-of-order
/// pivot intersections `(p_a, q_b)` with `p_a > p_b`.
#[allow(clippy::too_many_lines)]
pub(crate) fn complete_wb<F: FieldBuffer>(
    table: &OrderTable<F>,
    checks: &CheckMask,
    known_syndromes: &[Elem<F>],
    t_limit: usize,
    elim: ErasureTransformRef<'_, F>,
    syndromes: &mut [Elem<F>],
    footprint_indices: &mut Vec<usize>,
    votes: &mut Vec<Elem<F>>,
    wb: &mut WbScratch<F>,
) -> Result<(), Error> {
    let horizon = table.syndrome_horizon();
    let col_count = table.col_count();

    syndromes.fill(Elem::<F>::ZERO);
    for (&idx, &val) in checks.known_indices().iter().zip(known_syndromes.iter()) {
        syndromes[idx] = val;
    }

    wb.alpha_bytes.fill(0);
    wb.u_t_bytes.fill(0);
    wb.pivot_of_row.fill(NO_PIVOT);
    wb.pivot_of_col.fill(NO_PIVOT);
    wb.pivot_rows.clear();
    wb.pivot_cols.clear();
    wb.pivot_inv.clear();
    if elim.is_active() {
        let used = elim.delta_u.len() * col_count;
        wb.erased_s_raw[..used].fill(Elem::<F>::ZERO);
    }

    for u in 0..horizon {
        let cells = table.stage_cells(u);

        if !checks.contains(u) {
            let r = wb.pivot_rows.len();
            votes.clear();
            let mut candidate = Elem::<F>::ZERO;
            let mut balance = 0usize;

            for &(i_u32, j_u32) in cells {
                let i = i_u32 as usize;
                let j = j_u32 as usize;
                if elim.slot_of(i).is_some() {
                    continue;
                }
                if wb.pivot_of_row[i] != NO_PIVOT || wb.pivot_of_col[j] != NO_PIVOT {
                    continue;
                }

                let mut s_raw_hat = wb.dot(i, j, r);
                for (a, &coeff) in elim.row_coeffs(i).iter().enumerate() {
                    if !coeff.is_zero() {
                        s_raw_hat = s_raw_hat.add(coeff.mul(wb.erased_s_raw[a * col_count + j]));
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

        // Finalize every cell `(i, j)` in stage `u`.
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

            if let Some(slot) = elim.slot_of(i) {
                wb.erased_s_raw[slot * col_count + j] = raw;
                continue;
            }

            let mut s_tilde = raw;
            for (a, &coeff) in elim.row_coeffs(i).iter().enumerate() {
                if !coeff.is_zero() {
                    s_tilde = s_tilde.sub(coeff.mul(wb.erased_s_raw[a * col_count + j]));
                }
            }

            let r_cur = wb.pivot_rows.len();
            let r_ij = s_tilde.sub(wb.dot(i, j, r_cur));

            // Column-pivot-first guard (`C3`): when a pivot row `i = p_a` meets an
            // earlier column pivot `j = q_b` (`p_a > p_b`), write `alpha[p_a, b]`
            // and leave `u_t[q_b, a] == 0` so `alpha[P_sorted, pi]` stays unit lower.
            if wb.pivot_of_col[j] != NO_PIVOT {
                let b = wb.pivot_of_col[j] as usize;
                wb.set_alpha(i, b, r_ij.mul(wb.pivot_inv[b]));
            } else if wb.pivot_of_row[i] != NO_PIVOT {
                let a = wb.pivot_of_row[i] as usize;
                wb.set_u_t(j, a, r_ij);
            } else if !r_ij.is_zero() {
                if r_cur >= t_limit {
                    return Err(Error::DecodingFailed);
                }
                wb.pivot_of_row[i] = r_cur as u32;
                wb.pivot_of_col[j] = r_cur as u32;
                wb.pivot_rows.push(i);
                wb.pivot_cols.push(j);
                wb.pivot_inv.push(r_ij.inv());
                wb.set_alpha(i, r_cur, Elem::<F>::ONE);
                wb.set_u_t(j, r_cur, r_ij);
            }
        }
    }

    footprint_indices.clear();
    footprint_indices.extend_from_slice(&wb.pivot_rows);
    footprint_indices.sort_unstable();
    Ok(())
}

/// Extract lazy WB locators for all eligible non-pivot unmasked rows `i`
/// (enforcing the absent-cell guard `cell_order(i, q_k).is_some()` for every
/// discovered pivot column `q_k`) and progressively locate common roots.
///
/// Returns `true` if at least one eligible locator was emitted into `locate`.
pub(crate) fn locate_wb<F: FieldBuffer>(
    table: &OrderTable<F>,
    eval: &EvaluationTable<F>,
    elim: ErasureTransformRef<'_, F>,
    wb: &mut WbScratch<F>,
    erasure_term_acc: &mut [Elem<F>],
    locator_terms: &mut Vec<(usize, Elem<F>)>,
    locate: &mut LocateScratch<F>,
) -> bool {
    let t_prime = wb.pivot_rows.len();
    debug_assert!(t_prime >= 1);

    wb.sorted_perm.clear();
    for k in 0..t_prime {
        wb.sorted_perm.push(k);
    }
    wb.sorted_perm.sort_unstable_by_key(|&k| wb.pivot_rows[k]);

    let row_count = table.row_count();
    let mut emitted_any = false;

    for i in 0..row_count {
        if elim.slot_of(i).is_some() || wb.pivot_of_row[i] != NO_PIVOT {
            continue;
        }
        // Mandatory absent-cell locator guard (`C3`, Carbon F2): row `i` is only
        // eligible if every discovered pivot column is defined at row `i`.
        let mut all_defined = true;
        for &q_k in &wb.pivot_cols {
            if table.cell_order(i, q_k).is_none() {
                all_defined = false;
                break;
            }
        }
        if !all_defined {
            continue;
        }

        // Solve `c * L = alpha[i, pi]` where `L[s, m] = alpha[p_{pi[s]}, pi[m]]`
        // is unit lower-triangular (`s >= m`), via backward substitution.
        for m in (0..t_prime).rev() {
            let pi_m = wb.sorted_perm[m];
            let mut acc = wb.get_alpha(i, pi_m);
            for s in (m + 1)..t_prime {
                let c_s = wb.loc_coeffs[s];
                if !c_s.is_zero() {
                    let p_s = wb.pivot_rows[wb.sorted_perm[s]];
                    acc = acc.sub(c_s.mul(wb.get_alpha(p_s, pi_m)));
                }
            }
            wb.loc_coeffs[m] = acc;
        }

        expand_locator_terms(
            i,
            (0..t_prime).map(|m| (wb.pivot_rows[wb.sorted_perm[m]], wb.loc_coeffs[m])),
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

/// Expand `f_i = phi_tilde_i - sum_{(p, c)} c * phi_tilde_p` into raw basis terms
/// `(basis_idx, coeff)` with zero heap allocation.
pub(crate) fn expand_locator_terms<F: FieldBuffer>(
    row_i: usize,
    pivot_terms: impl Iterator<Item = (usize, Elem<F>)>,
    elim: ErasureTransformRef<'_, F>,
    erasure_term_acc: &mut [Elem<F>],
    out_terms: &mut Vec<(usize, Elem<F>)>,
) {
    out_terms.clear();
    out_terms.push((row_i, Elem::<F>::ONE));

    let r_u = elim.delta_u.len();
    if r_u > 0 {
        erasure_term_acc[..r_u].fill(Elem::<F>::ZERO);
        for (a, &c_ia) in elim.row_coeffs(row_i).iter().enumerate() {
            erasure_term_acc[a] = c_ia.neg();
        }
    }

    for (piv_row, c_m) in pivot_terms {
        if c_m.is_zero() {
            continue;
        }
        out_terms.push((piv_row, c_m.neg()));
        if r_u > 0 {
            for (a, &c_pa) in elim.row_coeffs(piv_row).iter().enumerate() {
                if !c_pa.is_zero() {
                    erasure_term_acc[a] = erasure_term_acc[a].add(c_m.mul(c_pa));
                }
            }
        }
    }

    if r_u > 0 {
        for (a, &acc) in erasure_term_acc[..r_u].iter().enumerate() {
            if !acc.is_zero() {
                out_terms.push((elim.delta_u[a], acc));
            }
        }
    }
}
