//! Unified quotient-relative $R$-dimensional affine Sakata BMS, majority voting,
//! erasure seeding, and post-horizon recurrence (`C6-A`, `C10`).

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use order_domain::eval::EvaluationTable;
use order_domain::quotient::{AffineQuotient, MonomialGrid, Reduction};
use poly_ring::poly::{MultiIndex, Term};

use super::validate::{Stage, StagePlan};
use super::workspace::{BitSet, CompleterWorkspace, PolyArena, WitnessArena};
use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::all_syndromes_zero;

/// Evaluate `s(NF_I(x^alpha))` from a precomputed quotient [`Reduction`] and
/// the finalized prefix of `s_grid`.
#[inline]
pub(crate) fn eval_reduction<F: FieldBuffer>(
    reduction: Reduction<'_, F>,
    s_grid: &[Elem<F>],
) -> Elem<F> {
    match reduction {
        Reduction::Monomial(idx, coeff) => coeff.mul(s_grid[idx as usize]),
        Reduction::LinearCombination(terms) => {
            let mut acc = Elem::<F>::ZERO;
            for &(idx, coeff) in terms {
                acc = acc.add(coeff.mul(s_grid[idx as usize]));
            }
            acc
        }
    }
}

/// Fast path for zero-error completion (`all_syndromes_zero` with `rho == 0`,
/// or `d_FR <= 2` zero-radius semantics).
pub(crate) fn complete_zero_error<F: FieldBuffer, const R: usize>(
    known_syndromes: &[Elem<F>],
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<(), Error> {
    if !all_syndromes_zero(known_syndromes) {
        return Err(Error::DecodingFailed);
    }
    ws.acc_clear();
    ws.s_grid.fill(Elem::<F>::ZERO);
    ws.footprint_indices.clear();
    ws.delta_tot.clear();
    ws.delta_tot_count = 0;
    ws.delta_err.clear();
    ws.delta_err_count = 0;
    ws.f_cur.clear();
    ws.f_cur.push_term(0, Elem::<F>::ONE);
    ws.f_cur.finish_poly(0);
    ws.g_cur.clear();
    Ok(())
}

/// Initialize BMS state for zero erasures (`Delta_tot = empty`, `F = { 1 }`).
pub(crate) fn seed_empty_state<F: FieldBuffer, const R: usize>(ws: &mut CompleterWorkspace<F, R>) {
    ws.acc_clear();
    ws.seen_corners.clear();
    ws.s_grid.fill(Elem::<F>::ZERO);
    ws.delta_tot.clear();
    ws.delta_tot_count = 0;
    ws.delta_err.clear();
    ws.delta_err_count = 0;
    ws.f_cur.clear();
    ws.f_cur.push_term(0, Elem::<F>::ONE);
    ws.f_cur.finish_poly(0);
    ws.g_cur.clear();
}

/// Initialize BMS state from a full-rank erasure echelon sweep (`rho >= 1`).
///
/// Requires `erasure.rank() == erased.len() == rho`. Populates `Delta_tot = Delta_U`
/// inside `grid` and constructs monic interior erasure locators for every minimal
/// corner `sigma in min_<=(grid \ Delta_U)`.
pub(crate) fn seed_erasure_state<F: FieldBuffer, const R: usize>(
    plan: &StagePlan<R>,
    eval: &EvaluationTable<F>,
    erased: &[usize],
    erasure: &mut ErasureScratch<F>,
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<(), Error> {
    let rho = erased.len();
    debug_assert_eq!(erasure.rank(), rho);

    ws.acc_clear();
    ws.seen_corners.clear();
    ws.s_grid.fill(Elem::<F>::ZERO);
    ws.delta_tot.clear();
    ws.delta_tot_count = rho;
    ws.delta_err.clear();
    ws.delta_err_count = 0;
    ws.f_cur.clear();
    ws.g_cur.clear();

    for &p in erasure.pivot_rows() {
        ws.delta_tot.insert(p);
    }

    // Defensive downward-closure check on `Delta_U`.
    for &p in erasure.pivot_rows() {
        for &pred_u32 in &plan.pred[p] {
            if pred_u32 != u32::MAX && !ws.delta_tot.contains(pred_u32 as usize) {
                return Err(Error::DecodingFailed);
            }
        }
    }

    find_minimal_interior_corners(
        plan,
        &ws.delta_tot,
        ws.delta_tot_count,
        &mut ws.seen_corners,
        &mut ws.cand_corners,
    )?;

    let poly_cap = ws.f_cur.capacity_polys();
    let max_head = ws.poly_acc.len();
    if ws.cand_corners.len() > poly_cap {
        return Err(Error::DecodingFailed);
    }

    ws.footprint_indices.clear();
    ws.footprint_indices.extend_from_slice(erasure.pivot_rows());

    for corner_i in 0..ws.cand_corners.len() {
        let sigma_idx = ws.cand_corners[corner_i];
        if sigma_idx >= max_head {
            return Err(Error::DecodingFailed);
        }
        let Some(comb) = erasure.express_dependent(eval, sigma_idx, erased) else {
            return Err(Error::DecodingFailed);
        };
        // `footprint_indices` holds `erasure.pivot_rows()` in strictly ascending order;
        // any nonzero weight must satisfy `p < sigma_idx`.
        for (&p, &c) in ws.footprint_indices.iter().zip(comb.iter()) {
            if !c.is_zero() {
                if p >= sigma_idx {
                    return Err(Error::DecodingFailed);
                }
                ws.f_cur.push_term(p as u32, c.neg());
            }
        }
        ws.f_cur.push_term(sigma_idx as u32, Elem::<F>::ONE);
        ws.f_cur.finish_poly(sigma_idx);
    }

    Ok(())
}

/// Run quotient-relative Sakata BMS + majority voting over `plan.bms_stages`,
/// optionally completing any remaining `plan.post_grid_indices` via frozen-`F`
/// recurrence (`complete_post_grid == true` for `Completer` / `synthesize_into`).
pub(crate) fn run_bms<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    plan: &StagePlan<R>,
    known_syndromes: &[Elem<F>],
    rho: usize,
    t_max: usize,
    complete_post_grid: bool,
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<(), Error> {
    let grid = quotient.grid();

    for &stage in &plan.bms_stages {
        let (u_exp, s_u) = match stage {
            Stage::Interior(u_idx) => {
                let slot = plan.check_slot[u_idx];
                let val = if slot == u32::MAX {
                    majority_vote_interior(quotient, u_idx, ws)?
                } else {
                    known_syndromes[slot as usize]
                };
                ws.s_grid[u_idx] = val;
                (*grid.monomial(u_idx), val)
            }
            Stage::Exterior(u_exp) => {
                let Some(red) = quotient.try_reduce_exponent(&u_exp) else {
                    return Err(Error::DecodingFailed);
                };
                let val = eval_reduction(red, &ws.s_grid);
                (u_exp, val)
            }
        };

        let (any_case_a, any_case_b) = evaluate_discrepancies(quotient, &u_exp, s_u, ws);
        if !any_case_a && !any_case_b {
            continue;
        }

        if any_case_b {
            apply_case_b(quotient, plan, &u_exp, s_u, rho, t_max, ws)?;
        } else {
            apply_case_a_only(quotient, ws)?;
        }
    }

    if complete_post_grid {
        complete_post_horizon(quotient, plan, known_syndromes, ws)?;
    }

    ws.delta_tot.collect_indices_into(&mut ws.footprint_indices);
    Ok(())
}

/// Materialize the synthesized minimal interior locator basis `F` into `ws.basis_*`.
pub(crate) fn materialize_basis<F: FieldBuffer, const R: usize>(
    grid: &MonomialGrid<R>,
    ws: &mut CompleterWorkspace<F, R>,
) {
    ws.basis_lms.clear();
    ws.basis_offsets.clear();
    ws.basis_offsets.push(0);
    ws.basis_terms.clear();

    for f_idx in 0..ws.f_cur.len() {
        let head = ws.f_cur.head(f_idx);
        ws.basis_lms.push(*grid.monomial(head));
        for &(t_u32, coeff) in ws.f_cur.terms_of(f_idx) {
            ws.basis_terms.push(Term {
                exponents: *grid.monomial(t_u32 as usize),
                coefficient: coeff,
            });
        }
        ws.basis_offsets.push(ws.basis_terms.len());
    }
}

/// Compute `min_<=(grid \ delta_tot)` in strictly ascending `grid.order()`.
fn find_minimal_interior_corners<const R: usize>(
    plan: &StagePlan<R>,
    delta_tot: &BitSet,
    delta_tot_count: usize,
    seen_corners: &mut BitSet,
    out_corners: &mut Vec<usize>,
) -> Result<(), Error> {
    out_corners.clear();
    if delta_tot_count == 0 {
        out_corners.push(0);
        return Ok(());
    }

    seen_corners.clear();
    let max_out = out_corners.capacity();
    for (word_idx, &word) in delta_tot.words().iter().enumerate() {
        let mut bits = word;
        let base = word_idx << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let alpha = base + tz;
            bits &= bits - 1;

            for axis in 0..R {
                let s_u32 = plan.succ[alpha][axis];
                if s_u32 == u32::MAX {
                    continue;
                }
                let s_idx = s_u32 as usize;
                if delta_tot.contains(s_idx) || seen_corners.contains(s_idx) {
                    continue;
                }
                seen_corners.insert(s_idx);

                let mut minimal = true;
                for &p_u32 in &plan.pred[s_idx] {
                    if p_u32 != u32::MAX && !delta_tot.contains(p_u32 as usize) {
                        minimal = false;
                        break;
                    }
                }
                if minimal {
                    if out_corners.len() >= max_out {
                        seen_corners.clear();
                        return Err(Error::DecodingFailed);
                    }
                    out_corners.push(s_idx);
                }
            }
        }
    }
    seen_corners.clear();
    out_corners.sort_unstable();
    Ok(())
}

/// Predict unknown interior syndrome `s_grid[u_idx]` by Feng–Rao strict majority
/// voting over all eligible anti-diagonal pairs `(alpha, beta)` (`alpha not in Delta_tot`,
/// `beta not in Delta_err`).
fn majority_vote_interior<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    u_idx: usize,
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<Elem<F>, Error> {
    let grid = quotient.grid();
    let f_len = ws.f_cur.len();
    if f_len == 0 {
        return Err(Error::DecodingFailed);
    }

    ws.f_votes[..f_len].fill(0);
    let mut total_eligible = 0usize;

    for &(alpha_u32, beta_u32) in grid.anti_diagonal_pairs(u_idx) {
        let alpha_idx = alpha_u32 as usize;
        let beta_idx = beta_u32 as usize;
        if ws.delta_tot.contains(alpha_idx) || ws.delta_err.contains(beta_idx) {
            continue;
        }
        let alpha_mon = grid.monomial(alpha_idx);
        let mut chosen = None;
        for f_idx in 0..f_len {
            let sigma_mon = grid.monomial(ws.f_cur.head(f_idx));
            if divides(sigma_mon, alpha_mon) {
                chosen = Some(f_idx);
                break;
            }
        }
        let Some(f_idx) = chosen else {
            return Err(Error::DecodingFailed);
        };
        ws.f_votes[f_idx] += 1;
        total_eligible += 1;
    }

    if total_eligible == 0 {
        return Err(Error::DecodingFailed);
    }

    let u_mon = grid.monomial(u_idx);
    for f_idx in 0..f_len {
        if ws.f_votes[f_idx] == 0 {
            continue;
        }
        let sigma_idx = ws.f_cur.head(f_idx);
        let Some(gamma) = u_mon.checked_sub(grid.monomial(sigma_idx)) else {
            return Err(Error::DecodingFailed);
        };
        let Some(gamma_idx) = grid.index_of(&gamma) else {
            return Err(Error::DecodingFailed);
        };
        let mut d0 = Elem::<F>::ZERO;
        for &(t_u32, coeff) in ws.f_cur.terms_of(f_idx) {
            let t_idx = t_u32 as usize;
            if t_idx == sigma_idx {
                continue;
            }
            let syn = eval_reduction(quotient.multiply_basis(t_idx, gamma_idx), &ws.s_grid);
            d0 = d0.add(coeff.mul(syn));
        }
        ws.pred_val[f_idx] = d0.neg();
    }

    // Weighted Boyer–Moore candidate selection + exact strict-majority verification.
    let mut cand = Elem::<F>::ZERO;
    let mut bal = 0usize;
    for f_idx in 0..f_len {
        let w = ws.f_votes[f_idx];
        if w == 0 {
            continue;
        }
        let val = ws.pred_val[f_idx];
        if bal == 0 {
            cand = val;
            bal = w;
        } else if val == cand {
            bal += w;
        } else if w > bal {
            cand = val;
            bal = w - bal;
        } else {
            bal -= w;
        }
    }

    let mut cand_votes = 0usize;
    for f_idx in 0..f_len {
        if ws.f_votes[f_idx] > 0 && ws.pred_val[f_idx] == cand {
            cand_votes += ws.f_votes[f_idx];
        }
    }

    if cand_votes.saturating_mul(2) <= total_eligible {
        return Err(Error::DecodingFailed);
    }
    Ok(cand)
}

/// Evaluate discrepancies of all current locators in `ws.f_cur` at stage `u_exp`.
fn evaluate_discrepancies<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    u_exp: &MultiIndex<R>,
    s_u: Elem<F>,
    ws: &mut CompleterWorkspace<F, R>,
) -> (bool, bool) {
    let grid = quotient.grid();
    let f_len = ws.f_cur.len();
    let mut any_case_a = false;
    let mut any_case_b = false;

    for f_idx in 0..f_len {
        let sigma_idx = ws.f_cur.head(f_idx);
        let beta_opt = u_exp
            .checked_sub(grid.monomial(sigma_idx))
            .and_then(|b| grid.index_of(&b));

        let Some(beta_idx) = beta_opt else {
            ws.discrep_beta[f_idx] = u32::MAX;
            ws.discrep_val[f_idx] = Elem::<F>::ZERO;
            continue;
        };

        let mut d = Elem::<F>::ZERO;
        for &(t_u32, coeff) in ws.f_cur.terms_of(f_idx) {
            let t_idx = t_u32 as usize;
            let syn = if t_idx == sigma_idx {
                s_u
            } else {
                eval_reduction(quotient.multiply_basis(t_idx, beta_idx), &ws.s_grid)
            };
            d = d.add(coeff.mul(syn));
        }

        ws.discrep_beta[f_idx] = beta_idx as u32;
        ws.discrep_val[f_idx] = d;
        if !d.is_zero() {
            if ws.delta_err.contains(beta_idx) {
                any_case_a = true;
            } else {
                any_case_b = true;
            }
        }
    }

    (any_case_a, any_case_b)
}

/// Update `F` in place (via double-buffered `f_next`) when only Case A failures occur.
fn apply_case_a_only<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<(), Error> {
    let grid = quotient.grid();
    let f_len = ws.f_cur.len();
    ws.f_next.clear();

    for f_idx in 0..f_len {
        let d = ws.discrep_val[f_idx];
        if d.is_zero() {
            ws.f_next.copy_poly_from(&ws.f_cur, f_idx);
            continue;
        }
        let sigma_idx = ws.f_cur.head(f_idx);
        let beta_idx = ws.discrep_beta[f_idx] as usize;
        let Some((w_idx, eps_idx)) = find_witness(grid, &ws.g_cur, beta_idx) else {
            return Err(Error::DecodingFailed);
        };
        let scale = d.mul(ws.g_cur.discrep_inv(w_idx)).neg();

        if let Err(err) = load_poly_into_acc(ws, f_idx) {
            ws.acc_clear();
            return Err(err);
        }
        if let Err(err) = add_shifted_witness_to_acc(quotient, ws, w_idx, eps_idx, scale) {
            ws.acc_clear();
            return Err(err);
        }
        ws.acc_finish_into_f_next(sigma_idx)?;
    }

    core::mem::swap(&mut ws.f_cur, &mut ws.f_next);
    Ok(())
}

/// Dual-footprint Case B update (`C10`) with simultaneous overlapping failure downsets
/// and modulo-$I$ shifted-tail reduction (`C6-A`).
#[allow(clippy::too_many_lines)]
fn apply_case_b<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    plan: &StagePlan<R>,
    u_exp: &MultiIndex<R>,
    s_u: Elem<F>,
    rho: usize,
    t_max: usize,
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<(), Error> {
    let grid = quotient.grid();
    let f_len = ws.f_cur.len();

    // B1: Build `Delta_err_new` and `B = Delta_err_new \ Delta_err_old`.
    ws.delta_err_next.copy_from(&ws.delta_err);
    let mut delta_err_next_count = ws.delta_err_count;
    ws.new_b_indices.clear();

    for f_idx in 0..f_len {
        if ws.discrep_val[f_idx].is_zero() {
            continue;
        }
        let beta_u32 = ws.discrep_beta[f_idx];
        if beta_u32 == u32::MAX {
            continue;
        }
        let beta_idx = beta_u32 as usize;
        if ws.delta_err.contains(beta_idx) {
            continue;
        }
        // Anti-diagonal first components enumerate `{ gamma <= mon(beta_idx) }` in `O(nu)`.
        for &(g_u32, _) in grid.anti_diagonal_pairs(beta_idx) {
            let g_idx = g_u32 as usize;
            if !ws.delta_err_next.contains(g_idx) {
                ws.delta_err_next.insert(g_idx);
                delta_err_next_count += 1;
                if delta_err_next_count > t_max {
                    return Err(Error::DecodingFailed);
                }
                ws.new_b_indices.push(g_idx);
            }
        }
    }

    // B2: Build `Delta_tot_new = Delta_tot_old U { u - b : b in B }` inside `grid`.
    ws.delta_tot_next.copy_from(&ws.delta_tot);
    let mut delta_tot_next_count = ws.delta_tot_count;

    for i in 0..ws.new_b_indices.len() {
        let b_idx = ws.new_b_indices[i];
        let Some(a_exp) = u_exp.checked_sub(grid.monomial(b_idx)) else {
            return Err(Error::DecodingFailed);
        };
        let Some(a_idx) = grid.index_of(&a_exp) else {
            return Err(Error::DecodingFailed);
        };
        if ws.delta_tot_next.contains(a_idx) {
            return Err(Error::DecodingFailed);
        }
        ws.delta_tot_next.insert(a_idx);
        delta_tot_next_count += 1;
    }

    if delta_tot_next_count != rho + delta_err_next_count {
        return Err(Error::DecodingFailed);
    }

    // Verify downward closure of every newly inserted `Delta_tot_next` element
    // (guaranteed on in-radius inputs; rejects corrupted out-of-radius states).
    for i in 0..ws.new_b_indices.len() {
        let b_idx = ws.new_b_indices[i];
        let Some(a_exp) = u_exp.checked_sub(grid.monomial(b_idx)) else {
            return Err(Error::DecodingFailed);
        };
        let Some(a_idx) = grid.index_of(&a_exp) else {
            return Err(Error::DecodingFailed);
        };
        for &p_u32 in &plan.pred[a_idx] {
            if p_u32 != u32::MAX && !ws.delta_tot_next.contains(p_u32 as usize) {
                return Err(Error::DecodingFailed);
            }
        }
    }

    // B3: Compute new minimal interior corners `min_<=(grid \ Delta_tot_next)`.
    find_minimal_interior_corners(
        plan,
        &ws.delta_tot_next,
        delta_tot_next_count,
        &mut ws.seen_corners,
        &mut ws.cand_corners,
    )?;

    if ws.cand_corners.len() > ws.f_next.capacity_polys() {
        return Err(Error::DecodingFailed);
    }

    // B4: Promote and cancel every new interior minimal locator into `ws.f_next`.
    ws.f_next.clear();
    let max_head = ws.poly_acc.len();
    for corner_i in 0..ws.cand_corners.len() {
        let sigma_new_idx = ws.cand_corners[corner_i];
        if sigma_new_idx >= max_head {
            return Err(Error::DecodingFailed);
        }

        // Check if `sigma_new_idx` was already a corner in `F_old`.
        if let Some(old_i) = find_head_in_arena(&ws.f_cur, sigma_new_idx) {
            let d = ws.discrep_val[old_i];
            if d.is_zero() {
                ws.f_next.copy_poly_from(&ws.f_cur, old_i);
            } else {
                let beta_u32 = ws.discrep_beta[old_i];
                if beta_u32 == u32::MAX {
                    return Err(Error::DecodingFailed);
                }
                let beta_idx = beta_u32 as usize;
                let Some((w_idx, eps_idx)) = find_witness(grid, &ws.g_cur, beta_idx) else {
                    return Err(Error::DecodingFailed);
                };
                let scale = d.mul(ws.g_cur.discrep_inv(w_idx)).neg();
                if let Err(err) = load_poly_into_acc(ws, old_i) {
                    ws.acc_clear();
                    return Err(err);
                }
                if let Err(err) = add_shifted_witness_to_acc(quotient, ws, w_idx, eps_idx, scale) {
                    ws.acc_clear();
                    return Err(err);
                }
                ws.acc_finish_into_f_next(sigma_new_idx)?;
            }
            continue;
        }

        // Promote from the first old interior corner `sigma_old <= sigma_new`.
        let sigma_new_mon = grid.monomial(sigma_new_idx);
        let mut ancestor = None;
        for old_i in 0..f_len {
            let sigma_old_mon = grid.monomial(ws.f_cur.head(old_i));
            if let Some(delta) = sigma_new_mon.checked_sub(sigma_old_mon)
                && let Some(delta_idx) = grid.index_of(&delta)
            {
                ancestor = Some((old_i, delta_idx));
                break;
            }
        }
        let Some((old_i, delta_idx)) = ancestor else {
            return Err(Error::DecodingFailed);
        };

        if let Err(err) = add_shifted_locator_to_acc(quotient, ws, old_i, delta_idx) {
            ws.acc_clear();
            return Err(err);
        }

        // Evaluate stage-`u` discrepancy of the promoted polynomial directly
        // (essential when `u` is exterior and `u - sigma_old` was exterior).
        if let Some(beta_new_idx) = u_exp
            .checked_sub(sigma_new_mon)
            .and_then(|b| grid.index_of(&b))
        {
            let mut d_h = Elem::<F>::ZERO;
            for &t_idx in &ws.acc_touched {
                let c = ws.poly_acc[t_idx];
                if c.is_zero() {
                    continue;
                }
                let syn = if t_idx == sigma_new_idx {
                    s_u
                } else {
                    eval_reduction(quotient.multiply_basis(t_idx, beta_new_idx), &ws.s_grid)
                };
                d_h = d_h.add(c.mul(syn));
            }
            if !d_h.is_zero() {
                if !ws.delta_err.contains(beta_new_idx) {
                    ws.acc_clear();
                    return Err(Error::DecodingFailed);
                }
                let Some((w_idx, eps_idx)) = find_witness(grid, &ws.g_cur, beta_new_idx) else {
                    ws.acc_clear();
                    return Err(Error::DecodingFailed);
                };
                let scale = d_h.mul(ws.g_cur.discrep_inv(w_idx)).neg();
                if let Err(err) = add_shifted_witness_to_acc(quotient, ws, w_idx, eps_idx, scale) {
                    ws.acc_clear();
                    return Err(err);
                }
            }
        }

        ws.acc_finish_into_f_next(sigma_new_idx)?;
    }

    // B5: Rebuild `G_next` keeping only componentwise-maximal elements of `Delta_err_next`.
    ws.g_next.clear();
    for w_idx in 0..ws.g_cur.len() {
        let mu_idx = ws.g_cur.mu(w_idx);
        if is_maximal_in(plan, &ws.delta_err_next, mu_idx) {
            ws.g_next.push_from_witness_arena(&ws.g_cur, w_idx);
        }
    }
    for f_idx in 0..f_len {
        let d = ws.discrep_val[f_idx];
        if d.is_zero() {
            continue;
        }
        let beta_u32 = ws.discrep_beta[f_idx];
        if beta_u32 == u32::MAX {
            continue;
        }
        let beta_idx = beta_u32 as usize;
        if ws.delta_err.contains(beta_idx) {
            continue;
        }
        if is_maximal_in(plan, &ws.delta_err_next, beta_idx) {
            ws.g_next
                .push_from_poly_arena(beta_idx, d.inv(), &ws.f_cur, f_idx);
        }
    }

    // Commit next state.
    core::mem::swap(&mut ws.f_cur, &mut ws.f_next);
    core::mem::swap(&mut ws.g_cur, &mut ws.g_next);
    core::mem::swap(&mut ws.delta_err, &mut ws.delta_err_next);
    ws.delta_err_count = delta_err_next_count;
    core::mem::swap(&mut ws.delta_tot, &mut ws.delta_tot_next);
    ws.delta_tot_count = delta_tot_next_count;
    Ok(())
}

/// Complete any `grid` syndromes past the BMS horizon via recurrence from frozen `F`.
fn complete_post_horizon<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    plan: &StagePlan<R>,
    known_syndromes: &[Elem<F>],
    ws: &mut CompleterWorkspace<F, R>,
) -> Result<(), Error> {
    let grid = quotient.grid();
    let f_len = ws.f_cur.len();

    for &u_idx in &plan.post_grid_indices {
        let slot = plan.check_slot[u_idx];
        if slot != u32::MAX {
            ws.s_grid[u_idx] = known_syndromes[slot as usize];
            continue;
        }

        let u_mon = grid.monomial(u_idx);
        let mut chosen = None;
        for f_idx in 0..f_len {
            let sigma_idx = ws.f_cur.head(f_idx);
            if let Some(delta) = u_mon.checked_sub(grid.monomial(sigma_idx))
                && let Some(delta_idx) = grid.index_of(&delta)
            {
                chosen = Some((f_idx, sigma_idx, delta_idx));
                break;
            }
        }
        let Some((f_idx, sigma_idx, delta_idx)) = chosen else {
            return Err(Error::DecodingFailed);
        };

        let mut d0 = Elem::<F>::ZERO;
        for &(t_u32, coeff) in ws.f_cur.terms_of(f_idx) {
            let t_idx = t_u32 as usize;
            if t_idx == sigma_idx {
                continue;
            }
            let syn = eval_reduction(quotient.multiply_basis(t_idx, delta_idx), &ws.s_grid);
            d0 = d0.add(coeff.mul(syn));
        }
        ws.s_grid[u_idx] = d0.neg();
    }

    Ok(())
}

#[inline]
fn divides<const R: usize>(divisor: &MultiIndex<R>, target: &MultiIndex<R>) -> bool {
    divisor
        .exponents()
        .iter()
        .zip(target.exponents().iter())
        .all(|(&d, &t)| d <= t)
}

#[inline]
fn is_maximal_in<const R: usize>(plan: &StagePlan<R>, set: &BitSet, idx: usize) -> bool {
    for &s_u32 in &plan.succ[idx] {
        if s_u32 != u32::MAX && set.contains(s_u32 as usize) {
            return false;
        }
    }
    true
}

#[inline]
fn find_head_in_arena<F: FieldBuffer>(arena: &PolyArena<F>, head: usize) -> Option<usize> {
    (0..arena.len()).find(|&idx| arena.head(idx) == head)
}

#[inline]
fn find_witness<F: FieldBuffer, const R: usize>(
    grid: &MonomialGrid<R>,
    g: &WitnessArena<F>,
    beta_idx: usize,
) -> Option<(usize, usize)> {
    let beta = grid.monomial(beta_idx);
    for w_idx in 0..g.len() {
        if let Some(eps) = grid.monomial(g.mu(w_idx)).checked_sub(beta)
            && let Some(eps_idx) = grid.index_of(&eps)
        {
            return Some((w_idx, eps_idx));
        }
    }
    None
}

fn load_poly_into_acc<F: FieldBuffer, const R: usize>(
    ws: &mut CompleterWorkspace<F, R>,
    f_idx: usize,
) -> Result<(), Error> {
    let poly_acc = &mut ws.poly_acc;
    let acc_touched = &mut ws.acc_touched;
    let acc_marked = &mut ws.acc_marked;
    for &(t_u32, coeff) in ws.f_cur.terms_of(f_idx) {
        acc_add_raw(poly_acc, acc_touched, acc_marked, t_u32 as usize, coeff)?;
    }
    Ok(())
}

/// Add `scale * reduce_mod_I(x^{shift_idx} * g_w)` into `ws.poly_acc` (`C6-A` shifted-tail reduction).
fn add_shifted_witness_to_acc<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    ws: &mut CompleterWorkspace<F, R>,
    w_idx: usize,
    shift_idx: usize,
    scale: Elem<F>,
) -> Result<(), Error> {
    let poly_acc = &mut ws.poly_acc;
    let acc_touched = &mut ws.acc_touched;
    let acc_marked = &mut ws.acc_marked;
    for &(t_u32, coeff) in ws.g_cur.terms_of(w_idx) {
        let term_scale = scale.mul(coeff);
        if term_scale.is_zero() {
            continue;
        }
        acc_add_reduction(
            poly_acc,
            acc_touched,
            acc_marked,
            quotient.multiply_basis(shift_idx, t_u32 as usize),
            term_scale,
        )?;
    }
    Ok(())
}

/// Add `reduce_mod_I(x^{shift_idx} * f_old)` into `ws.poly_acc` (`C6-A` shifted-tail reduction).
fn add_shifted_locator_to_acc<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    ws: &mut CompleterWorkspace<F, R>,
    f_idx: usize,
    shift_idx: usize,
) -> Result<(), Error> {
    let poly_acc = &mut ws.poly_acc;
    let acc_touched = &mut ws.acc_touched;
    let acc_marked = &mut ws.acc_marked;
    for &(t_u32, coeff) in ws.f_cur.terms_of(f_idx) {
        if coeff.is_zero() {
            continue;
        }
        acc_add_reduction(
            poly_acc,
            acc_touched,
            acc_marked,
            quotient.multiply_basis(shift_idx, t_u32 as usize),
            coeff,
        )?;
    }
    Ok(())
}

#[inline]
fn acc_add_reduction<F: FieldBuffer>(
    poly_acc: &mut [Elem<F>],
    acc_touched: &mut Vec<usize>,
    acc_marked: &mut BitSet,
    reduction: Reduction<'_, F>,
    scale: Elem<F>,
) -> Result<(), Error> {
    match reduction {
        Reduction::Monomial(r_u32, r_coeff) => {
            acc_add_raw(
                poly_acc,
                acc_touched,
                acc_marked,
                r_u32 as usize,
                scale.mul(r_coeff),
            )?;
        }
        Reduction::LinearCombination(terms) => {
            for &(r_u32, r_coeff) in terms {
                acc_add_raw(
                    poly_acc,
                    acc_touched,
                    acc_marked,
                    r_u32 as usize,
                    scale.mul(r_coeff),
                )?;
            }
        }
    }
    Ok(())
}

#[inline]
fn acc_add_raw<F: FieldBuffer>(
    poly_acc: &mut [Elem<F>],
    acc_touched: &mut Vec<usize>,
    acc_marked: &mut BitSet,
    idx: usize,
    val: Elem<F>,
) -> Result<(), Error> {
    if val.is_zero() {
        return Ok(());
    }
    if idx >= poly_acc.len() {
        return Err(Error::DecodingFailed);
    }
    if !acc_marked.contains(idx) {
        acc_marked.insert(idx);
        acc_touched.push(idx);
    }
    poly_acc[idx] = poly_acc[idx].add(val);
    Ok(())
}
