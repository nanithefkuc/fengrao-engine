//! Quotient, check-mask, evaluation-table validation, and stage scheduling.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer, ops};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::quotient::{AffineQuotient, MonomialGrid, Reduction};
use poly_ring::poly::{MonomialOrder, MultiIndex};

use crate::error::Error;
use crate::geometry::{
    bitset_words, charge_bytes, checked_add, checked_mul, try_reserve_vec, try_vec_with_elem,
    vec_bytes,
};
use crate::locate::eval_linear_combination_slices;
use crate::params::Limits;

/// One stage in the quotient-relative Sakata BMS schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage<const R: usize> {
    /// Standard basis monomial `grid.monomial(idx)` inside the quotient grid.
    Interior(usize),
    /// Non-standard monomial in `(grid + grid) \ grid` reduced modulo `I`.
    Exterior(MultiIndex<R>),
}

impl<const R: usize> Stage<R> {
    #[inline]
    pub(crate) fn exponent(&self, grid: &MonomialGrid<R>) -> MultiIndex<R> {
        match *self {
            Self::Interior(idx) => *grid.monomial(idx),
            Self::Exterior(exp) => exp,
        }
    }
}

/// Immutable precomputed navigation tables and sorted stage schedule for an
/// affine quotient completer or decoder.
#[derive(Clone, Debug)]
pub(crate) struct StagePlan<const R: usize> {
    /// `u32::MAX` if unknown, else index into `known_syndromes`.
    pub(crate) check_slot: Vec<u32>,
    /// Immediate axis successors inside `grid` (`u32::MAX` when exterior).
    pub(crate) succ: Vec<[u32; R]>,
    /// Immediate axis predecessors inside `grid` (`u32::MAX` when exponent is 0).
    pub(crate) pred: Vec<[u32; R]>,
    /// Sorted unique BMS stages in strictly ascending `grid.order()`.
    pub(crate) bms_stages: Vec<Stage<R>>,
    /// Any `grid` indices beyond the BMS order ceiling, evaluated by post-horizon
    /// recurrence in strictly ascending `grid.order()`.
    pub(crate) post_grid_indices: Vec<usize>,
}

/// Sizing profile bounding every dynamic BMS workspace structure (`A4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkspaceProfile {
    pub(crate) grid_len: usize,
    pub(crate) max_delta_tot: usize,
    pub(crate) max_t: usize,
    pub(crate) max_f_count: usize,
    pub(crate) max_g_count: usize,
    pub(crate) max_sigma_terms: usize,
}

/// Compute exact worst-case bounds for `F`, `G`, and locator support width.
#[must_use]
pub(crate) fn compute_workspace_profile<const R: usize>(
    grid: &MonomialGrid<R>,
    max_delta_tot: usize,
    max_t: usize,
) -> WorkspaceProfile {
    let grid_len = grid.len();
    let d = max_delta_tot.min(grid_len);
    let t = max_t.min(grid_len);
    let max_f_count = d.saturating_mul(R).max(1).min(grid_len);
    let max_g_count = t;

    let d_u128 = d as u128;
    let nu_cap = d.saturating_add(1);
    let mut max_sigma_terms = 1usize;
    for idx in 0..grid_len {
        if grid.monomial(idx).total_degree() <= d_u128 && grid.nu(idx) <= nu_cap {
            max_sigma_terms = idx + 1;
        }
    }

    WorkspaceProfile {
        grid_len,
        max_delta_tot: d,
        max_t: t,
        max_f_count,
        max_g_count,
        max_sigma_terms,
    }
}

/// Exact dot product `weights · exponents` as `(carries, low)` matching `poly-ring`.
#[inline]
pub(crate) fn weighted_degree<const R: usize>(
    exponents: &MultiIndex<R>,
    weights: &[usize; R],
) -> (usize, u128) {
    let mut carries = 0usize;
    let mut low = 0u128;
    for (&weight, &exponent) in weights.iter().zip(exponents.exponents()) {
        let addend = (weight as u128) * (exponent as u128);
        let (sum, overflow) = low.overflowing_add(addend);
        low = sum;
        carries += usize::from(overflow);
    }
    (carries, low)
}

/// Validate quotient non-emptiness, grid horizon limit, and check mask;
/// normalize `CheckMask::empty()` to an empty mask over `grid.len()`.
pub(crate) fn validate_quotient_and_checks<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    checks: CheckMask,
    limits: Limits,
) -> Result<(CheckMask, usize), Error> {
    let grid = quotient.grid();
    if grid.is_empty() {
        return Err(Error::InsufficientHorizon {
            required: 1,
            available: 0,
        });
    }
    limits.check_horizon("monomial grid", grid.len())?;
    if u32::try_from(grid.len()).is_err() {
        return Err(Error::GeometryOverflow {
            resource: "monomial grid u32 index",
        });
    }

    let normalized = if checks.is_empty() && checks.horizon() == 0 {
        CheckMask::from_indices(grid.len(), &[]).map_err(|_| Error::ReserveFailed {
            bytes: bitset_words(grid.len()).saturating_mul(size_of::<u64>()),
        })?
    } else if checks.horizon() != grid.len() {
        return Err(Error::InvalidCheckMask {
            reason: "check mask horizon does not match quotient grid length",
        });
    } else {
        checks
    };

    let designed_distance = grid.feng_rao_distance(&normalized);
    Ok((normalized, designed_distance))
}

/// Precompute check-index lookup, axis predecessor/successor tables, and sorted
/// quotient-relative BMS stage schedule subject to `limits`.
pub(crate) fn build_stage_plan<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    checks: &CheckMask,
    designed_distance: usize,
    limits: Limits,
) -> Result<StagePlan<R>, Error> {
    let grid = quotient.grid();
    let grid_len = grid.len();

    let mut budget = 0usize;
    let slot_bytes = vec_bytes::<u32>(grid_len, "monomial check slots")?;
    charge_bytes(&mut budget, slot_bytes, "monomial check slots", limits)?;

    let mut check_slot = try_vec_with_elem(u32::MAX, grid_len, "monomial check slots")?;
    for (slot, &basis_idx) in checks.known_indices().iter().enumerate() {
        check_slot[basis_idx] = u32::try_from(slot).map_err(|_| Error::GeometryOverflow {
            resource: "monomial check slot u32",
        })?;
    }

    // Zero-radius configurations (`d_FR <= 2`) never execute Sakata BMS.
    if designed_distance <= 2 {
        return Ok(StagePlan {
            check_slot,
            succ: Vec::new(),
            pred: Vec::new(),
            bms_stages: Vec::new(),
            post_grid_indices: Vec::new(),
        });
    }

    let NavTables { succ, pred } = build_nav_tables(grid, &mut budget, limits)?;
    let d_max = (designed_distance - 2) as u128;
    let (interior_bms, post_grid_indices) = partition_interior_stages(grid, checks, d_max)?;
    let exterior_set =
        collect_exterior_stages(quotient, d_max, interior_bms.len(), limits.max_horizon())?;

    let total_stages = checked_add(
        interior_bms.len(),
        exterior_set.len(),
        "monomial stage count",
    )?;
    limits.check_horizon("monomial stages", total_stages)?;

    let stages_bytes = vec_bytes::<Stage<R>>(total_stages, "monomial stage schedule")?;
    let post_bytes = vec_bytes::<usize>(post_grid_indices.len(), "monomial post-horizon indices")?;
    charge_bytes(&mut budget, stages_bytes, "monomial stage schedule", limits)?;
    charge_bytes(
        &mut budget,
        post_bytes,
        "monomial post-horizon indices",
        limits,
    )?;

    let mut bms_stages = try_reserve_vec(total_stages, "monomial stage schedule")?;
    for idx in interior_bms {
        bms_stages.push(Stage::Interior(idx));
    }
    for exps in exterior_set {
        bms_stages.push(Stage::Exterior(MultiIndex::new(exps)));
    }
    let order = *grid.order();
    bms_stages.sort_unstable_by(|a, b| order.compare(&a.exponent(grid), &b.exponent(grid)));

    Ok(StagePlan {
        check_slot,
        succ,
        pred,
        bms_stages,
        post_grid_indices,
    })
}

struct NavTables<const R: usize> {
    succ: Vec<[u32; R]>,
    pred: Vec<[u32; R]>,
}

fn build_nav_tables<const R: usize>(
    grid: &MonomialGrid<R>,
    budget: &mut usize,
    limits: Limits,
) -> Result<NavTables<R>, Error> {
    let grid_len = grid.len();
    let nav_bytes = vec_bytes::<[u32; R]>(grid_len, "monomial navigation table")?;
    charge_bytes(budget, nav_bytes, "monomial successor table", limits)?;
    charge_bytes(budget, nav_bytes, "monomial predecessor table", limits)?;

    let mut succ = try_vec_with_elem([u32::MAX; R], grid_len, "monomial successor table")?;
    let mut pred = try_vec_with_elem([u32::MAX; R], grid_len, "monomial predecessor table")?;
    for idx in 0..grid_len {
        let exps = grid.monomial(idx).exponents();
        for axis in 0..R {
            if let Some(next_val) = exps[axis].checked_add(1) {
                let mut next_exps = *exps;
                next_exps[axis] = next_val;
                if let Some(s_idx) = grid.index_of(&MultiIndex::new(next_exps)) {
                    succ[idx][axis] = s_idx as u32;
                }
            }
            if exps[axis] > 0 {
                let mut prev_exps = *exps;
                prev_exps[axis] -= 1;
                if let Some(p_idx) = grid.index_of(&MultiIndex::new(prev_exps)) {
                    pred[idx][axis] = p_idx as u32;
                }
            }
        }
    }
    Ok(NavTables { succ, pred })
}

fn partition_interior_stages<const R: usize>(
    grid: &MonomialGrid<R>,
    checks: &CheckMask,
    d_max: u128,
) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let grid_len = grid.len();
    let mut interior_bms = try_reserve_vec(grid_len, "monomial interior stages")?;
    let mut post_grid_indices = try_reserve_vec(grid_len, "monomial post-horizon indices")?;

    match *grid.order() {
        MonomialOrder::GradedLex => {
            let max_known_l1 = checks
                .known_indices()
                .iter()
                .map(|&idx| grid.monomial(idx).total_degree())
                .max()
                .unwrap_or(0);
            let l1_ceil = d_max.max(max_known_l1);
            for idx in 0..grid_len {
                if grid.monomial(idx).total_degree() <= l1_ceil {
                    interior_bms.push(idx);
                } else {
                    post_grid_indices.push(idx);
                }
            }
        }
        MonomialOrder::Weighted(weights) => {
            let w_max = weights.iter().copied().max().unwrap_or(1) as u128;
            let w_dmax = (0usize, w_max * d_max);
            let max_known_w = checks
                .known_indices()
                .iter()
                .map(|&idx| weighted_degree(grid.monomial(idx), &weights))
                .max()
                .unwrap_or((0, 0));
            let w_ceil = w_dmax.max(max_known_w);
            for idx in 0..grid_len {
                if weighted_degree(grid.monomial(idx), &weights) <= w_ceil {
                    interior_bms.push(idx);
                } else {
                    post_grid_indices.push(idx);
                }
            }
        }
        MonomialOrder::Lex if R == 1 => {
            let max_known_l1 = checks
                .known_indices()
                .iter()
                .map(|&idx| grid.monomial(idx).total_degree())
                .max()
                .unwrap_or(0);
            let l1_ceil = d_max.max(max_known_l1);
            for idx in 0..grid_len {
                if grid.monomial(idx).total_degree() <= l1_ceil {
                    interior_bms.push(idx);
                } else {
                    post_grid_indices.push(idx);
                }
            }
        }
        MonomialOrder::Lex => {
            for idx in 0..grid_len {
                interior_bms.push(idx);
            }
        }
    }

    Ok((interior_bms, post_grid_indices))
}

fn collect_exterior_stages<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    d_max: u128,
    interior_count: usize,
    max_stages: usize,
) -> Result<BTreeSet<[usize; R]>, Error> {
    let grid = quotient.grid();
    let grid_len = grid.len();
    let mut low_deg = try_reserve_vec(grid_len, "monomial low-degree basis indices")?;
    for idx in 0..grid_len {
        if grid.monomial(idx).total_degree() <= d_max {
            low_deg.push(idx);
        }
    }

    let mut exterior_set: BTreeSet<[usize; R]> = BTreeSet::new();
    for (pos_a, &idx_a) in low_deg.iter().enumerate() {
        let mon_a = grid.monomial(idx_a);
        let deg_a = mon_a.total_degree();
        for &idx_b in &low_deg[pos_a..] {
            let mon_b = grid.monomial(idx_b);
            if deg_a + mon_b.total_degree() > d_max {
                continue;
            }
            let sum = mon_a.checked_add(mon_b).ok_or(Error::GeometryOverflow {
                resource: "monomial stage exponent sum",
            })?;
            if grid.index_of(&sum).is_some() {
                continue;
            }
            if quotient.try_reduce_exponent(&sum).is_none() {
                return Err(Error::InsufficientHorizon {
                    required: interior_count.saturating_add(exterior_set.len() + 1),
                    available: quotient.csr_entry_count(),
                });
            }
            let key = *sum.exponents();
            if !exterior_set.contains(&key) {
                let next_total = checked_add(
                    interior_count,
                    exterior_set.len() + 1,
                    "monomial stage count",
                )?;
                if next_total > max_stages {
                    return Err(Error::ResourceLimit {
                        resource: "monomial stages",
                        required: next_total,
                        limit: max_stages,
                    });
                }
                exterior_set.insert(key);
            }
        }
    }

    Ok(exterior_set)
}

/// Algebraically validate that `eval` matches the monomial basis of `quotient`
/// and that every evaluation point lies in $V(I)$.
pub(crate) fn validate_evaluation_table<F: FieldBuffer, const R: usize>(
    quotient: &AffineQuotient<F, R>,
    eval: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(), Error> {
    let grid = quotient.grid();
    let grid_len = grid.len();
    if eval.basis_count() < grid_len {
        return Err(Error::InsufficientHorizon {
            required: grid_len,
            available: eval.basis_count(),
        });
    }

    let point_count = eval.point_count();
    let live_bytes = checked_mul(point_count, F::BYTES, "evaluation validation scratch")?;
    let total_scratch = checked_mul(2, live_bytes, "evaluation validation scratch")?;
    limits.check_workspace_bytes("evaluation validation scratch", total_scratch)?;

    let mut scratch_lhs = try_vec_with_elem(0u8, live_bytes, "evaluation validation lhs")?;
    let mut scratch_rhs = try_vec_with_elem(0u8, live_bytes, "evaluation validation rhs")?;

    // 1. Constant basis row (`grid.monomial(0) == [0; R]`) must evaluate to `1`.
    for lane in scratch_rhs.chunks_exact_mut(F::BYTES) {
        F::encode(lane, Elem::<F>::ONE);
    }
    if !ops::is_equal::<F>(eval.basis_row(0), &scratch_rhs) {
        return Err(Error::InvalidEvaluationTable {
            reason: "constant monomial row does not evaluate to 1",
        });
    }

    // 2. Monomial multiplicative recurrence across every degree >= 2 grid element.
    for b in 1..grid_len {
        let mon = grid.monomial(b);
        if mon.total_degree() <= 1 {
            continue;
        }
        let exps = mon.exponents();
        let Some((axis, &val)) = exps.iter().enumerate().find(|&(_, &e)| e > 0) else {
            continue;
        };
        let mut pred_exps = *exps;
        pred_exps[axis] = val - 1;
        let mut unit_exps = [0usize; R];
        unit_exps[axis] = 1;

        let Some(pred_idx) = grid.index_of(&MultiIndex::new(pred_exps)) else {
            return Err(Error::InvalidEvaluationTable {
                reason: "monomial grid lacks predecessor for multiplicative check",
            });
        };
        let Some(unit_idx) = grid.index_of(&MultiIndex::new(unit_exps)) else {
            return Err(Error::InvalidEvaluationTable {
                reason: "monomial grid lacks coordinate generator for multiplicative check",
            });
        };

        ops::mul_elementwise_into::<F>(
            &mut scratch_lhs,
            eval.basis_row(pred_idx),
            eval.basis_row(unit_idx),
        );
        if !ops::is_equal::<F>(&scratch_lhs, eval.basis_row(b)) {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table violates monomial multiplicative recurrence",
            });
        }
    }

    // 3. Ideal vanishing check on every degree >= 2 minimal Gröbner generator.
    // Degree-1 leading monomials `x_k - NF_I(x_k)` eliminate `x_k` from the grid
    // and from every other interreduced generator, so they define `x_k(P)`
    // automatically; pure field equations `x_k^q - x_k == 0` hold identically in F.
    if let Some(gb) = quotient.groebner_basis() {
        for lm in gb.leading_monomials() {
            if lm.total_degree() < 2 {
                continue;
            }
            let exps = lm.exponents();
            let Some((axis, &val)) = exps.iter().enumerate().find(|&(_, &e)| e > 0) else {
                continue;
            };
            let mut pred_exps = *exps;
            pred_exps[axis] = val - 1;
            let mut unit_exps = [0usize; R];
            unit_exps[axis] = 1;

            let Some(pred_idx) = grid.index_of(&MultiIndex::new(pred_exps)) else {
                return Err(Error::InvalidEvaluationTable {
                    reason: "ideal generator leading monomial lacks grid predecessor",
                });
            };
            let Some(unit_idx) = grid.index_of(&MultiIndex::new(unit_exps)) else {
                return Err(Error::InvalidEvaluationTable {
                    reason: "ideal generator leading monomial lacks coordinate generator",
                });
            };
            let Some(reduction) = quotient.try_reduce_exponent(lm) else {
                return Err(Error::InvalidEvaluationTable {
                    reason: "ideal generator leading monomial is absent from quotient frontier",
                });
            };

            ops::mul_elementwise_into::<F>(
                &mut scratch_lhs,
                eval.basis_row(pred_idx),
                eval.basis_row(unit_idx),
            );
            fold_reduction_into(eval, reduction, &mut scratch_rhs);
            if !ops::is_equal::<F>(&scratch_lhs, &scratch_rhs) {
                return Err(Error::InvalidEvaluationTable {
                    reason: "evaluation points do not satisfy quotient ideal relations",
                });
            }
        }
    }

    Ok(())
}

/// Evaluate a quotient [`Reduction`] as a linear combination of rows of `eval`
/// into `dst` (`point_count * F::BYTES` bytes).
fn fold_reduction_into<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    reduction: Reduction<'_, F>,
    dst: &mut [u8],
) {
    match reduction {
        Reduction::Monomial(idx, coeff) => {
            let _ =
                eval_linear_combination_slices(dst, eval, core::iter::once((idx as usize, coeff)));
        }
        Reduction::LinearCombination(terms) => {
            let _ = eval_linear_combination_slices(
                dst,
                eval,
                terms.iter().map(|&(idx, c)| (idx as usize, c)),
            );
        }
    }
}
