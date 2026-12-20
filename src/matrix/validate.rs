//! Construction-time validation and HLP spanning certificate for `matrix` engines.

use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{FieldBuffer, ops};
use gfm::dense::{Matrix, Ple};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::evaluate::estimate_gfm_matrix_bytes;
use crate::geometry::{charge_bytes, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes};
use crate::locate::eval_linear_combination_slices;
use crate::params::Limits;

/// Validated metadata derived from an [`OrderTable`] and [`CheckMask`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidatedTable {
    pub(crate) designed_distance: usize,
    pub(crate) max_stage_len: usize,
}

/// Validate [`OrderTable`] dimensions, [`CheckMask`] consistency, and Feng–Rao
/// order-bound distance for [`crate::matrix::Completer`] and [`crate::matrix::Decoder`].
pub(crate) fn validate_table_and_checks<F: FieldBuffer>(
    order_table: &OrderTable<F>,
    checks: &CheckMask,
    limits: Limits,
) -> Result<ValidatedTable, Error> {
    let row_count = order_table.row_count();
    let col_count = order_table.col_count();
    let horizon = order_table.syndrome_horizon();

    limits.check_horizon("matrix order-table row count", row_count)?;
    limits.check_horizon("matrix order-table column count", col_count)?;
    limits.check_horizon("matrix order-table syndrome horizon", horizon)?;

    let designed_distance = if checks.is_empty() && checks.horizon() == 0 {
        // Explicit zero-radius normalization for `CheckMask::empty()`.
        1
    } else {
        if checks.horizon() != horizon {
            return Err(Error::InvalidCheckMask {
                reason: "check mask horizon does not match order table syndrome horizon",
            });
        }
        for u in 0..horizon {
            if !checks.contains(u) && order_table.nu(u) == 0 {
                return Err(Error::InvalidCheckMask {
                    reason: "unknown stage has zero order-table pairs",
                });
            }
        }
        let d_fr = order_table.feng_rao_distance(checks);
        if d_fr == 0 {
            return Err(Error::InvalidCheckMask {
                reason: "unknown stage has zero order-table pairs",
            });
        }
        d_fr
    };

    let mut max_stage_len = 0usize;
    for u in 0..horizon {
        max_stage_len = max_stage_len.max(order_table.nu(u));
    }

    Ok(ValidatedTable {
        designed_distance,
        max_stage_len,
    })
}

/// Validate [`EvaluationTable`] shape, algebraic compatibility against every
/// defined cell of `order_table`, and the HLP spanning certificate (`C4-A`),
/// returning `(recon_rows, recon_ple)`.
pub(crate) fn validate_evaluation_and_build_recon<F: FieldBuffer>(
    order_table: &OrderTable<F>,
    evaluation: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(Vec<usize>, Ple<F>), Error> {
    let row_count = order_table.row_count();
    let col_count = order_table.col_count();
    let horizon = order_table.syndrome_horizon();
    let point_count = evaluation.point_count();

    if row_count > horizon {
        return Err(Error::InsufficientHorizon {
            required: row_count,
            available: horizon,
        });
    }
    if horizon < point_count {
        return Err(Error::InsufficientHorizon {
            required: point_count,
            available: horizon,
        });
    }
    let required_basis = horizon.max(row_count).max(col_count);
    if evaluation.basis_count() < required_basis {
        return Err(Error::InsufficientHorizon {
            required: required_basis,
            available: evaluation.basis_count(),
        });
    }

    verify_algebraic_compatibility(order_table, evaluation, limits)?;
    build_spanning_reconstruction(horizon, evaluation, limits)
}

/// Verify `eval[i, p] * eval[j, p] == lead * eval[order, p] + sum c * eval[v, p]`
/// across every defined cell `(i, j)` of `order_table` and every point `p`.
fn verify_algebraic_compatibility<F: FieldBuffer>(
    order_table: &OrderTable<F>,
    evaluation: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(), Error> {
    let live_bytes = checked_mul(
        evaluation.point_count(),
        F::BYTES,
        "matrix evaluation validation row",
    )?;
    let mut temp_budget = 0usize;
    charge_bytes(
        &mut temp_budget,
        live_bytes,
        "matrix evaluation lhs scratch",
        limits,
    )?;
    charge_bytes(
        &mut temp_budget,
        live_bytes,
        "matrix evaluation rhs scratch",
        limits,
    )?;

    let mut lhs_buf = try_vec_with_elem(0u8, live_bytes, "matrix evaluation lhs scratch")?;
    let mut rhs_buf = try_vec_with_elem(0u8, live_bytes, "matrix evaluation rhs scratch")?;

    let row_count = order_table.row_count();
    let col_count = order_table.col_count();

    for i in 0..row_count {
        let row_i = evaluation.basis_row(i);
        for j in 0..col_count {
            let Some(order) = order_table.cell_order(i, j) else {
                continue;
            };
            let (lead, lower) = order_table.cell_expansion(i, j);
            ops::mul_elementwise_into::<F>(&mut lhs_buf, row_i, evaluation.basis_row(j));

            let terms =
                core::iter::once((order, lead)).chain(lower.iter().map(|&(v, c)| (v as usize, c)));
            let _ = eval_linear_combination_slices(&mut rhs_buf, evaluation, terms);

            if !ops::is_equal::<F>(&lhs_buf, &rhs_buf) {
                return Err(Error::InvalidEvaluationTable {
                    reason: "evaluation table violates order-table product expansion",
                });
            }
        }
    }

    Ok(())
}

/// Enforce `rank(Phi[0..horizon, 0..n]) == n` and precompute `(recon_rows, recon_ple)`
/// for guaranteed direct reconstruction (`C4-A`).
fn build_spanning_reconstruction<F: FieldBuffer>(
    horizon: usize,
    evaluation: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(Vec<usize>, Ple<F>), Error> {
    let n = evaluation.point_count();
    let live_bytes = checked_mul(n, F::BYTES, "spanning certificate row")?;

    // Check construction-time `horizon x n` Ple budget against `Limits::max_workspace_bytes`.
    let mut cert_budget = 0usize;
    let mat_bytes = estimate_gfm_matrix_bytes::<F>(horizon, n, "spanning certificate matrix")?;
    let meta_rows = checked_mul(horizon, 2 * size_of::<usize>(), "spanning row perms")?;
    let meta_cols = checked_mul(n, 2 * size_of::<usize>(), "spanning col perms")?;
    charge_bytes(
        &mut cert_budget,
        mat_bytes,
        "spanning certificate matrix",
        limits,
    )?;
    charge_bytes(&mut cert_budget, meta_rows, "spanning row perms", limits)?;
    charge_bytes(&mut cert_budget, meta_cols, "spanning col perms", limits)?;

    let mut mat = Matrix::<F>::zeros(horizon, n).map_err(|_| Error::GeometryOverflow {
        resource: "spanning certificate matrix",
    })?;
    for r in 0..horizon {
        mat.row_mut(r)[..live_bytes].copy_from_slice(evaluation.basis_row(r));
    }

    let ple = Ple::decompose(mat);
    if ple.rank() != n {
        return Err(Error::InvalidEvaluationTable {
            reason: "represented evaluation rows do not span F_q^n",
        });
    }

    let mut recon_rows = try_reserve_vec(n, "reconstruction pivot rows")?;
    recon_rows.extend_from_slice(ple.pivot_rows());
    drop(ple);

    if recon_rows.len() != n {
        return Err(Error::InvalidEvaluationTable {
            reason: "represented evaluation rows do not span F_q^n",
        });
    }

    // Check `n x n` reconstruction operator budget against `Limits::max_workspace_bytes`.
    let mut recon_budget = 0usize;
    let sq_bytes = estimate_gfm_matrix_bytes::<F>(n, n, "reconstruction square matrix")?;
    let sq_meta = checked_mul(n, 4 * size_of::<usize>(), "reconstruction perms")?;
    let rows_vec_bytes = vec_bytes::<usize>(n, "reconstruction pivot rows")?;
    charge_bytes(
        &mut recon_budget,
        sq_bytes,
        "reconstruction square matrix",
        limits,
    )?;
    charge_bytes(&mut recon_budget, sq_meta, "reconstruction perms", limits)?;
    charge_bytes(
        &mut recon_budget,
        rows_vec_bytes,
        "reconstruction pivot rows",
        limits,
    )?;

    let mut sq_mat = Matrix::<F>::zeros(n, n).map_err(|_| Error::GeometryOverflow {
        resource: "reconstruction square matrix",
    })?;
    for (dst_r, &src_r) in recon_rows.iter().enumerate() {
        sq_mat.row_mut(dst_r)[..live_bytes].copy_from_slice(evaluation.basis_row(src_r));
    }

    let recon_ple = Ple::decompose(sq_mat);
    if recon_ple.rank() != n {
        return Err(Error::InvalidEvaluationTable {
            reason: "reconstruction submatrix is not full rank",
        });
    }

    Ok((recon_rows, recon_ple))
}
