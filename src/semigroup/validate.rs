//! Horizon planning and algebraic [`EvaluationTable`] validation for the
//! numerical-semigroup engine (`C5-A`).

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use order_domain::bounds::CheckMask;
use order_domain::error::Error as OrderDomainError;
use order_domain::eval::EvaluationTable;
use order_domain::params::{DEFAULT_MAX_RELATIONS, Limits as OrderDomainLimits};
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

use crate::error::Error;
use crate::geometry::{
    charge_bytes, checked_add, checked_mul, try_reserve_vec, try_vec_with_elem, vec_bytes,
};
use crate::params::Limits;

/// Sentinel value indicating an absent entry in dense index maps.
pub(crate) const ABSENT: usize = usize::MAX;

/// Precomputed Apéry-mode schedule and lookup tables owned by [`super::Completer`]
/// and [`super::Decoder`].
pub(crate) struct AperyPlan<F: FieldBuffer> {
    pub(crate) multiplicity: usize,
    pub(crate) genus: usize,
    pub(crate) conductor: usize,
    pub(crate) apery_set: Vec<usize>,
    pub(crate) u_min: usize,
    pub(crate) bms_stage_count: usize,
    pub(crate) ext_nongaps: Vec<usize>,
    pub(crate) ext_apery_rk: Vec<(usize, usize)>,
    pub(crate) below_conductor_idx: Vec<usize>,
    pub(crate) known_pos_of_stage: Vec<usize>,
    pub(crate) c_lead: Vec<Elem<F>>,
    pub(crate) c_lead_inv: Vec<Elem<F>>,
    pub(crate) k_bms: usize,
    pub(crate) k_ext: usize,
    pub(crate) k_sigma: usize,
    pub(crate) sigma_max: usize,
}

impl<F: FieldBuffer> Clone for AperyPlan<F> {
    fn clone(&self) -> Self {
        Self {
            multiplicity: self.multiplicity,
            genus: self.genus,
            conductor: self.conductor,
            apery_set: self.apery_set.clone(),
            u_min: self.u_min,
            bms_stage_count: self.bms_stage_count,
            ext_nongaps: self.ext_nongaps.clone(),
            ext_apery_rk: self.ext_apery_rk.clone(),
            below_conductor_idx: self.below_conductor_idx.clone(),
            known_pos_of_stage: self.known_pos_of_stage.clone(),
            c_lead: self.c_lead.clone(),
            c_lead_inv: self.c_lead_inv.clone(),
            k_bms: self.k_bms,
            k_ext: self.k_ext,
            k_sigma: self.k_sigma,
            sigma_max: self.sigma_max,
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for AperyPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AperyPlan")
            .field("multiplicity", &self.multiplicity)
            .field("genus", &self.genus)
            .field("u_min", &self.u_min)
            .field("bms_stage_count", &self.bms_stage_count)
            .field("k_bms", &self.k_bms)
            .field("k_ext", &self.k_ext)
            .field("k_sigma", &self.k_sigma)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> AperyPlan<F> {
    /// $O(1)$ canonical semigroup nongap index for any `value` in $\Gamma$.
    #[inline]
    pub(crate) fn ext_index_of(&self, sg: &NumericalSemigroup, value: usize) -> Option<usize> {
        if !sg.contains(value) {
            return None;
        }
        if value >= self.conductor {
            return Some(value - self.genus);
        }
        self.below_conductor_idx
            .get(value)
            .copied()
            .filter(|&idx| idx != ABSENT)
    }

    /// Leading coefficient `c_lead(r1, r2)` of `psi_{r1} * psi_{r2}`.
    #[inline]
    pub(crate) fn c_lead_at(&self, r1: usize, r2: usize) -> Elem<F> {
        self.c_lead[r1 * self.multiplicity + r2]
    }

    /// Precomputed inverse `c_lead(r1, r2)^(-1)`.
    #[inline]
    pub(crate) fn c_lead_inv_at(&self, r1: usize, r2: usize) -> Elem<F> {
        self.c_lead_inv[r1 * self.multiplicity + r2]
    }
}

/// Precomputed general-CSR schedule and lookup tables.
#[derive(Clone, Debug)]
pub(crate) struct CsrPlan {
    pub(crate) multiplicity: usize,
    pub(crate) apery_set: Vec<usize>,
    pub(crate) bms_stage_count: usize,
    pub(crate) known_pos_of_stage: Vec<usize>,
}

/// Backend-specific precomputed plan for a numerical-semigroup engine.
pub(crate) enum SemigroupPlan<F: FieldBuffer> {
    Apery(AperyPlan<F>),
    GeneralCsr(CsrPlan),
}

impl<F: FieldBuffer> Clone for SemigroupPlan<F> {
    fn clone(&self) -> Self {
        match self {
            Self::Apery(p) => Self::Apery(p.clone()),
            Self::GeneralCsr(p) => Self::GeneralCsr(p.clone()),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for SemigroupPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Apery(p) => f.debug_tuple("Apery").field(p).finish(),
            Self::GeneralCsr(p) => f.debug_tuple("GeneralCsr").field(p).finish(),
        }
    }
}

impl<F: FieldBuffer> SemigroupPlan<F> {
    #[inline]
    pub(crate) fn bms_stage_count(&self) -> usize {
        match self {
            Self::Apery(p) => p.bms_stage_count,
            Self::GeneralCsr(p) => p.bms_stage_count,
        }
    }

    #[inline]
    pub(crate) fn known_pos_of_stage(&self) -> &[usize] {
        match self {
            Self::Apery(p) => &p.known_pos_of_stage,
            Self::GeneralCsr(p) => &p.known_pos_of_stage,
        }
    }
}

/// Map an `order-domain` error into `fengrao-engine`'s [`Error`].
pub(crate) fn map_od_error(err: &OrderDomainError) -> Error {
    match *err {
        OrderDomainError::GeometryOverflow { resource } => Error::GeometryOverflow { resource },
        OrderDomainError::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
        OrderDomainError::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        OrderDomainError::InvalidCheckMask { reason } => Error::InvalidCheckMask { reason },
        OrderDomainError::InvalidEvaluationTable { reason } => {
            Error::InvalidEvaluationTable { reason }
        }
        _ => Error::GeometryOverflow {
            resource: "order-domain semigroup structure",
        },
    }
}

/// Build the validated stopping horizon and backend plan for `(algebra, checks, limits)`.
pub(crate) fn build_plan<F: FieldBuffer>(
    algebra: &SemigroupAlgebra<F>,
    checks: &CheckMask,
    limits: Limits,
) -> Result<(usize, SemigroupPlan<F>), Error> {
    let sg = algebra.semigroup();
    let alg_horizon = algebra.horizon_count();
    if alg_horizon == 0 {
        return Err(Error::InsufficientHorizon {
            required: 1,
            available: 0,
        });
    }
    if checks.horizon() > alg_horizon {
        return Err(Error::InvalidCheckMask {
            reason: "check mask horizon exceeds semigroup algebra horizon",
        });
    }
    limits.check_horizon("semigroup algebra horizon", alg_horizon)?;

    let d_fr = if checks.is_empty() {
        1
    } else {
        sg.feng_rao_distance(checks)
    };
    debug_assert!(d_fr >= 1);

    let g = sg.genus();
    let max_known_nongap = checks.max_known_index().map_or(0, |idx| sg.nongap(idx));
    let u_min = if d_fr <= 1 {
        0
    } else {
        let four_g = checked_mul(4, g, "semigroup stopping horizon")?;
        let bound = checked_add(d_fr, four_g, "semigroup stopping horizon")? - 2;
        max_known_nongap.max(bound)
    };
    limits.check_horizon("semigroup stopping horizon", u_min)?;

    let plan = if let Some(apery) = algebra.apery_relations() {
        SemigroupPlan::Apery(build_apery_plan(sg, apery, checks, d_fr, u_min, limits)?)
    } else {
        SemigroupPlan::GeneralCsr(build_csr_plan(sg, checks, d_fr, u_min, limits)?)
    };
    Ok((d_fr, plan))
}

fn build_known_map(
    checks: &CheckMask,
    len: usize,
    budget: &mut usize,
    limits: Limits,
) -> Result<Vec<usize>, Error> {
    let bytes = vec_bytes::<usize>(len, "known syndrome map")?;
    charge_bytes(budget, bytes, "known syndrome map", limits)?;
    let mut map = try_vec_with_elem(ABSENT, len, "known syndrome map")?;
    for (pos, &idx) in checks.known_indices().iter().enumerate() {
        if idx < len {
            map[idx] = pos;
        }
    }
    Ok(map)
}

type LeadTables<F> = (Vec<Elem<F>>, Vec<Elem<F>>);

fn build_apery_lead_tables<F: FieldBuffer>(
    apery: &AperyRelations<F>,
    m1: usize,
    budget: &mut usize,
    limits: Limits,
) -> Result<LeadTables<F>, Error> {
    let m1_sq = checked_mul(m1, m1, "apery leading coeff table")?;
    let lead_bytes = vec_bytes::<Elem<F>>(m1_sq, "apery leading coeff table")?;
    charge_bytes(budget, lead_bytes, "apery leading coeff table", limits)?;
    charge_bytes(
        budget,
        lead_bytes,
        "apery inverse leading coeff table",
        limits,
    )?;
    let mut c_lead = try_reserve_vec(m1_sq, "apery leading coeff table")?;
    let mut c_lead_inv = try_reserve_vec(m1_sq, "apery inverse leading coeff table")?;
    for r1 in 0..m1 {
        for r2 in 0..m1 {
            let lead = apery
                .leading_term(r1, r2)
                .ok_or(Error::GeometryOverflow {
                    resource: "apery leading term",
                })?
                .coeff();
            debug_assert!(!lead.is_zero());
            c_lead.push(lead);
            c_lead_inv.push(lead.inv());
        }
    }
    Ok((c_lead, c_lead_inv))
}

fn build_apery_plan<F: FieldBuffer>(
    sg: &NumericalSemigroup,
    apery: &AperyRelations<F>,
    checks: &CheckMask,
    d_fr: usize,
    u_min: usize,
    limits: Limits,
) -> Result<AperyPlan<F>, Error> {
    let m1 = sg.multiplicity();
    let g = sg.genus();
    let conductor = sg.conductor();
    let alg_horizon = sg.horizon_count();
    let max_stage = u_min.max(sg.nongap(alg_horizon - 1));

    let od_limits = OrderDomainLimits::new(
        limits.max_horizon(),
        limits.max_workspace_bytes(),
        DEFAULT_MAX_RELATIONS,
    );
    let ext_nongaps = sg
        .elements_up_to(max_stage, od_limits)
        .map_err(|e| map_od_error(&e))?;
    limits.check_horizon("semigroup extended nongaps", ext_nongaps.len())?;

    let mut budget = 0usize;
    charge_bytes(
        &mut budget,
        vec_bytes::<usize>(ext_nongaps.len(), "extended nongaps")?,
        "extended nongaps",
        limits,
    )?;

    let rk_bytes = vec_bytes::<(usize, usize)>(ext_nongaps.len(), "extended apery decomposition")?;
    charge_bytes(
        &mut budget,
        rk_bytes,
        "extended apery decomposition",
        limits,
    )?;
    let mut ext_apery_rk = try_reserve_vec(ext_nongaps.len(), "extended apery decomposition")?;
    for &val in &ext_nongaps {
        let rk = sg.apery_decompose(val).ok_or(Error::GeometryOverflow {
            resource: "apery decomposition",
        })?;
        ext_apery_rk.push(rk);
    }

    let bms_stage_count = ext_nongaps.partition_point(|&v| v <= u_min);
    debug_assert!(bms_stage_count >= 1);

    let below_len = conductor.min(checked_add(max_stage, 1, "conductor lookup length")?);
    charge_bytes(
        &mut budget,
        vec_bytes::<usize>(below_len, "below-conductor index map")?,
        "below-conductor index map",
        limits,
    )?;
    let mut below_conductor_idx =
        try_vec_with_elem(ABSENT, below_len, "below-conductor index map")?;
    for (idx, &val) in ext_nongaps.iter().enumerate() {
        if val < below_len {
            below_conductor_idx[val] = idx;
        } else {
            break;
        }
    }

    let known_pos_of_stage = build_known_map(
        checks,
        bms_stage_count.max(alg_horizon),
        &mut budget,
        limits,
    )?;
    let (c_lead, c_lead_inv) = build_apery_lead_tables(apery, m1, &mut budget, limits)?;

    let two_g = checked_mul(2, g, "sigma_max")?;
    let bound_sigma = checked_add(
        checked_add(d_fr.saturating_sub(1), two_g, "sigma_max")?,
        m1.saturating_sub(1),
        "sigma_max",
    )?;
    let sigma_max = u_min.max(bound_sigma);
    let k_bms = checked_add(u_min / m1, 2, "apery k_bms")?;
    let k_ext = checked_add(max_stage / m1, 2, "apery k_ext")?;
    let k_sigma = checked_add(sigma_max / m1, 2, "apery k_sigma")?;

    let mut apery_set = try_reserve_vec(m1, "apery set copy")?;
    apery_set.extend_from_slice(sg.apery_set());

    Ok(AperyPlan {
        multiplicity: m1,
        genus: g,
        conductor,
        apery_set,
        u_min,
        bms_stage_count,
        ext_nongaps,
        ext_apery_rk,
        below_conductor_idx,
        known_pos_of_stage,
        c_lead,
        c_lead_inv,
        k_bms,
        k_ext,
        k_sigma,
        sigma_max,
    })
}

fn build_csr_plan(
    sg: &NumericalSemigroup,
    checks: &CheckMask,
    d_fr: usize,
    u_min: usize,
    limits: Limits,
) -> Result<CsrPlan, Error> {
    let alg_horizon = sg.horizon_count();
    let u_min_idx = if d_fr <= 1 {
        0
    } else if let Some(idx) = sg.index_of(u_min) {
        idx
    } else {
        let required = if u_min >= sg.conductor() {
            checked_add(u_min - sg.genus(), 1, "csr stopping horizon count")?
        } else {
            let od_limits = OrderDomainLimits::new(
                limits.max_horizon(),
                limits.max_workspace_bytes(),
                DEFAULT_MAX_RELATIONS,
            );
            sg.elements_up_to(u_min, od_limits)
                .map_err(|e| map_od_error(&e))?
                .len()
        };
        return Err(Error::InsufficientHorizon {
            required,
            available: alg_horizon,
        });
    };

    let bms_stage_count = checked_add(u_min_idx, 1, "csr bms stage count")?;
    let mut budget = 0usize;
    let known_pos_of_stage = build_known_map(checks, alg_horizon, &mut budget, limits)?;

    let m1 = sg.multiplicity();
    let mut apery_set = try_reserve_vec(m1, "apery set copy")?;
    apery_set.extend_from_slice(sg.apery_set());

    Ok(CsrPlan {
        multiplicity: m1,
        apery_set,
        bms_stage_count,
        known_pos_of_stage,
    })
}

/// Validate [`EvaluationTable`] row coverage and algebraic compatibility with
/// `algebra` (`C5-A` + R2 amendment).
pub(crate) fn validate_evaluation_table<F: FieldBuffer>(
    algebra: &SemigroupAlgebra<F>,
    checks: &CheckMask,
    d_fr: usize,
    plan: &SemigroupPlan<F>,
    eval: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(), Error> {
    let max_known_plus_one = checks.max_known_index().map_or(1, |m| m + 1);
    let required_eval = match plan {
        SemigroupPlan::Apery(_) => max_known_plus_one,
        SemigroupPlan::GeneralCsr(csr) => {
            if d_fr <= 1 {
                max_known_plus_one
            } else {
                max_known_plus_one.max(csr.bms_stage_count)
            }
        }
    };
    if eval.basis_count() < required_eval {
        return Err(Error::InsufficientHorizon {
            required: required_eval,
            available: eval.basis_count(),
        });
    }

    // Basis row 0 must evaluate to constant 1 across every evaluation point.
    verify_constant_one_row::<F>(eval.basis_row(0))?;

    match plan {
        SemigroupPlan::Apery(_) => {
            let apery = algebra
                .apery_relations()
                .ok_or(Error::InvalidEvaluationTable {
                    reason: "missing apery relations",
                })?;
            validate_apery_eval(algebra.semigroup(), apery, d_fr, eval, limits)
        }
        SemigroupPlan::GeneralCsr(_) => validate_csr_eval(algebra, eval, limits),
    }
}

fn verify_constant_one_row<F: FieldBuffer>(row0: &[u8]) -> Result<(), Error> {
    for lane in row0.chunks_exact(F::BYTES) {
        if !F::decode(lane).is_one() {
            return Err(Error::InvalidEvaluationTable {
                reason: "basis row 0 must evaluate to constant 1 at every point",
            });
        }
    }
    Ok(())
}

/// Evaluate `dst = x^x_power * psi_{residue}` using binary exponentiation on `x_row`.
fn eval_apery_term_into<F: FieldBuffer>(
    dst: &mut [u8],
    x_row: Option<&[u8]>,
    psi_row: &[u8],
    x_power: usize,
    pow_buf: &mut [u8],
    tmp_buf: &mut [u8],
) -> Result<(), Error> {
    dst.copy_from_slice(psi_row);
    if x_power == 0 {
        return Ok(());
    }
    let Some(x_bytes) = x_row else {
        return Err(Error::InvalidEvaluationTable {
            reason: "missing module variable x row for Apery term evaluation",
        });
    };
    pow_buf.copy_from_slice(x_bytes);
    let mut exp = x_power;
    while exp > 0 {
        if (exp & 1) != 0 {
            ops::mul_elementwise_into::<F>(tmp_buf, dst, pow_buf);
            dst.copy_from_slice(tmp_buf);
        }
        exp >>= 1;
        if exp > 0 {
            ops::mul_elementwise_into::<F>(tmp_buf, pow_buf, pow_buf);
            pow_buf.copy_from_slice(tmp_buf);
        }
    }
    Ok(())
}

fn validate_apery_eval<F: FieldBuffer>(
    sg: &NumericalSemigroup,
    apery: &AperyRelations<F>,
    d_fr: usize,
    eval: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(), Error> {
    let m1 = sg.multiplicity();
    let visible_rows = eval.basis_count().min(sg.horizon_count());
    let live = checked_mul(eval.point_count(), F::BYTES, "apery validation row bytes")?;

    let mut budget = 0usize;
    if m1 == 1 {
        if visible_rows >= 2 {
            charge_bytes(&mut budget, live, "apery x-shift scratch", limits)?;
            let mut tmp = try_vec_with_elem(0u8, live, "apery x-shift scratch")?;
            let x_row = eval.basis_row(1);
            for k in 2..visible_rows {
                ops::mul_elementwise_into::<F>(&mut tmp, eval.basis_row(k - 1), x_row);
                if !ops::is_equal::<F>(&tmp, eval.basis_row(k)) {
                    return Err(Error::InvalidEvaluationTable {
                        reason: "evaluation rows violate x-shift recurrence",
                    });
                }
            }
        }
        return Ok(());
    }

    let x_row = sg
        .index_of(m1)
        .filter(|&idx| idx < visible_rows)
        .map(|idx| eval.basis_row(idx));
    if d_fr >= 3 && x_row.is_none() {
        return Err(Error::InvalidEvaluationTable {
            reason: "evaluation table lacks module variable row for d_FR >= 3",
        });
    }

    // Allocate temporary slab for reconstructed Apéry generators + 5 scratch rows.
    let psi_slab_bytes = checked_mul(m1, live, "apery validation generator slab")?;
    let scratch_bytes = checked_mul(5, live, "apery validation scratch")?;
    charge_bytes(
        &mut budget,
        psi_slab_bytes,
        "apery validation generator slab",
        limits,
    )?;
    charge_bytes(
        &mut budget,
        scratch_bytes,
        "apery validation scratch",
        limits,
    )?;

    let mut psi_slab = try_vec_with_elem(0u8, psi_slab_bytes, "apery validation generator slab")?;
    let mut psi_known = try_vec_with_elem(false, m1, "apery validation known flags")?;
    let mut lhs_buf = try_vec_with_elem(0u8, live, "apery validation lhs")?;
    let mut rhs_buf = try_vec_with_elem(0u8, live, "apery validation rhs")?;
    let mut term_buf = try_vec_with_elem(0u8, live, "apery validation term")?;
    let mut pow_buf = try_vec_with_elem(0u8, live, "apery validation pow")?;
    let mut tmp_buf = try_vec_with_elem(0u8, live, "apery validation tmp")?;

    populate_apery_generators::<F>(
        sg,
        apery,
        d_fr,
        eval,
        visible_rows,
        x_row,
        live,
        &mut psi_slab,
        &mut psi_known,
        &mut lhs_buf,
        &mut term_buf,
        &mut pow_buf,
        &mut tmp_buf,
    )?;

    verify_apery_x_shifts::<F>(sg, eval, visible_rows, x_row, &mut tmp_buf)?;

    // Verify all Apéry pairwise relations whose operands and terms are available
    // (all m1*(m1 - 1)/2 relations when d_fr >= 3).
    verify_apery_pairs::<F>(
        sg,
        apery,
        eval,
        visible_rows,
        x_row,
        &psi_slab,
        &psi_known,
        live,
        &mut lhs_buf,
        &mut rhs_buf,
        &mut term_buf,
        &mut pow_buf,
        &mut tmp_buf,
    )
}

fn populate_apery_generators<F: FieldBuffer>(
    sg: &NumericalSemigroup,
    apery: &AperyRelations<F>,
    d_fr: usize,
    eval: &EvaluationTable<F>,
    visible_rows: usize,
    x_row: Option<&[u8]>,
    live: usize,
    psi_slab: &mut [u8],
    psi_known: &mut [bool],
    lhs_buf: &mut [u8],
    term_buf: &mut [u8],
    pow_buf: &mut [u8],
    tmp_buf: &mut [u8],
) -> Result<(), Error> {
    let m1 = sg.multiplicity();
    let apery_set = sg.apery_set();
    psi_slab[..live].copy_from_slice(eval.basis_row(0));
    psi_known[0] = true;

    let mut order_by_pole = try_reserve_vec(m1 - 1, "apery validation order")?;
    for r in 1..m1 {
        order_by_pole.push(r);
    }
    order_by_pole.sort_unstable_by_key(|&r| apery_set[r]);

    for &r in &order_by_pole {
        let a_r = apery_set[r];
        if let Some(idx) = sg.index_of(a_r).filter(|&i| i < visible_rows) {
            psi_slab[r * live..(r + 1) * live].copy_from_slice(eval.basis_row(idx));
            psi_known[r] = true;
            continue;
        }
        let mut reconstructed = false;
        'pair: for r1 in 1..m1 {
            if !psi_known[r1] || apery_set[r1] >= a_r {
                continue;
            }
            for r2 in r1..m1 {
                if !psi_known[r2] || apery_set[r1] + apery_set[r2] != a_r {
                    continue;
                }
                let rel = apery.relation_terms(r1, r2);
                let tail_ok = rel[1..]
                    .iter()
                    .all(|t| psi_known[t.residue()] && (t.x_power() == 0 || x_row.is_some()));
                if !tail_ok {
                    continue;
                }
                reconstruct_apery_generator::<F>(
                    psi_slab, live, r, r1, r2, rel, x_row, lhs_buf, term_buf, pow_buf, tmp_buf,
                )?;
                psi_known[r] = true;
                reconstructed = true;
                break 'pair;
            }
        }
        if d_fr >= 3 && !reconstructed {
            return Err(Error::InvalidEvaluationTable {
                reason: "unable to reconstruct missing Apery generator for d_FR >= 3",
            });
        }
    }
    Ok(())
}

fn verify_apery_x_shifts<F: FieldBuffer>(
    sg: &NumericalSemigroup,
    eval: &EvaluationTable<F>,
    visible_rows: usize,
    x_row: Option<&[u8]>,
    tmp_buf: &mut [u8],
) -> Result<(), Error> {
    let Some(x_bytes) = x_row else {
        return Ok(());
    };
    let m1 = sg.multiplicity();
    for u in 1..visible_rows {
        let gamma = sg.nongap(u);
        let (_, k) = sg
            .apery_decompose(gamma)
            .ok_or(Error::InvalidEvaluationTable {
                reason: "semigroup nongap failed Apery decomposition",
            })?;
        if k >= 1 {
            let prev_idx = sg
                .index_of(gamma - m1)
                .filter(|&p| p < visible_rows)
                .ok_or(Error::InvalidEvaluationTable {
                    reason: "missing predecessor row for Apery x-shift",
                })?;
            ops::mul_elementwise_into::<F>(tmp_buf, eval.basis_row(prev_idx), x_bytes);
            if !ops::is_equal::<F>(tmp_buf, eval.basis_row(u)) {
                return Err(Error::InvalidEvaluationTable {
                    reason: "evaluation rows violate Apery x-shift relation",
                });
            }
        }
    }
    Ok(())
}

fn reconstruct_apery_generator<F: FieldBuffer>(
    psi_slab: &mut [u8],
    live: usize,
    r: usize,
    r1: usize,
    r2: usize,
    rel: &[AperyTerm<F>],
    x_row: Option<&[u8]>,
    lhs_buf: &mut [u8],
    term_buf: &mut [u8],
    pow_buf: &mut [u8],
    tmp_buf: &mut [u8],
) -> Result<(), Error> {
    let lead = rel[0];
    if lead.residue() != r || lead.x_power() != 0 || lead.coeff().is_zero() {
        return Err(Error::InvalidEvaluationTable {
            reason: "unexpected Apery leading term during generator reconstruction",
        });
    }
    ops::mul_elementwise_into::<F>(
        lhs_buf,
        &psi_slab[r1 * live..(r1 + 1) * live],
        &psi_slab[r2 * live..(r2 + 1) * live],
    );
    for &t in &rel[1..] {
        eval_apery_term_into::<F>(
            term_buf,
            x_row,
            &psi_slab[t.residue() * live..(t.residue() + 1) * live],
            t.x_power(),
            pow_buf,
            tmp_buf,
        )?;
        ops::mul_add::<F>(lhs_buf, t.coeff().neg(), term_buf);
    }
    ops::mul_assign::<F>(lhs_buf, lead.coeff().inv());
    psi_slab[r * live..(r + 1) * live].copy_from_slice(lhs_buf);
    Ok(())
}

fn verify_apery_pairs<F: FieldBuffer>(
    sg: &NumericalSemigroup,
    apery: &AperyRelations<F>,
    eval: &EvaluationTable<F>,
    visible_rows: usize,
    x_row: Option<&[u8]>,
    psi_slab: &[u8],
    psi_known: &[bool],
    live: usize,
    lhs_buf: &mut [u8],
    rhs_buf: &mut [u8],
    term_buf: &mut [u8],
    pow_buf: &mut [u8],
    tmp_buf: &mut [u8],
) -> Result<(), Error> {
    let m1 = sg.multiplicity();
    let apery_set = sg.apery_set();
    for r1 in 1..m1 {
        if !psi_known[r1] {
            continue;
        }
        for r2 in r1..m1 {
            if !psi_known[r2] {
                continue;
            }
            let rel = apery.relation_terms(r1, r2);
            let all_evaluable = rel
                .iter()
                .all(|t| psi_known[t.residue()] && (t.x_power() == 0 || x_row.is_some()));
            if !all_evaluable {
                continue;
            }
            ops::mul_elementwise_into::<F>(
                lhs_buf,
                &psi_slab[r1 * live..(r1 + 1) * live],
                &psi_slab[r2 * live..(r2 + 1) * live],
            );
            rhs_buf.fill(0);
            for &t in rel {
                let term_order = checked_add(
                    apery_set[t.residue()],
                    checked_mul(t.x_power(), m1, "apery validation term order")?,
                    "apery validation term order",
                )?;
                if let Some(idx) = sg.index_of(term_order).filter(|&i| i < visible_rows) {
                    ops::mul_add::<F>(rhs_buf, t.coeff(), eval.basis_row(idx));
                } else {
                    eval_apery_term_into::<F>(
                        term_buf,
                        x_row,
                        &psi_slab[t.residue() * live..(t.residue() + 1) * live],
                        t.x_power(),
                        pow_buf,
                        tmp_buf,
                    )?;
                    ops::mul_add::<F>(rhs_buf, t.coeff(), term_buf);
                }
            }
            if !ops::is_equal::<F>(lhs_buf, rhs_buf) {
                return Err(Error::InvalidEvaluationTable {
                    reason: "evaluation table violates Apery algebra relations",
                });
            }
        }
    }
    Ok(())
}

fn validate_csr_eval<F: FieldBuffer>(
    algebra: &SemigroupAlgebra<F>,
    eval: &EvaluationTable<F>,
    limits: Limits,
) -> Result<(), Error> {
    let visible_rows = eval.basis_count().min(algebra.horizon_count());
    let live = checked_mul(eval.point_count(), F::BYTES, "csr validation row bytes")?;
    let mut budget = 0usize;
    charge_bytes(
        &mut budget,
        checked_mul(2, live, "csr validation scratch")?,
        "csr validation scratch",
        limits,
    )?;
    let mut lhs_buf = try_vec_with_elem(0u8, live, "csr validation lhs")?;
    let mut rhs_buf = try_vec_with_elem(0u8, live, "csr validation rhs")?;

    for (slot, &gen_idx) in algebra.generator_basis_indices().iter().enumerate() {
        if gen_idx >= visible_rows {
            continue;
        }
        let gen_row = eval.basis_row(gen_idx);
        for partner_i in 0..visible_rows {
            let Some((t_idx, t_coeff)) = algebra.generator_product(slot, partner_i) else {
                continue;
            };
            if t_idx.is_empty() || t_idx.iter().any(|&idx| idx >= visible_rows) {
                continue;
            }
            ops::mul_elementwise_into::<F>(&mut lhs_buf, gen_row, eval.basis_row(partner_i));
            rhs_buf.fill(0);
            for (&idx, &c) in t_idx.iter().zip(t_coeff.iter()) {
                ops::mul_add::<F>(&mut rhs_buf, c, eval.basis_row(idx));
            }
            if !ops::is_equal::<F>(&lhs_buf, &rhs_buf) {
                return Err(Error::InvalidEvaluationTable {
                    reason: "evaluation table violates generator CSR product relations",
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use order_domain::error::Error as OrderDomainError;

    use super::map_od_error;
    use crate::error::Error;

    #[test]
    fn map_od_error_preserves_variants() {
        assert_eq!(
            map_od_error(&OrderDomainError::GeometryOverflow { resource: "x" }),
            Error::GeometryOverflow { resource: "x" }
        );
        assert_eq!(
            map_od_error(&OrderDomainError::ReserveFailed { bytes: 8 }),
            Error::ReserveFailed { bytes: 8 }
        );
        assert_eq!(
            map_od_error(&OrderDomainError::ResourceLimit {
                resource: "r",
                required: 5,
                limit: 3,
            }),
            Error::ResourceLimit {
                resource: "r",
                required: 5,
                limit: 3,
            }
        );
        assert_eq!(
            map_od_error(&OrderDomainError::InvalidCheckMask { reason: "m" }),
            Error::InvalidCheckMask { reason: "m" }
        );
        assert_eq!(
            map_od_error(&OrderDomainError::InvalidEvaluationTable { reason: "e" }),
            Error::InvalidEvaluationTable { reason: "e" }
        );
        assert!(matches!(
            map_od_error(&OrderDomainError::InvalidSemigroup { reason: "s" }),
            Error::GeometryOverflow { .. }
        ));
    }
}
