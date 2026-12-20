//! Coverage of `Error` Display/Eq, `outcome` traits/getters, `MonomialBasis` traits,
//! `Limits` byte-budget rejection sweeps, invalid evaluation tables, and edge paths.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use fengrao_engine::error::Error;
use fengrao_engine::matrix;
use fengrao_engine::monomial;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::Polynomial as BinaryPoly;
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::{AffineQuotient, GroebnerBasis};
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type F2 = FiniteField<2, 1, Residue>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;
type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type CellSpec<'a, F> = Option<(usize, Elem<F>, &'a [(u32, Elem<F>)])>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

#[test]
fn error_display_and_outcome_traits_cover_all_variants() {
    let errors = [
        Error::GeometryOverflow { resource: "table" },
        Error::ReserveFailed { bytes: 4096 },
        Error::ResourceLimit {
            resource: "horizon",
            required: 20,
            limit: 10,
        },
        Error::InsufficientHorizon {
            required: 12,
            available: 8,
        },
        Error::InvalidCheckMask { reason: "bad mask" },
        Error::InvalidEvaluationTable { reason: "bad eval" },
        Error::TooManyErasures {
            count: 9,
            max_erasures: 4,
        },
        Error::DecodingFailed,
    ];
    for err in &errors {
        let text = format!("{err}");
        assert_ne!(text, "");
        let dbg = format!("{err:?}");
        assert_ne!(dbg, "");
        assert_eq!(err, &err.clone());
        let dyn_err: &dyn core::error::Error = err;
        assert!(dyn_err.source().is_none());
    }

    // Outcome (`Completion`, `DecodeOutcome`, `DecodeReport`) + `MonomialBasis` traits & getters.
    let od = OdLimits::default();
    let lim = Limits::default();
    let q = AffineQuotient::<F5, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q");
    let mut pts = Vec::new();
    for x in 0..5u128 {
        for y in 0..5u128 {
            pts.push([
                Elem::<F5>::from_index(x).expect("x"),
                Elem::<F5>::from_index(y).expect("y"),
            ]);
        }
    }
    let eval = EvaluationTable::from_affine_points(&q, &pts, od).expect("eval");
    let checks = q.grid().hyperbolic_check_mask(7).expect("hyp");
    let comp = monomial::Completer::new(q.clone(), checks.clone(), lim).expect("comp");
    let mut cws = comp.workspace().expect("cws");
    assert_ne!(format!("{comp:?}"), "");
    assert_ne!(format!("{cws:?}"), "");

    let mut elems = vec![Elem::<F5>::ZERO; 25];
    elems[2] = Elem::<F5>::from_index(3).expect("e");
    elems[14] = Elem::<F5>::from_index(4).expect("e");
    let word = pack_word::<F5>(&elems);
    let syn: Vec<Elem<F5>> = checks
        .known_indices()
        .iter()
        .map(|&idx| ops::dot_product::<F5>(eval.basis_row(idx), &word))
        .collect();

    let (compl, basis) = comp.synthesize_into(&syn, &mut cws).expect("synth");
    assert!(!compl.is_empty());
    assert_eq!(compl.len(), 25);
    assert_eq!(compl, compl.clone());
    assert_ne!(format!("{compl:?}"), "");

    assert!(!basis.is_empty());
    assert_ne!(basis.len(), 0);
    assert_eq!(basis, basis.clone());
    assert_ne!(format!("{basis:?}"), "");
    let _ = basis.leading_monomial(0);
    let _ = basis.terms(0);

    let dec = monomial::Decoder::new(q, checks, eval, lim).expect("dec");
    let mut dws = dec.workspace().expect("dws");
    assert_ne!(format!("{dec:?}"), "");
    assert_ne!(format!("{dws:?}"), "");

    // Pure-erasure post-BMS path (`t_max(U) > 0` so BMS runs, finds 0 unflagged errors, then solves erasures).
    let mut pure_er_word = word.clone();
    let out = dec
        .decode_with_erasures_into(&mut pure_er_word, &[2, 14], &mut dws)
        .expect("pure erasure post-BMS");
    assert_eq!(out, out.clone());
    assert_ne!(format!("{out:?}"), "");
    assert_eq!(out.positions(), &[2, 14]);
    assert_eq!(out.error_count(), 2);
    assert_eq!(out.unflagged_errors(), 0);
    assert_eq!(out.erasures(), 2);
    assert_eq!(out.report().error_count(), 2);
    assert_eq!(out.report().unflagged_errors(), 0);
    assert_eq!(out.report().erasures(), 2);
    assert!(pure_er_word.iter().all(|&b| b == 0));

    // Also test pure-erasure post-BMS when an erased coordinate has 0 actual error magnitude!
    let mut partial_er_word = word;
    let out2 = dec
        .decode_with_erasures_into(&mut partial_er_word, &[0, 2, 14], &mut dws)
        .expect("pure erasure with zero erased lane");
    assert_eq!(out2.positions(), &[2, 14]);
    assert_eq!(out2.unflagged_errors(), 0);
    assert_eq!(out2.erasures(), 3);
}

#[test]
fn workspace_and_constructor_byte_budget_sweeps_across_all_engines() {
    let od = OdLimits::default();
    let generous = Limits::default();

    // 1. Monomial Completer & Decoder byte-budget sweep.
    let q = AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q");
    let mut pts = Vec::new();
    for x in 0..7u128 {
        for y in 0..7u128 {
            pts.push([
                Elem::<F7>::from_index(x).expect("x"),
                Elem::<F7>::from_index(y).expect("y"),
            ]);
        }
    }
    let eval_m = EvaluationTable::from_affine_points(&q, &pts, od).expect("eval m");
    let checks_m = q.grid().hyperbolic_check_mask(7).expect("hyp");

    for bytes in (0..=16_384).step_by(64) {
        let tight = Limits::default().with_max_workspace_bytes(bytes);
        if let Ok(c) = monomial::Completer::new(q.clone(), checks_m.clone(), tight) {
            let _ = c.workspace();
        }
        if let Ok(d) = monomial::Decoder::new(q.clone(), checks_m.clone(), eval_m.clone(), tight) {
            let _ = d.workspace();
        }
    }
    assert!(matches!(
        monomial::Completer::new(
            q.clone(),
            checks_m.clone(),
            Limits::default().with_max_horizon(10)
        ),
        Err(Error::ResourceLimit { .. })
    ));

    // 2. Matrix WB & WWB Completer & Decoder byte-budget sweep + Debug.
    let tbl_wb = OrderTable::from_quotient_with_shape(&q, 10, 10, 49, od).expect("tbl wb");
    let known_wb: Vec<usize> = (0..49).filter(|&u| tbl_wb.nu(u) < 7).collect();
    let ch_wb = CheckMask::from_indices(49, &known_wb).expect("ch wb");
    for bytes in (0..=32_768).step_by(128) {
        let tight = Limits::default().with_max_workspace_bytes(bytes);
        if let Ok(c) = matrix::Completer::new(tbl_wb.clone(), ch_wb.clone(), tight) {
            let _ = c.workspace();
        }
        if let Ok(d) = matrix::Decoder::new(tbl_wb.clone(), ch_wb.clone(), eval_m.clone(), tight) {
            let _ = d.workspace();
        }
    }

    let one = Elem::<F5>::ONE;
    let wwb_cells: Vec<CellSpec<'_, F5>> = vec![
        Some((0, one, &[])),
        Some((1, one, &[])),
        Some((2, one, &[])),
        Some((3, one, &[])),
        None,
        Some((2, one, &[])),
        Some((3, one, &[])),
        None,
        None,
        Some((3, one, &[])),
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let tbl_wwb = OrderTable::from_cells(4, 4, 4, &wwb_cells, od).expect("wwb");
    let ch_wwb = CheckMask::from_indices(4, &[0, 1, 2]).expect("ch wwb");
    let rows_f5: Vec<Vec<Elem<F5>>> = (0..4)
        .map(|deg| {
            (0..4u128)
                .map(|i| {
                    let p = Elem::<F5>::from_index(i).expect("p");
                    let mut v = Elem::<F5>::ONE;
                    for _ in 0..deg {
                        v = v.mul(p);
                    }
                    v
                })
                .collect()
        })
        .collect();
    let slices_f5: Vec<&[Elem<F5>]> = rows_f5.iter().map(Vec::as_slice).collect();
    let eval_f5 = EvaluationTable::from_rows(&slices_f5, od).expect("eval f5");
    for bytes in (0..=8_192).step_by(32) {
        let tight = Limits::default().with_max_workspace_bytes(bytes);
        if let Ok(c) = matrix::Completer::new(tbl_wwb.clone(), ch_wwb.clone(), tight) {
            let _ = c.workspace();
        }
        if let Ok(d) = matrix::Decoder::new(tbl_wwb.clone(), ch_wwb.clone(), eval_f5.clone(), tight)
        {
            let _ = d.workspace();
        }
    }
    let mat_wwb_comp = matrix::Completer::new(tbl_wwb, ch_wwb, generous).expect("wwb comp");
    let wwb_ws = mat_wwb_comp.workspace().expect("wwb ws");
    assert_ne!(format!("{wwb_ws:?}"), "");

    // 3. Semigroup Apéry & General CSR byte-budget sweep + Debug.
    let one4 = Elem::<Gf4>::ONE;
    let sg = NumericalSemigroup::new(&[2, 3], 12, od).expect("sg");
    let rels = AperyRelations::<Gf4>::new(
        &sg,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 3, one4), AperyTerm::new(1, 0, one4)],
        )],
        od,
    )
    .expect("rels");
    let alg_ap = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg ap");
    let alg_csr = alg_ap.to_general_algebra(od).expect("alg csr");
    let ch_h = CheckMask::from_indices(12, &[0, 1, 2, 3, 4, 5, 6]).expect("ch h");

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for xi in 0..4u128 {
        let x = Elem::<Gf4>::from_index(xi).expect("x");
        let x3 = x.mul(x).mul(x);
        for yi in 0..4u128 {
            let y = Elem::<Gf4>::from_index(yi).expect("y");
            if y.mul(y).add(y) == x3 {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    let eval_h = EvaluationTable::from_apery_values(&alg_ap, &xs, &[&ys], od).expect("eval h");

    for bytes in (0..=8_192).step_by(32) {
        let tight = Limits::default().with_max_workspace_bytes(bytes);
        if let Ok(c) = semigroup::Completer::new(alg_ap.clone(), ch_h.clone(), tight) {
            let _ = c.workspace();
        }
        if let Ok(d) = semigroup::Decoder::new(alg_ap.clone(), ch_h.clone(), eval_h.clone(), tight)
        {
            let _ = d.workspace();
        }
        if let Ok(c) = semigroup::Completer::new(alg_csr.clone(), ch_h.clone(), tight) {
            let _ = c.workspace();
        }
        if let Ok(d) = semigroup::Decoder::new(alg_csr.clone(), ch_h.clone(), eval_h.clone(), tight)
        {
            let _ = d.workspace();
        }
    }
    let csr_comp = semigroup::Completer::new(alg_csr, ch_h, generous).expect("csr comp");
    let csr_ws = csr_comp.workspace().expect("csr ws");
    assert_ne!(format!("{csr_comp:?}"), "");
    assert_ne!(format!("{csr_ws:?}"), "");
}

#[test]
fn invalid_evaluation_tables_rejected_across_all_three_engines() {
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. Semigroup genus 0 corrupted x-shift row
    let sg0 = NumericalSemigroup::new(&[1], 6, od).expect("sg0");
    let rels0 = AperyRelations::<F7>::new(&sg0, &[], od).expect("rels0");
    let alg0 = SemigroupAlgebra::from_apery(sg0, rels0, od).expect("alg0");
    let ch0 = CheckMask::contiguous(6).expect("ch0");
    let bad_rows: Vec<Vec<Elem<F7>>> = (0..6)
        .map(|deg| {
            (0..6u128)
                .map(|i| {
                    let p = Elem::<F7>::from_index(i).expect("p");
                    let mut v = Elem::<F7>::ONE;
                    for _ in 0..deg {
                        v = v.mul(p);
                    }
                    if deg == 3 && i == 2 {
                        v.add(Elem::<F7>::ONE)
                    } else {
                        v
                    }
                })
                .collect()
        })
        .collect();
    let slices0: Vec<&[Elem<F7>]> = bad_rows.iter().map(Vec::as_slice).collect();
    let bad_eval0 = EvaluationTable::from_rows(&slices0, od).expect("bad eval0");
    assert!(matches!(
        semigroup::Decoder::new(alg0.clone(), ch0.clone(), bad_eval0.clone(), lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));
    let alg0_csr = alg0.to_general_algebra(od).expect("csr0");
    assert!(matches!(
        semigroup::Decoder::new(alg0_csr, ch0, bad_eval0, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 2. Semigroup Apéry positive genus corrupted constant row + corrupted Apéry relation
    let one4 = Elem::<Gf4>::ONE;
    let sg_h = NumericalSemigroup::new(&[2, 3], 12, od).expect("sg h");
    let rels_h = AperyRelations::<Gf4>::new(
        &sg_h,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 3, one4), AperyTerm::new(1, 0, one4)],
        )],
        od,
    )
    .expect("rels h");
    let alg_h = SemigroupAlgebra::from_apery(sg_h, rels_h, od).expect("alg h");
    let ch_h = CheckMask::from_indices(12, &[0, 1, 2, 3, 4, 5, 6]).expect("ch h");
    let bad_h_rows = vec![vec![Elem::<Gf4>::ONE; 8]; 12];
    let bad_h_slices: Vec<&[Elem<Gf4>]> = bad_h_rows.iter().map(Vec::as_slice).collect();
    let bad_h_eval = EvaluationTable::from_rows(&bad_h_slices, od).expect("bad h eval");
    assert!(matches!(
        semigroup::Decoder::new(alg_h.clone(), ch_h.clone(), bad_h_eval, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 3. Monomial corrupted constant row & corrupted multiplicative row & corrupted ideal relation
    let q = AffineQuotient::<F5, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q");
    let ch_m = q.grid().hyperbolic_check_mask(7).expect("hyp");
    let mut bad_m_rows = vec![vec![Elem::<F5>::ZERO; 25]; 25];
    bad_m_rows[0][0] = Elem::<F5>::from_index(2).expect("2");
    let bad_m_slices: Vec<&[Elem<F5>]> = bad_m_rows.iter().map(Vec::as_slice).collect();
    let bad_m_eval = EvaluationTable::from_rows(&bad_m_slices, od).expect("bad m");
    assert!(matches!(
        monomial::Decoder::new(q.clone(), ch_m.clone(), bad_m_eval, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Valid constant row, invalid degree-2 product row
    let mut bad_m2_rows = vec![vec![Elem::<F5>::ONE; 25]; 25];
    bad_m2_rows[1][0] = Elem::<F5>::from_index(2).expect("2");
    bad_m2_rows[2][0] = Elem::<F5>::from_index(3).expect("3");
    bad_m2_rows[3][0] = Elem::<F5>::from_index(1).expect("wrong");
    let bad_m2_slices: Vec<&[Elem<F5>]> = bad_m2_rows.iter().map(Vec::as_slice).collect();
    let bad_m2_eval = EvaluationTable::from_rows(&bad_m2_slices, od).expect("bad m2");
    assert!(matches!(
        monomial::Decoder::new(q, ch_m, bad_m2_eval, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 4. Matrix corrupted product expansion & non-spanning evaluation table
    let tbl = OrderTable::from_semigroup(&alg0, od).expect("tbl");
    let ch_t = CheckMask::from_indices(6, &[0, 1, 2, 3]).expect("ch t");
    let bad_t_rows = vec![vec![Elem::<F7>::ONE; 6]; 6];
    let bad_t_slices: Vec<&[Elem<F7>]> = bad_t_rows.iter().map(Vec::as_slice).collect();
    let bad_t_eval = EvaluationTable::from_rows(&bad_t_slices, od).expect("bad t");
    assert!(matches!(
        matrix::Decoder::new(tbl, ch_t, bad_t_eval, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));
}

#[test]
fn truncated_apery_generator_reconstruction_wwb_zero_radius_and_out_of_radius_edges() {
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. Semigroup <3, 4> (g = 3, Apéry set {0, 4, 8} with non-minimal a_2 = 8 = 4 + 4!)
    // Curve y^3 = x^4 + x over GF(7) with shifted generator psi_2 = y^2 - x so that
    // psi_1 * psi_1 = psi_2 + x * psi_0 has a nonzero lower term (`rel[1..]`) during reconstruction!
    let one7 = Elem::<F7>::ONE;
    let neg_one7 = one7.neg();
    let sg34 = NumericalSemigroup::new(&[3, 4], 16, od).expect("sg34");
    // Apéry generators: psi_0 = 1 (0), psi_1 = y (4), psi_2 = y^2 - x (8).
    // Relations:
    //   psi_1 * psi_1 = y^2 = psi_2 + x * psi_0
    //   psi_1 * psi_2 = y^3 - x*y = (x^4 + x) - x*y = x^4*psi_0 + x*psi_0 - x*psi_1
    //   psi_2 * psi_2 = (y^2 - x)^2 = y^4 - 2*x*y^2 + x^2
    //                 = y*(x^4 + x) - 2*x*(psi_2 + x) + x^2
    //                 = x^4*psi_1 + x*psi_1 - 2*x*psi_2 - x^2*psi_0
    let two7 = Elem::<F7>::from_index(2).expect("2");
    let rels34 = AperyRelations::<F7>::new(
        &sg34,
        &[
            (
                1,
                1,
                &[AperyTerm::new(2, 0, one7), AperyTerm::new(0, 1, one7)],
            ),
            (
                1,
                2,
                &[
                    AperyTerm::new(0, 4, one7),
                    AperyTerm::new(1, 1, neg_one7),
                    AperyTerm::new(0, 1, one7),
                ],
            ),
            (
                2,
                2,
                &[
                    AperyTerm::new(1, 4, one7),
                    AperyTerm::new(2, 1, two7.neg()),
                    AperyTerm::new(1, 1, one7),
                    AperyTerm::new(0, 2, neg_one7),
                ],
            ),
        ],
        od,
    )
    .expect("rels34");
    let alg34 = SemigroupAlgebra::from_apery(sg34.clone(), rels34, od).expect("alg34");
    // Collect rational affine points of y^3 = x^4 + x over F_7.
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for xi in 0..7u128 {
        let x = Elem::<F7>::from_index(xi).expect("x");
        let rhs = x.mul(x).mul(x).mul(x).add(x);
        for yi in 0..7u128 {
            let y = Elem::<F7>::from_index(yi).expect("y");
            if y.mul(y).mul(y) == rhs {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    let psi2s: Vec<Elem<F7>> = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| y.mul(y).sub(x))
        .collect();
    let full_eval34 =
        EvaluationTable::from_apery_values(&alg34, &xs, &[&ys, &psi2s], od).expect("full eval34");
    // Build a truncated evaluation table containing ONLY rows 0..5 (nongaps 0, 3, 4, 6, 7),
    // intentionally OMITTING row 5 (nongap 8 = psi_2)!
    let idx_8 = sg34.index_of(8).expect("8");
    assert_eq!(idx_8, 5);
    let mut trunc_rows: Vec<Vec<Elem<F7>>> = Vec::with_capacity(5);
    for r in 0..5 {
        let mut row = Vec::with_capacity(xs.len());
        for k in 0..xs.len() {
            row.push(full_eval34.eval_at(r, k));
        }
        trunc_rows.push(row);
    }
    let trunc_slices: Vec<&[Elem<F7>]> = trunc_rows.iter().map(Vec::as_slice).collect();
    let trunc_eval34 = EvaluationTable::from_rows(&trunc_slices, od).expect("trunc eval34");
    // Check mask on indices {0, 1, 2, 3, 4} (nongaps 0, 3, 4, 6, 7) has d_FR >= 3 (unknown 8 has nu=3)!
    let ch34 = CheckMask::from_indices(16, &[0, 1, 2, 3, 4]).expect("ch34");
    let dec34 = semigroup::Decoder::new(alg34.clone(), ch34.clone(), trunc_eval34.clone(), lim)
        .expect("reconstructed missing non-minimal Apery generator");
    assert!(dec34.designed_distance() >= 3);
    let mut ws34 = dec34.workspace().expect("ws34");
    // Decode 1 unflagged error using reconstructed Apéry relation validation!
    let mut e34 = vec![Elem::<F7>::ZERO; xs.len()];
    e34[1] = Elem::<F7>::from_index(5).expect("5");
    let mut w34 = pack_word::<F7>(&e34);
    let out34 = dec34.decode_into(&mut w34, &mut ws34).expect("dec34");
    assert_eq!(out34.positions(), &[1]);
    assert_eq!(out34.magnitudes(), &[Elem::<F7>::from_index(5).expect("5")]);

    // Also test `TooManyErasures` on `decode_syndromes_with_erasures_into`!
    let syn34 = vec![Elem::<F7>::ZERO; ch34.check_count()];
    let too_many: Vec<usize> = (0..=dec34.max_erasures()).collect();
    assert!(matches!(
        dec34.decode_syndromes_with_erasures_into(&syn34, &too_many, &mut ws34),
        Err(Error::TooManyErasures { .. })
    ));

    // Also test corrupted truncated eval (breaking psi_1 * psi_2 relation after reconstructing psi_2).
    let mut bad_trunc_rows = trunc_rows;
    bad_trunc_rows[2][0] = bad_trunc_rows[2][0].add(one7);
    let bad_trunc_slices: Vec<&[Elem<F7>]> = bad_trunc_rows.iter().map(Vec::as_slice).collect();
    let bad_trunc_eval = EvaluationTable::from_rows(&bad_trunc_slices, od).expect("bad trunc");
    assert!(matches!(
        semigroup::Decoder::new(alg34, ch34, bad_trunc_eval, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 2. General CSR insufficient horizon: both `u_min >= conductor` and `u_min < conductor`!
    let sg_short = NumericalSemigroup::new(&[2, 3], 6, od).expect("sg short");
    let one4 = Elem::<Gf4>::ONE;
    let rels_short = AperyRelations::<Gf4>::new(
        &sg_short,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 3, one4), AperyTerm::new(1, 0, one4)],
        )],
        od,
    )
    .expect("rels short");
    let alg_short_csr = SemigroupAlgebra::from_apery(sg_short, rels_short, od)
        .expect("alg short")
        .to_general_algebra(od)
        .expect("csr short");
    let ch_short = CheckMask::contiguous(6).expect("ch short");
    assert!(matches!(
        semigroup::Completer::new(alg_short_csr, ch_short, lim),
        Err(Error::InsufficientHorizon { .. })
    ));

    // Semigroup <5, 6, 7> (Apéry set {0, 6, 7, 13, 14}, conductor = 10, g = 6):
    // short horizon 4 has u_min < conductor!
    let sg567 = NumericalSemigroup::new(&[5, 6, 7], 4, od).expect("sg567");
    let rels567 = AperyRelations::<F7>::new(
        &sg567,
        &[
            (1, 1, &[AperyTerm::new(2, 1, one7)]),
            (1, 2, &[AperyTerm::new(3, 0, one7)]),
            (1, 3, &[AperyTerm::new(4, 1, one7)]),
            (1, 4, &[AperyTerm::new(0, 4, one7)]),
            (2, 2, &[AperyTerm::new(4, 0, one7)]),
            (2, 3, &[AperyTerm::new(0, 4, one7)]),
            (2, 4, &[AperyTerm::new(1, 3, one7)]),
            (3, 3, &[AperyTerm::new(1, 4, one7)]),
            (3, 4, &[AperyTerm::new(2, 4, one7)]),
            (4, 4, &[AperyTerm::new(3, 3, one7)]),
        ],
        od,
    )
    .expect("rels567");
    let alg567_csr = SemigroupAlgebra::from_apery(sg567, rels567, od)
        .expect("alg567")
        .to_general_algebra(od)
        .expect("csr567");
    let ch567 = CheckMask::from_indices(4, &[0, 1, 2]).expect("ch567");
    assert!(matches!(
        semigroup::Completer::new(alg567_csr, ch567, lim),
        Err(Error::InsufficientHorizon { .. })
    ));

    // Also verify `matrix::Decoder::decode_syndromes_with_erasures_into` TooManyErasures
    // + fine-grained `monomial::Decoder::workspace` budget sweep on compact F_5^2.
    let q5 = AffineQuotient::<F5, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q5");
    let mut pts5 = Vec::new();
    for x in 0..5u128 {
        for y in 0..5u128 {
            pts5.push([
                Elem::<F5>::from_index(x).expect("x"),
                Elem::<F5>::from_index(y).expect("y"),
            ]);
        }
    }
    let eval5 = EvaluationTable::from_affine_points(&q5, &pts5, od).expect("eval5");
    let ch5 = q5.grid().hyperbolic_check_mask(7).expect("ch5");
    let dec5 = monomial::Decoder::new(q5, ch5, eval5, lim).expect("dec5");
    for bytes in (0..=4096).step_by(16) {
        let tight = Limits::default().with_max_workspace_bytes(bytes);
        if let Ok(d) = monomial::Decoder::new(
            dec5.quotient().clone(),
            dec5.check_mask().clone(),
            dec5.evaluation_table().clone(),
            tight,
        ) {
            let _ = d.workspace();
        }
    }

    // Matrix `decode_syndromes_with_erasures_into` TooManyErasures + out-of-order merge_sorted_unique
    let sg_rs = NumericalSemigroup::new(&[1], 6, od).expect("rs");
    let alg_rs = SemigroupAlgebra::from_apery(
        sg_rs.clone(),
        AperyRelations::<F7>::new(&sg_rs, &[], od).expect("r"),
        od,
    )
    .expect("alg rs");
    let xs_rs: Vec<Elem<F7>> = (0..6u128)
        .map(|i| Elem::<F7>::from_index(i).expect("i"))
        .collect();
    let eval_rs = EvaluationTable::from_apery_values(&alg_rs, &xs_rs, &[], od).expect("eval rs");
    let tbl_rs = OrderTable::from_semigroup(&alg_rs, od).expect("tbl rs");
    let ch_rs = CheckMask::from_indices(6, &[0, 1, 2, 3]).expect("ch rs");
    let dec_rs = matrix::Decoder::new(tbl_rs, ch_rs, eval_rs, lim).expect("dec rs");
    let mut ws_rs = dec_rs.workspace().expect("ws rs");
    assert!(matches!(
        dec_rs.decode_syndromes_with_erasures_into(
            &[Elem::<F7>::ZERO; 4],
            &[0, 1, 2, 3, 4],
            &mut ws_rs
        ),
        Err(Error::TooManyErasures { .. })
    ));
    let mut w_rs = pack_word::<F7>(&[
        Elem::<F7>::ZERO,
        one7,
        Elem::<F7>::ZERO,
        Elem::<F7>::ZERO,
        one7,
        Elem::<F7>::ZERO,
    ]);
    let out_rs = dec_rs
        .decode_with_erasures_into(&mut w_rs, &[4], &mut ws_rs)
        .expect("merge sorted");
    assert_eq!(out_rs.positions(), &[1, 4]);

    // 3. WWB `matrix::Completer` with `CheckMask::empty()` (`t_cap == 0`, exercises WwbScratch empty path)
    let one5 = Elem::<F5>::ONE;
    let wwb_cells: Vec<CellSpec<'_, F5>> = vec![
        Some((0, one5, &[])),
        Some((1, one5, &[])),
        Some((2, one5, &[])),
        Some((3, one5, &[])),
        None,
        Some((2, one5, &[])),
        Some((3, one5, &[])),
        None,
        None,
        Some((3, one5, &[])),
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let tbl_wwb = OrderTable::from_cells(4, 4, 4, &wwb_cells, od).expect("wwb");
    let wwb_empty_comp =
        matrix::Completer::new(tbl_wwb, CheckMask::empty(), lim).expect("wwb empty comp");
    assert_eq!(wwb_empty_comp.designed_distance(), 1);
    let mut wwb_empty_ws = wwb_empty_comp.workspace().expect("wwb empty ws");
    let c0 = wwb_empty_comp
        .complete_syndromes_into(&[], &mut wwb_empty_ws)
        .expect("empty ok");
    assert_eq!(c0.len(), 4);

    // 4. Monomial `Limits::max_horizon` hit during exterior-stage collection + out-of-radius BMS rejection sweep
    let q2 = AffineQuotient::<F2, 4>::field_equations(MonomialOrder::GradedLex, od).expect("q2");
    let ch2 = q2.grid().reed_muller_check_mask(2).expect("rm2");
    assert!(matches!(
        monomial::Completer::new(q2, ch2, Limits::default().with_max_horizon(17)),
        Err(Error::ResourceLimit { .. })
    ));

    let q7 = AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q7");
    let ch7 = q7.grid().hyperbolic_check_mask(7).expect("hyp7");
    let comp7 = monomial::Completer::new(q7, ch7.clone(), lim).expect("comp7");
    let mut ws7 = comp7.workspace().expect("ws7");
    // Exercise out-of-radius BMS failure branches with synthetic inconsistent syndromes.
    for seed in 1u128..16 {
        let mut syn = vec![Elem::<F7>::ZERO; ch7.check_count()];
        for (i, slot) in syn.iter_mut().enumerate() {
            let v = ((i as u128 + 1).wrapping_mul(seed * 3 + 1) + (i as u128 * i as u128)) % 7;
            *slot = Elem::<F7>::from_index(v).expect("v");
        }
        let _ = comp7.complete_syndromes_into(&syn, &mut ws7);
    }

    // 5. Monomial Groebner-basis ideal relation violation (`y^2 + y - x^3 == 0` over GF(4), off-curve point)
    let g_curve = SparsePolynomial::<Gf4, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([0, 2]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([0, 1]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([3, 0]),
            coefficient: one4,
        },
    ]);
    let g_x4 = SparsePolynomial::<Gf4, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([4, 0]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([1, 0]),
            coefficient: one4,
        },
    ]);
    let gb = GroebnerBasis::from_generators(MonomialOrder::Weighted([2, 3]), &[g_curve, g_x4], od)
        .expect("gb");
    let q_gb = AffineQuotient::from_groebner(gb, od).expect("q_gb");
    // Build raw rows for off-curve point (x = 1, y = 0), which satisfies monomial
    // multiplicativity (1, x, y, x^2, xy, ...) but violates y^2 + y + x^3 == 0!
    let mut off_rows: Vec<Vec<Elem<Gf4>>> = Vec::with_capacity(q_gb.grid().len());
    for i in 0..q_gb.grid().len() {
        let exps = q_gb.grid().monomial(i).exponents();
        let val = if exps[1] == 0 {
            one4
        } else {
            Elem::<Gf4>::ZERO
        };
        off_rows.push(vec![val]);
    }
    let off_slices: Vec<&[Elem<Gf4>]> = off_rows.iter().map(Vec::as_slice).collect();
    let bad_gb_eval = EvaluationTable::from_rows(&off_slices, od).expect("off eval");
    let ch_gb = CheckMask::contiguous(q_gb.grid().len()).expect("ch gb");
    assert!(matches!(
        monomial::Decoder::new(q_gb, ch_gb, bad_gb_eval, lim),
        Err(Error::InvalidEvaluationTable { .. })
    ));
}
