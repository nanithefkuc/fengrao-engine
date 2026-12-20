//! Fail-closed backend tier verification and cross-field SIMD parity tests (`K3`).
//!
//! When `FENGRAO_ENGINE_REQUIRE_TIER` is set, asserts that `fgf` (and
//! `fengrao_engine::internals` when enabled) resolves the exact requested SIMD
//! tier rather than silently downgrading.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(clippy::similar_names, clippy::cast_possible_truncation)]

use fengrao_engine::matrix;
use fengrao_engine::monomial;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::{AES, Polynomial as BinaryPoly, Rijndael16};
use fgf::extension::{Extension, QuadMersenne31};
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;

type Gf8 = FiniteField<2, 8, BinaryPoly<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type F17 = FiniteField<17, 1, Residue>;
type F5 = FiniteField<5, 1, Residue>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

fn eval_rs<F: FieldBuffer>(points: &[Elem<F>], horizon: usize) -> EvaluationTable<F> {
    let mut rows: Vec<Vec<Elem<F>>> = Vec::with_capacity(horizon);
    for deg in 0..horizon {
        let mut row = Vec::with_capacity(points.len());
        for &p in points {
            let mut val = Elem::<F>::ONE;
            for _ in 0..deg {
                val = val.mul(p);
            }
            row.push(val);
        }
        rows.push(row);
    }
    let slices: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
    EvaluationTable::from_rows(&slices, OdLimits::default()).expect("rs eval table")
}

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::Backend;

    #[cfg(feature = "internals")]
    {
        use fengrao_engine::internals::{
            active_backend, active_backend_for, active_tier_name, active_tier_name_for,
        };

        assert_eq!(active_backend(), fgf::backend());
        assert_eq!(active_tier_name(), fgf::backend().name());
        assert_eq!(active_backend_for::<Gf8>(), fgf::backend_for::<Gf8>());
        assert_eq!(active_backend_for::<Gf16>(), fgf::backend_for::<Gf16>());
        assert_eq!(
            active_tier_name_for::<Mersenne31>(),
            fgf::backend_for::<Mersenne31>().name()
        );
        assert_eq!(
            active_backend_for::<Goldilocks>(),
            fgf::backend_for::<Goldilocks>()
        );
        assert_eq!(
            active_backend_for::<QuadMersenne31>(),
            fgf::backend_for::<QuadMersenne31>()
        );
    }

    let Ok(requested) = std::env::var("FENGRAO_ENGINE_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown FENGRAO_ENGINE_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8>(),
        tier,
        "Gf8 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );

    let expected_prime = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Mersenne31>(),
        expected_prime,
        "Mersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Mersenne31>().name(),
        expected_prime.name()
    );
    assert_eq!(
        fgf::backend_for::<Goldilocks>(),
        expected_prime,
        "Goldilocks resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Goldilocks>().name(),
        expected_prime.name()
    );
    assert_eq!(
        fgf::backend_for::<QuadMersenne31>(),
        expected_prime,
        "QuadMersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<QuadMersenne31>().name(),
        expected_prime.name()
    );
}

#[cfg(all(not(feature = "simd"), feature = "internals"))]
#[test]
fn scalar_build_reports_scalar_backend() {
    use fengrao_engine::internals::{
        active_backend, active_backend_for, active_tier_name, active_tier_name_for,
    };
    use fgf::Backend;

    assert_eq!(active_backend(), Backend::Scalar);
    assert_eq!(active_tier_name(), "scalar");
    assert_eq!(active_backend_for::<Gf8>(), Backend::Scalar);
    assert_eq!(active_tier_name_for::<Mersenne31>(), "scalar");
}

fn assert_rs_parity<F: FieldBuffer>(points: &[Elem<F>], err_pos: &[usize], err_val: &[Elem<F>]) {
    let n = points.len();
    let od = OdLimits::default();
    let lim = Limits::default();
    let sg = NumericalSemigroup::new(&[1], n, od).expect("sg");
    let rels = AperyRelations::<F>::new(&sg, &[], od).expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");
    let eval = eval_rs::<F>(points, n);
    let checks = CheckMask::from_indices(n, &[0, 1, 2, 3, 4, 5]).expect("checks");

    let mut word_elems = vec![Elem::<F>::ZERO; n];
    for (&p, &v) in err_pos.iter().zip(err_val.iter()) {
        word_elems[p] = v;
    }
    let orig = pack_word::<F>(&word_elems);

    // Semigroup Apéry
    let sg_dec =
        semigroup::Decoder::new(alg.clone(), checks.clone(), eval.clone(), lim).expect("sg dec");
    let mut sg_ws = sg_dec.workspace().expect("sg ws");
    let mut w_sg = orig.clone();
    let sg_out = sg_dec
        .decode_into(&mut w_sg, &mut sg_ws)
        .expect("sg decode");
    assert_eq!(sg_out.positions(), err_pos);
    assert_eq!(sg_out.magnitudes(), err_val);
    assert!(w_sg.iter().all(|&b| b == 0));

    // Matrix WB
    let tbl = OrderTable::from_semigroup(&alg, od).expect("tbl");
    let mat_dec = matrix::Decoder::new(tbl, checks, eval, lim).expect("mat dec");
    let mut mat_ws = mat_dec.workspace().expect("mat ws");
    let mut w_mat = orig;
    let mat_out = mat_dec
        .decode_into(&mut w_mat, &mut mat_ws)
        .expect("mat decode");
    assert_eq!(mat_out.positions(), err_pos);
    assert_eq!(mat_out.magnitudes(), err_val);
    assert!(w_mat.iter().all(|&b| b == 0));
}

#[test]
fn cross_field_engines_agree_under_active_tier() {
    // GF(2^8) AES
    let pts_gf8: Vec<Elem<Gf8>> = (0..16u128)
        .map(|i| Elem::<Gf8>::from_index(i).expect("elem"))
        .collect();
    assert_rs_parity::<Gf8>(
        &pts_gf8,
        &[2, 9, 14],
        &[
            Elem::<Gf8>::from_index(7).expect("e"),
            Elem::<Gf8>::from_index(42).expect("e"),
            Elem::<Gf8>::from_index(199).expect("e"),
        ],
    );

    // GF(2^16)
    let pts_gf16: Vec<Elem<Gf16>> = (0..16u128)
        .map(|i| Elem::<Gf16>::from_index(i * 17 + 1).expect("elem"))
        .collect();
    assert_rs_parity::<Gf16>(
        &pts_gf16,
        &[1, 6, 13],
        &[
            Elem::<Gf16>::from_index(0x1234).expect("e"),
            Elem::<Gf16>::from_index(0xabcd).expect("e"),
            Elem::<Gf16>::from_index(0x00ff).expect("e"),
        ],
    );

    // F_17 prime residue
    let pts_f17: Vec<Elem<F17>> = (0..16u128)
        .map(|i| Elem::<F17>::from_index(i).expect("elem"))
        .collect();
    assert_rs_parity::<F17>(
        &pts_f17,
        &[0, 5, 15],
        &[
            Elem::<F17>::from_index(3).expect("e"),
            Elem::<F17>::from_index(11).expect("e"),
            Elem::<F17>::from_index(16).expect("e"),
        ],
    );

    // Mersenne31
    let pts_m31: Vec<Elem<Mersenne31>> = (0..16u128)
        .map(|i| Elem::<Mersenne31>::from_index(i * 1000 + 3).expect("elem"))
        .collect();
    assert_rs_parity::<Mersenne31>(
        &pts_m31,
        &[3, 8, 12],
        &[
            Elem::<Mersenne31>::from_index(999_983).expect("e"),
            Elem::<Mersenne31>::from_index(123_456_789).expect("e"),
            Elem::<Mersenne31>::from_index(2_147_483_646).expect("e"),
        ],
    );

    // Goldilocks
    let pts_gl: Vec<Elem<Goldilocks>> = (0..16u128)
        .map(|i| Elem::<Goldilocks>::from_index(i * 97 + 5).expect("elem"))
        .collect();
    assert_rs_parity::<Goldilocks>(
        &pts_gl,
        &[4, 7, 11],
        &[
            Elem::<Goldilocks>::from_index(1_000_000_007).expect("e"),
            Elem::<Goldilocks>::from_index(42).expect("e"),
            Elem::<Goldilocks>::from_index(9_999_999).expect("e"),
        ],
    );

    // QuadMersenne31 (16-byte extension field!)
    let pts_qm: Vec<Elem<QuadMersenne31>> = (0..16u128)
        .map(|i| Elem::<QuadMersenne31>::from_index(i * 5 + 1).expect("elem"))
        .collect();
    assert_rs_parity::<QuadMersenne31>(
        &pts_qm,
        &[0, 10, 14],
        &[
            Elem::<QuadMersenne31>::from_index(13).expect("e"),
            Elem::<QuadMersenne31>::from_index(29).expect("e"),
            Elem::<QuadMersenne31>::from_index(71).expect("e"),
        ],
    );

    // Monomial field equations over F_5^2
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
    let dec = monomial::Decoder::new(q, checks, eval, lim).expect("mon dec");
    let mut ws = dec.workspace().expect("mon ws");
    let mut w_elems = vec![Elem::<F5>::ZERO; 25];
    w_elems[2] = Elem::<F5>::from_index(4).expect("e");
    w_elems[13] = Elem::<F5>::from_index(2).expect("e");
    w_elems[24] = Elem::<F5>::from_index(3).expect("e");
    let mut w = pack_word::<F5>(&w_elems);
    let out = dec.decode_into(&mut w, &mut ws).expect("mon decode");
    assert_eq!(out.positions(), &[2, 13, 24]);
    assert!(w.iter().all(|&b| b == 0));
}
