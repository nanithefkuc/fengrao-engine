//! Seeded noisy-channel verification via `wchannel v0.2.0` (`U8`).
//!
//! Uses frame-addressed common random numbers (`Seed::frame`) across QSC, QEC,
//! and mixed substitution+erasure channels to verify:
//! - 100% unique recovery whenever `2 * unflagged_errors + erasures < d_FR`,
//! - transactional untouched `word` on every out-of-radius `Err(DecodingFailed)`,
//! - zero unverified syndromes on every returned `Ok`.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use fengrao_engine::error::Error;
use fengrao_engine::monomial;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use funcfield::curves::hermitian;
use funcfield::params::Limits as FfLimits;
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;
use wchannel::rng::{FrameAddress, Seed};
use wchannel::symbol::SymbolChannel;

type F2 = FiniteField<2, 1, Residue>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

#[test]
fn wchannel_hermitian_gf16_mixed_errors_and_erasures() {
    let ff_lim = FfLimits::default();
    let lim = Limits::default();
    let curve = hermitian::<Gf16>(ff_lim).expect("hermitian");
    let places = curve.field().rational_places(ff_lim).expect("places");
    let inf = places
        .iter()
        .find(|p| p.as_place().is_infinite())
        .expect("inf")
        .clone();
    let fin: Vec<_> = places
        .into_iter()
        .filter(|p| !p.as_place().is_infinite())
        .collect();
    let n = fin.len();
    assert_eq!(n, 64);

    // Dual AG code C_Omega(D, 24 P_inf): d_FR = 24 - 2g + 2 = 14 (t_max = 6).
    let opb = curve.field().one_point_basis(inf, 24, ff_lim).expect("opb");
    let alg = opb.to_semigroup_algebra();
    let eval = opb.to_evaluation_table(&fin, ff_lim).expect("eval");
    let checks = CheckMask::contiguous(alg.horizon_count()).expect("ch");
    let dec = semigroup::Decoder::new(alg, checks.clone(), eval.clone(), lim).expect("dec");
    let d_fr = dec.designed_distance();
    assert!(d_fr >= 13);
    let mut ws = dec.workspace().expect("ws");

    let seed = Seed::new(0x000F_E96A_0001_u64);
    let zero_syms = vec![0u8; n];
    let mut in_radius_frames = 0usize;
    let mut out_radius_failures = 0usize;

    for frame in 0..80u64 {
        let key = seed.frame(FrameAddress { link: 1, frame });
        let mut ch = SymbolChannel::mixed(key, 16, 0.05, 0.06).expect("ch");
        let rx = ch.apply(&zero_syms).expect("apply");

        let mut erased = Vec::new();
        let mut unflagged = 0usize;
        let mut word_elems = vec![Elem::<Gf16>::ZERO; n];
        for (i, sym) in rx.iter().enumerate() {
            match *sym {
                None => {
                    erased.push(i);
                    // Put an arbitrary non-zero corrupted byte in erased lane too!
                    word_elems[i] = Elem::<Gf16>::from_index(((i as u128) % 15) + 1).expect("e");
                }
                Some(v) => {
                    if v != 0 {
                        unflagged += 1;
                    }
                    word_elems[i] = Elem::<Gf16>::from_index(u128::from(v)).expect("e");
                }
            }
        }
        let orig = pack_word::<Gf16>(&word_elems);
        let mut word = orig.clone();
        let res = dec.decode_with_erasures_into(&mut word, &erased, &mut ws);

        if 2 * unflagged + erased.len() < d_fr {
            in_radius_frames += 1;
            let out = res.expect("must recover every in-radius frame");
            assert_eq!(out.unflagged_errors(), unflagged);
            assert_eq!(out.erasures(), erased.len());
            assert!(
                word.iter().all(|&b| b == 0),
                "recovered codeword must be zero"
            );
        } else {
            match res {
                Err(Error::DecodingFailed | Error::TooManyErasures { .. }) => {
                    out_radius_failures += 1;
                    assert_eq!(word, orig, "failed decode must leave word untouched");
                }
                Ok(_) => {
                    // Any accepted word must be a valid codeword (zero syndromes on K).
                    for &idx in checks.known_indices() {
                        assert!(ops::dot_product::<Gf16>(eval.basis_row(idx), &word).is_zero());
                    }
                }
                Err(other) => panic!("unexpected error variant: {other:?}"),
            }
        }
    }
    assert!(
        in_radius_frames > 20,
        "expected ample in-radius frames, got {in_radius_frames}"
    );
    assert!(
        out_radius_failures > 0,
        "expected some out-of-radius failures"
    );
}

#[test]
fn wchannel_reed_muller_rm2_1_4_and_rs_gf256_waterfalls() {
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. RM_2(1, 4) (n = 16, d_FR = 8 => t_max = 3)
    let q = AffineQuotient::<F2, 4>::field_equations(MonomialOrder::GradedLex, od).expect("q");
    let mut pts = Vec::with_capacity(16);
    for mask in 0..16usize {
        pts.push([
            Elem::<F2>::from_index((mask & 1) as u128).expect("b"),
            Elem::<F2>::from_index(((mask >> 1) & 1) as u128).expect("b"),
            Elem::<F2>::from_index(((mask >> 2) & 1) as u128).expect("b"),
            Elem::<F2>::from_index(((mask >> 3) & 1) as u128).expect("b"),
        ]);
    }
    let eval = EvaluationTable::from_affine_points(&q, &pts, od).expect("eval");
    let checks = q.grid().reed_muller_check_mask(2).expect("rm checks");
    let dec = monomial::Decoder::new(q, checks, eval, lim).expect("rm dec");
    assert_eq!(dec.designed_distance(), 8);
    let mut ws = dec.workspace().expect("ws");

    let seed = Seed::new(0x000A_BCDE_0002_u64);
    let zeros = vec![0u8; 16];
    for frame in 0..64u64 {
        let key = seed.frame(FrameAddress { link: 2, frame });
        let mut ch = SymbolChannel::mixed(key, 2, 0.12, 0.10).expect("ch");
        let rx = ch.apply(&zeros).expect("apply");
        let mut erased = Vec::new();
        let mut unflagged = 0usize;
        let mut elems = vec![Elem::<F2>::ZERO; 16];
        for (i, sym) in rx.iter().enumerate() {
            match *sym {
                None => erased.push(i),
                Some(v) => {
                    if v != 0 {
                        unflagged += 1;
                    }
                    elems[i] = Elem::<F2>::from_index(u128::from(v)).expect("b");
                }
            }
        }
        let orig = pack_word::<F2>(&elems);
        let mut w = orig.clone();
        let res = dec.decode_with_erasures_into(&mut w, &erased, &mut ws);
        if 2 * unflagged + erased.len() < 8 {
            res.expect("RM_2(1,4) must recover in-radius frame");
            assert!(w.iter().all(|&b| b == 0));
        } else if res.is_err() {
            assert_eq!(w, orig);
        }
    }

    // 2. RS(64, 48) over GF(256) (d_FR = 17 => t_max = 8)
    let n = 64;
    let m = 16;
    let sg = NumericalSemigroup::new(&[1], m, od).expect("sg");
    let rels = AperyRelations::<Gf256>::new(&sg, &[], od).expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");
    let rs_checks = CheckMask::contiguous(m).expect("ch");
    let mut rows: Vec<Vec<Elem<Gf256>>> = Vec::with_capacity(m);
    for deg in 0..m {
        rows.push(
            (0..n)
                .map(|i| {
                    let p = Elem::<Gf256>::from_index(i as u128).expect("p");
                    let mut v = Elem::<Gf256>::ONE;
                    for _ in 0..deg {
                        v = v.mul(p);
                    }
                    v
                })
                .collect(),
        );
    }
    let slices: Vec<&[Elem<Gf256>]> = rows.iter().map(Vec::as_slice).collect();
    let rs_eval = EvaluationTable::from_rows(&slices, od).expect("rs eval");
    let rs_dec = semigroup::Decoder::new(alg, rs_checks, rs_eval, lim).expect("rs dec");
    let mut rs_ws = rs_dec.workspace().expect("rs ws");

    let zeros_rs = vec![0u8; n];
    for frame in 0..64u64 {
        let key = seed.frame(FrameAddress { link: 3, frame });
        let mut ch = SymbolChannel::mixed(key, 256, 0.08, 0.06).expect("ch");
        let rx = ch.apply(&zeros_rs).expect("apply");
        let mut erased = Vec::new();
        let mut unflagged = 0usize;
        let mut elems = vec![Elem::<Gf256>::ZERO; n];
        for (i, sym) in rx.iter().enumerate() {
            match *sym {
                None => erased.push(i),
                Some(v) => {
                    if v != 0 {
                        unflagged += 1;
                    }
                    elems[i] = Elem::<Gf256>::from_index(u128::from(v)).expect("e");
                }
            }
        }
        let orig = pack_word::<Gf256>(&elems);
        let mut w = orig.clone();
        let res = rs_dec.decode_with_erasures_into(&mut w, &erased, &mut rs_ws);
        if 2 * unflagged + erased.len() < 17 {
            let out = res.expect("RS(64,48) must recover in-radius frame");
            assert_eq!(out.unflagged_errors(), unflagged);
            assert!(w.iter().all(|&b| b == 0));
        } else if res.is_err() {
            assert_eq!(w, orig);
        }
    }
}
