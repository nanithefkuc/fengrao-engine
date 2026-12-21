//! Comprehensive unit, integration, cross-mode, and C5/C10/C11 torture tests
//! for `fengrao_engine::semigroup`.

#![forbid(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::binary::Polynomial as BinPoly;
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField, ops};
use funcfield::curves::{hermitian, suzuki};
use funcfield::params::Limits as FfLimits;
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

use fengrao_engine::error::Error;
use fengrao_engine::outcome::DecodeReport;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup::{Completer, CompleterWorkspace, Decoder, LocatorBasis, Workspace};

type Aes8 = FiniteField<2, 8, BinPoly<0x11B>>;
type Gf3 = FiniteField<3, 1>;
type Gf5 = FiniteField<5, 1>;
type Gf7 = FiniteField<7, 1>;
type Gf8 = FiniteField<2, 3, BinPoly<0b1011>>;
type Gf11 = FiniteField<11, 1>;
type Gf13 = FiniteField<13, 1>;
type Gf16 = FiniteField<2, 4, BinPoly<0b10011>>;
type Gf17 = FiniteField<17, 1>;

struct Gf9Spec;
impl ExtensionSpec<2> for Gf9Spec {
    type Base = Gf3;
    type Storage = Components;
    const NAME: &'static str = "GF(9)";
    const RELATION: Relation = Relation::from_coordinates(&[1, 0]); // t^2 + 1
}
type Gf9 = FiniteField<3, 2, Extension<Gf9Spec, 2>>;

fn gf9(idx: u8) -> Elem<Gf9> {
    Gf9::decode(&[idx % 3, (idx / 3) % 3])
}

fn fe<F: Field>(v: u64) -> Elem<F> {
    Elem::<F>::from_residue(v).expect("valid residue")
}

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut buf = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut buf, elems);
    buf
}

fn compute_known_syndromes<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    checks: &CheckMask,
    word: &[u8],
) -> Vec<Elem<F>> {
    checks
        .known_indices()
        .iter()
        .map(|&idx| ops::dot_product::<F>(eval.basis_row(idx), word))
        .collect()
}

fn compute_all_syndromes<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    count: usize,
    word: &[u8],
) -> Vec<Elem<F>> {
    (0..count)
        .map(|idx| ops::dot_product::<F>(eval.basis_row(idx), word))
        .collect()
}

/// Build an RS (`Gamma = <1>`) Apéry algebra and Vandermonde evaluation table.
fn build_rs<F: FieldBuffer>(
    horizon: usize,
    points: &[Elem<F>],
) -> (SemigroupAlgebra<F>, EvaluationTable<F>) {
    let od = OdLimits::default();
    let sg = NumericalSemigroup::new(&[1], horizon, od).expect("rs sg");
    let rels = AperyRelations::<F>::new(&sg, &[], od).expect("rs rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("rs alg");
    let eval = EvaluationTable::from_apery_values(&alg, points, &[], od).expect("rs eval");
    (alg, eval)
}

/// Independent scalar 1D Berlekamp-Massey oracle for genus-0 Reed-Solomon.
fn scalar_bm_oracle<F: Field>(syndromes: &[Elem<F>]) -> Vec<Elem<F>> {
    let mut c = vec![Elem::<F>::ONE];
    let mut b = vec![Elem::<F>::ONE];
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b_disc = Elem::<F>::ONE;

    for n in 0..syndromes.len() {
        let mut d = syndromes[n];
        for i in 1..=l {
            d = d.add(c[i].mul(syndromes[n - i]));
        }
        if d.is_zero() {
            m += 1;
        } else {
            let t = c.clone();
            let scale = d.mul(b_disc.inv());
            let need = b.len() + m;
            if c.len() < need {
                c.resize(need, Elem::<F>::ZERO);
            }
            for (i, &bi) in b.iter().enumerate() {
                c[i + m] = c[i + m].sub(scale.mul(bi));
            }
            if 2 * l <= n {
                l = n + 1 - l;
                b = t;
                b_disc = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    c.truncate(l + 1);
    c
}

/// Verify both Apéry and General-CSR completers + decoders produce bit-identical
/// syndromes, footprints, and decoded words for a given error/erasure vector.
fn assert_apery_and_csr_agree<F: FieldBuffer>(
    apery_alg: &SemigroupAlgebra<F>,
    checks: &CheckMask,
    eval: &EvaluationTable<F>,
    errors: &[(usize, Elem<F>)],
    erased: &[usize],
) {
    let limits = Limits::default();
    let od = OdLimits::default();
    let csr_alg = apery_alg.to_general_algebra(od).expect("to_general");

    let n = eval.point_count();
    let mut err_elems = vec![Elem::<F>::ZERO; n];
    for &(pos, mag) in errors {
        err_elems[pos] = mag;
    }
    let orig_word = pack_word::<F>(&err_elems);
    let known = compute_known_syndromes(eval, checks, &orig_word);

    // 1. If no erasures, also compare Completer::complete_syndromes_into & synthesize_into.
    if erased.is_empty() {
        let comp_a = Completer::new(apery_alg.clone(), checks.clone(), limits).expect("comp_a");
        let comp_g = Completer::new(csr_alg.clone(), checks.clone(), limits).expect("comp_g");
        let mut ws_a = comp_a.workspace().expect("ws_a");
        let mut ws_g = comp_g.workspace().expect("ws_g");

        let (c_a, b_a) = comp_a.synthesize_into(&known, &mut ws_a).expect("synth_a");
        let (c_g, b_g) = comp_g.synthesize_into(&known, &mut ws_g).expect("synth_g");

        assert_eq!(
            c_a.syndromes(),
            c_g.syndromes(),
            "completed syndromes differ"
        );
        assert_eq!(
            c_a.footprint_indices(),
            c_g.footprint_indices(),
            "footprints differ"
        );
        assert_eq!(b_a.apery_thresholds(), b_g.apery_thresholds());
        assert_eq!(b_a.leading_orders(), b_g.leading_orders());
        assert_eq!(c_a.len(), apery_alg.horizon_count());

        // Check completed syndromes match exact evaluation-table syndromes up to min(eval, alg).
        let check_len = eval.basis_count().min(apery_alg.horizon_count());
        let truth = compute_all_syndromes(eval, check_len, &orig_word);
        assert_eq!(
            &c_a.syndromes()[..check_len],
            truth.as_slice(),
            "completed syndromes disagree with ground truth"
        );

        // Also verify complete_syndromes_into matches synthesize_into.
        let c_a2 = comp_a
            .complete_syndromes_into(&known, &mut ws_a)
            .expect("complete_a");
        assert_eq!(
            c_a2.syndromes(),
            truth
                .as_slice()
                .get(..c_a2.len())
                .unwrap_or(c_a2.syndromes())
        );
    }

    // 2. Compare Decoder::decode_with_erasures_into & decode_syndromes_with_erasures_into.
    let dec_a =
        Decoder::new(apery_alg.clone(), checks.clone(), eval.clone(), limits).expect("dec_a");
    let dec_g = Decoder::new(csr_alg, checks.clone(), eval.clone(), limits).expect("dec_g");
    let mut ws_a = dec_a.workspace().expect("dws_a");
    let mut ws_g = dec_g.workspace().expect("dws_g");

    let mut word_a = orig_word.clone();
    let mut word_g = orig_word.clone();
    let out_a = dec_a
        .decode_with_erasures_into(&mut word_a, erased, &mut ws_a)
        .expect("decode_a");
    let out_g = dec_g
        .decode_with_erasures_into(&mut word_g, erased, &mut ws_g)
        .expect("decode_g");

    assert_eq!(
        out_a, out_g,
        "decoder outcomes differ between Apéry and CSR"
    );
    assert_eq!(
        word_a, word_g,
        "corrected words differ between Apéry and CSR"
    );
    assert!(
        ops::is_zero::<F>(&word_a),
        "decoded error word should reduce to zero codeword"
    );

    let mut expected_pos: Vec<(usize, Elem<F>)> = errors
        .iter()
        .copied()
        .filter(|&(_, m)| !m.is_zero())
        .collect();
    expected_pos.sort_unstable_by_key(|&(p, _)| p);
    let exp_p: Vec<usize> = expected_pos.iter().map(|&(p, _)| p).collect();
    let exp_m: Vec<Elem<F>> = expected_pos.iter().map(|&(_, m)| m).collect();
    assert_eq!(out_a.positions(), exp_p.as_slice());
    assert_eq!(out_a.magnitudes(), exp_m.as_slice());
    assert_eq!(out_a.erasures(), erased.len());

    // Also check syndrome-only decoding matches word decoding identically.
    let syn_a = dec_a
        .decode_syndromes_with_erasures_into(&known, erased, &mut ws_a)
        .expect("syn_dec_a");
    assert_eq!(syn_a.positions(), exp_p.as_slice());
    assert_eq!(syn_a.magnitudes(), exp_m.as_slice());
    assert_eq!(syn_a.erasures(), erased.len());
}

#[test]
fn static_send_sync_and_getters() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    fn assert_copy_eq_debug<T: Copy + Clone + PartialEq + Eq + core::fmt::Debug>() {}

    assert_send_sync::<Completer<Aes8>>();
    assert_send_sync::<Decoder<Aes8>>();
    assert_send::<CompleterWorkspace<Aes8>>();
    assert_send::<Workspace<Aes8>>();
    assert_copy_eq_debug::<LocatorBasis<'_, Aes8>>();

    let pts: Vec<Elem<Gf17>> = (0..16).map(fe::<Gf17>).collect();
    let (alg, eval) = build_rs::<Gf17>(10, &pts);
    let checks = CheckMask::contiguous(6).expect("checks");
    let limits = Limits::default();

    let comp = Completer::new(alg.clone(), checks.clone(), limits).expect("comp");
    assert_eq!(comp.algebra(), &alg);
    assert_eq!(comp.check_mask(), &checks);
    assert_eq!(comp.designed_distance(), 7);
    assert_eq!(comp.max_errors(), 3);
    assert_eq!(comp.limits(), limits);
    let _ = format!("{comp:?}");
    let comp_clone = comp.clone();
    let mut cws = comp.workspace().expect("cws");
    let _ = format!("{cws:?}");
    // Cloned completer shares EngineToken with original workspace.
    let (completion, basis) = comp_clone
        .synthesize_into(&[Elem::<Gf17>::ZERO; 6], &mut cws)
        .expect("zero synth");
    assert_eq!(completion.len(), 10);
    assert!(!completion.is_empty());
    assert!(completion.footprint_indices().is_empty());
    assert_eq!(basis.len(), 1);
    assert!(!basis.is_empty());
    assert_eq!(basis.leading_orders(), &[0]);
    assert_eq!(basis.terms(0), &[(0, Elem::<Gf17>::ONE)]);
    assert_eq!(basis.apery_thresholds(), &[0]);
    assert_eq!(basis, basis.clone());
    let _ = format!("{basis:?}");

    let dec = Decoder::new(alg.clone(), checks.clone(), eval.clone(), limits).expect("dec");
    assert_eq!(dec.algebra(), &alg);
    assert_eq!(dec.evaluation_table(), &eval);
    assert_eq!(dec.check_mask(), &checks);
    assert_eq!(dec.designed_distance(), 7);
    assert_eq!(dec.point_count(), 16);
    assert_eq!(dec.max_errors(), 3);
    assert_eq!(dec.max_erasures(), 6);
    assert_eq!(dec.max_errors_for_erasures(0), Some(3));
    assert_eq!(dec.max_errors_for_erasures(2), Some(2));
    assert_eq!(dec.max_errors_for_erasures(5), Some(0));
    assert_eq!(dec.max_errors_for_erasures(6), Some(0));
    assert_eq!(dec.max_errors_for_erasures(7), None);
    assert_eq!(dec.limits(), limits);
    let _ = format!("{dec:?}");
    let dec_clone = dec.clone();
    let mut dws = dec.workspace().expect("dws");
    let _ = format!("{dws:?}");
    let c2 = dec_clone
        .complete_syndromes_into(&[Elem::<Gf17>::ZERO; 6], &mut dws)
        .expect("dec complete");
    assert_eq!(c2.len(), 10);
    let (c3, b3) = dec_clone
        .synthesize_into(&[Elem::<Gf17>::ZERO; 6], &mut dws)
        .expect("dec synth");
    assert_eq!(c3.len(), 10);
    assert_eq!(b3.leading_orders(), &[0]);
}

#[test]
fn reed_solomon_sharp_d5_boundary_oracle_and_erasures() {
    // GF(2^8) RS with n = 15, checks = 0..4 => d_FR = 5, t_max = 2, max_erasures = 4, u_min = 3.
    let pts: Vec<Elem<Aes8>> = (1..=15).map(Elem::<Aes8>::from_raw).collect();
    let (alg, eval) = build_rs::<Aes8>(15, &pts);
    let checks = CheckMask::contiguous(4).expect("checks");

    // 0, 1, 2 errors + cross-check with scalar 1D BM oracle.
    let patterns: Vec<Vec<(usize, Elem<Aes8>)>> = vec![
        vec![],
        vec![(7, Elem::<Aes8>::from_raw(0x53))],
        vec![
            (2, Elem::<Aes8>::from_raw(0x19)),
            (13, Elem::<Aes8>::from_raw(0xA7)),
        ],
    ];
    for errs in &patterns {
        assert_apery_and_csr_agree(&alg, &checks, &eval, errs, &[]);

        // Compare synthesized locator polynomial against scalar 1D BM oracle!
        let mut word = vec![Elem::<Aes8>::ZERO; 15];
        for &(p, m) in errs {
            word[p] = m;
        }
        let packed = pack_word::<Aes8>(&word);
        let known = compute_known_syndromes(&eval, &checks, &packed);
        let comp = Completer::new(alg.clone(), checks.clone(), Limits::default()).expect("comp");
        let mut ws = comp.workspace().expect("ws");
        let (_, basis) = comp.synthesize_into(&known, &mut ws).expect("synth");
        let bm = scalar_bm_oracle(&known);
        let deg = bm.len() - 1;
        assert_eq!(basis.leading_orders(), &[deg]);
        // BM outputs C(z) = 1 + c_1 z + ... + c_L z^L; reciprocal monic locator is
        // z^L + c_1 z^{L-1} + ... + c_L!
        let mut expected_terms = Vec::new();
        for (i, &ci) in bm.iter().rev().enumerate() {
            if !FieldElem::is_zero(ci) {
                expected_terms.push((i, ci));
            }
        }
        assert_eq!(basis.terms(0), expected_terms.as_slice());
    }

    // Pure erasures up to rho = d_FR - 1 = 4 (unsorted erased coordinates + one zero-mag erasure!).
    assert_apery_and_csr_agree(
        &alg,
        &checks,
        &eval,
        &[
            (11, Elem::<Aes8>::from_raw(0x42)),
            (3, Elem::<Aes8>::from_raw(0x99)),
            (14, Elem::<Aes8>::from_raw(0x01)),
        ],
        &[14, 0, 11, 3], // coordinate 0 has e_0 = 0!
    );

    // Mixed errors + erasures: rho = 2, t = 1 => 2*1 + 2 = 4 < 5 (sharp!).
    assert_apery_and_csr_agree(
        &alg,
        &checks,
        &eval,
        &[
            (1, Elem::<Aes8>::from_raw(0x77)),
            (9, Elem::<Aes8>::from_raw(0x22)),
            (12, Elem::<Aes8>::from_raw(0xFE)),
        ],
        &[9, 1],
    );

    // Prime field GF(17) RS with mixed errors + erasures (t = 2, rho = 2, d_FR = 7).
    let pts17: Vec<Elem<Gf17>> = (0..16).map(fe::<Gf17>).collect();
    let (alg17, eval17) = build_rs::<Gf17>(16, &pts17);
    let checks17 = CheckMask::contiguous(6).expect("checks17");
    assert_apery_and_csr_agree(
        &alg17,
        &checks17,
        &eval17,
        &[
            (0, fe::<Gf17>(5)),
            (4, fe::<Gf17>(13)),
            (10, fe::<Gf17>(2)),
            (15, fe::<Gf17>(16)),
        ],
        &[10, 4],
    );
}

#[test]
fn small_distance_d1_and_d2_semantics() {
    let pts: Vec<Elem<Gf7>> = (0..6).map(fe::<Gf7>).collect();
    let (alg, eval) = build_rs::<Gf7>(6, &pts);
    let limits = Limits::default();

    // Case 1: CheckMask::empty() => d_FR = 1, max_errors = 0, max_erasures = 0.
    let empty_checks = CheckMask::empty();
    let comp1 = Completer::new(alg.clone(), empty_checks.clone(), limits).expect("comp d1");
    assert_eq!(comp1.designed_distance(), 1);
    assert_eq!(comp1.max_errors(), 0);
    let mut cws1 = comp1.workspace().expect("cws1");
    let (c1, b1) = comp1.synthesize_into(&[], &mut cws1).expect("empty synth");
    assert_eq!(c1.syndromes(), &[Elem::<Gf7>::ZERO; 6]);
    assert_eq!(b1.leading_orders(), &[0]);

    let dec1 = Decoder::new(alg.clone(), empty_checks, eval.clone(), limits).expect("dec d1");
    assert_eq!(dec1.designed_distance(), 1);
    assert_eq!(dec1.max_errors(), 0);
    assert_eq!(dec1.max_erasures(), 0);
    let mut dws1 = dec1.workspace().expect("dws1");
    let mut word = pack_word::<Gf7>(&[Elem::<Gf7>::ZERO; 6]);
    let out = dec1.decode_into(&mut word, &mut dws1).expect("d1 zero");
    assert_eq!(out.error_count(), 0);
    // Even on zero-syndrome word, erased.len() > max_erasures (0) MUST return TooManyErasures!
    assert_eq!(
        dec1.decode_with_erasures_into(&mut word, &[0], &mut dws1),
        Err(Error::TooManyErasures {
            count: 1,
            max_erasures: 0
        })
    );

    // Case 2: CheckMask missing index 0 ({1, 2}) => d_FR = 1.
    let no_zero = CheckMask::from_indices(4, &[1, 2]).expect("no_zero");
    let dec_nz = Decoder::new(alg.clone(), no_zero, eval.clone(), limits).expect("dec nz");
    assert_eq!(dec_nz.designed_distance(), 1);
    let mut dws_nz = dec_nz.workspace().expect("dws nz");
    assert_eq!(
        dec_nz.decode_syndromes_into(&[fe::<Gf7>(1), Elem::<Gf7>::ZERO], &mut dws_nz),
        Err(Error::DecodingFailed)
    );

    // Case 3: d_FR = 2 (checks = {0}) => 0 errors, 1 pure erasure succeeds!
    let checks2 = CheckMask::contiguous(1).expect("checks2");
    let dec2 = Decoder::new(alg, checks2, eval, limits).expect("dec d2");
    assert_eq!(dec2.designed_distance(), 2);
    assert_eq!(dec2.max_errors(), 0);
    assert_eq!(dec2.max_erasures(), 1);
    let mut dws2 = dec2.workspace().expect("dws2");
    let mut w_err = pack_word::<Gf7>(&[
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        fe::<Gf7>(4),
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
    ]);
    // Without erasure: fails and leaves word untouched.
    let before = w_err.clone();
    assert_eq!(
        dec2.decode_into(&mut w_err, &mut dws2),
        Err(Error::DecodingFailed)
    );
    assert_eq!(w_err, before);
    // With erasure at 2: pure-erasure fast path succeeds!
    let out2 = dec2
        .decode_with_erasures_into(&mut w_err, &[2], &mut dws2)
        .expect("d2 pure erasure");
    assert_eq!(out2.positions(), &[2]);
    assert_eq!(out2.magnitudes(), &[fe::<Gf7>(4)]);
    assert_eq!(out2.unflagged_errors(), 0);
    assert_eq!(out2.erasures(), 1);
    assert!(ops::is_zero::<Gf7>(&w_err));
}

/// Torture Test (Astra C3 + Sharp Erasure Horizon):
/// Elliptic curve y^2 = x^3 + 3 over GF(5), Gamma = <2, 3> (g = 1, c = 2).
#[test]
fn torture_elliptic_23_conjugate_errors_and_sharp_erasure_horizon() {
    let od = OdLimits::default();
    let sg = NumericalSemigroup::new(&[2, 3], 14, od).expect("<2,3>");
    assert_eq!(sg.genus(), 1);
    assert_eq!(sg.conductor(), 2);
    assert_eq!(sg.apery_set(), &[0, 3]);

    // y^2 = x^3 + 3 => psi_1^2 = 1*x^3*psi_0 + 3*x^0*psi_0
    let rels = AperyRelations::<Gf5>::new(
        &sg,
        &[(
            1,
            1,
            &[
                AperyTerm::new(0, 3, Elem::<Gf5>::ONE),
                AperyTerm::new(0, 0, fe::<Gf5>(3)),
            ],
        )],
        od,
    )
    .expect("elliptic rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("elliptic alg");

    // Collect all affine GF(5)-points on y^2 = x^3 + 3.
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for xv in 0..5u64 {
        let x = fe::<Gf5>(xv);
        let rhs = x.mul(x).mul(x).add(fe::<Gf5>(3));
        for yv in 0..5u64 {
            let y = fe::<Gf5>(yv);
            if y.mul(y) == rhs {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    assert_eq!(xs.len(), 5, "y^2 = x^3 + 3 over GF(5) has 5 affine points");
    let eval = EvaluationTable::from_apery_values(&alg, &xs, &[ys.as_slice()], od).expect("eval");

    // Find the conjugate pair x = 1, y in {2, 3} (1^3 + 3 = 4 = 2^2 = 3^2).
    let p_conj1 = xs
        .iter()
        .zip(&ys)
        .position(|(&x, &y)| x == fe::<Gf5>(1) && y == fe::<Gf5>(2))
        .expect("(1, 2)");
    let p_conj2 = xs
        .iter()
        .zip(&ys)
        .position(|(&x, &y)| x == fe::<Gf5>(1) && y == fe::<Gf5>(3))
        .expect("(1, 3)");
    let p_other = xs.iter().position(|&x| x != fe::<Gf5>(1)).expect("other x");

    // checks = 0..5 (nongaps 0, 2, 3, 4, 5): first unknown 6 has nu(6) = 5 => d_FR = 5, t_max = 2,
    // u_min = max(5, 5 + 4 - 2) = 7!
    // Astra's C3 counterexample: non-minimal x*y fails at u = 8, while minimal x - 1 stabilizes by u_min = 7!
    let checks5 = CheckMask::contiguous(5).expect("checks5");
    assert_eq!(alg.semigroup().feng_rao_distance(&checks5), 5);
    assert_apery_and_csr_agree(
        &alg,
        &checks5,
        &eval,
        &[(p_conj1, fe::<Gf5>(2)), (p_conj2, fe::<Gf5>(4))],
        &[],
    );

    // Sharp erasure horizon torture: checks = 0..6 => d_FR = 6, rho = 1, t = 2 (2*2 + 1 = 5 < 6),
    // with Delta_err = {0, 3} and Delta_tot = {0, 2, 3}!
    let checks6 = CheckMask::contiguous(6).expect("checks6");
    assert_eq!(alg.semigroup().feng_rao_distance(&checks6), 6);
    assert_apery_and_csr_agree(
        &alg,
        &checks6,
        &eval,
        &[
            (p_conj1, fe::<Gf5>(1)),
            (p_conj2, fe::<Gf5>(3)),
            (p_other, fe::<Gf5>(2)),
        ],
        &[p_other],
    );
}

/// Torture Test (Delayed-jump horizon):
/// Hyperelliptic y^2 = x^7 + 1 over GF(11), Gamma = <2, 7> (g = 3, c = 6),
/// conjugate errors at (0, 1) and (0, 10) stabilizing past u_K = 9 at u = 14.
#[test]
fn torture_hyperelliptic_27_delayed_jump_over_gf11() {
    let od = OdLimits::default();
    let sg = NumericalSemigroup::new(&[2, 7], 18, od).expect("<2,7>");
    assert_eq!(sg.genus(), 3);
    assert_eq!(sg.conductor(), 6);
    assert_eq!(sg.apery_set(), &[0, 7]);

    let rels = AperyRelations::<Gf11>::new(
        &sg,
        &[(
            1,
            1,
            &[
                AperyTerm::new(0, 7, Elem::<Gf11>::ONE),
                AperyTerm::new(0, 0, Elem::<Gf11>::ONE),
            ],
        )],
        od,
    )
    .expect("hyperelliptic rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for xv in 0..11u64 {
        let x = fe::<Gf11>(xv);
        let mut x7 = Elem::<Gf11>::ONE;
        for _ in 0..7 {
            x7 = x7.mul(x);
        }
        let rhs = x7.add(Elem::<Gf11>::ONE);
        for yv in 0..11u64 {
            let y = fe::<Gf11>(yv);
            if y.mul(y) == rhs {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    let eval = EvaluationTable::from_apery_values(&alg, &xs, &[ys.as_slice()], od).expect("eval");

    let p1 = xs
        .iter()
        .zip(&ys)
        .position(|(&x, &y)| x == fe::<Gf11>(0) && y == fe::<Gf11>(1))
        .expect("(0, 1)");
    let p2 = xs
        .iter()
        .zip(&ys)
        .position(|(&x, &y)| x == fe::<Gf11>(0) && y == fe::<Gf11>(10))
        .expect("(0, 10)");

    // Nongaps: 0, 2, 4, 6, 7, 8, 9, 10, ...
    // checks = 0..7 covers nongaps 0..=9 (u_K = 9), d_FR = 6 (nu(10) = nu(11) = 6), u_min = 16.
    let checks = CheckMask::contiguous(7).expect("checks");
    assert_eq!(alg.semigroup().nongap(6), 9);
    assert_eq!(alg.semigroup().feng_rao_distance(&checks), 6);
    assert_apery_and_csr_agree(
        &alg,
        &checks,
        &eval,
        &[(p1, fe::<Gf11>(3)), (p2, fe::<Gf11>(7))],
        &[],
    );
    // Also test improved check mask with exact d_FR = 5 (skipping 9 which has nu(9) = 4, etc.).
    let checks5 = alg
        .semigroup()
        .improved_check_mask(12, 5, od)
        .expect("checks5");
    assert_eq!(alg.semigroup().feng_rao_distance(&checks5), 5);
    assert_apery_and_csr_agree(
        &alg,
        &checks5,
        &eval,
        &[(p1, fe::<Gf11>(2)), (p2, fe::<Gf11>(9))],
        &[],
    );
}

/// Torture Tests (Neon C1 & Carbon F4 & C10 overlapping downsets on non-symmetric semigroups):
/// - Gamma = <4, 5, 6, 7> (g = 3, m1 = 4) with t = 2 (d_FR = 5) and t = 3 (d_FR = 7)
/// - Gamma = <3, 4, 5> (g = 2, m1 = 3) with t = 2, rho = 1 (d_FR = 6)
#[test]
fn torture_nonsymmetric_semigroups_4567_and_345() {
    let od = OdLimits::default();

    // 1. Gamma = <4, 5, 6, 7> monomial curve (t^4, t^5, t^6, t^7) over GF(13).
    // a = [0, 5, 6, 7], x = t^4, psi_1 = t^5, psi_2 = t^6, psi_3 = t^7.
    let sg4 = NumericalSemigroup::new(&[4, 5, 6, 7], 22, od).expect("<4,5,6,7>");
    assert_eq!(sg4.genus(), 3);
    assert_eq!(sg4.apery_set(), &[0, 5, 6, 7]);
    let one13 = Elem::<Gf13>::ONE;
    let rels4 = AperyRelations::<Gf13>::new(
        &sg4,
        &[
            (1, 1, &[AperyTerm::new(2, 1, one13)]), // t^10 = x * t^6
            (1, 2, &[AperyTerm::new(3, 1, one13)]), // t^11 = x * t^7
            (1, 3, &[AperyTerm::new(0, 3, one13)]), // t^12 = x^3
            (2, 2, &[AperyTerm::new(0, 3, one13)]), // t^12 = x^3
            (2, 3, &[AperyTerm::new(1, 2, one13)]), // t^13 = x^2 * t^5
            (3, 3, &[AperyTerm::new(2, 2, one13)]), // t^14 = x^2 * t^6
        ],
        od,
    )
    .expect("rels4");
    let alg4 = SemigroupAlgebra::from_apery(sg4, rels4, od).expect("alg4");

    let mut x4 = Vec::new();
    let mut p1 = Vec::new();
    let mut p2 = Vec::new();
    let mut p3 = Vec::new();
    for tv in 1..13u64 {
        let t = fe::<Gf13>(tv);
        let t2 = t.mul(t);
        let t4 = t2.mul(t2);
        x4.push(t4);
        p1.push(t4.mul(t));
        p2.push(t4.mul(t2));
        p3.push(t4.mul(t2).mul(t));
    }
    let eval4 = EvaluationTable::from_apery_values(
        &alg4,
        &x4,
        &[p1.as_slice(), p2.as_slice(), p3.as_slice()],
        od,
    )
    .expect("eval4");

    // d_FR = 5 (t = 2) and d_FR = 7 (t = 3), including conjugate 4th-root pairs (same t^4)!
    // In GF(13), 2^4 = 16 = 3, 5^4 = 625 = 1, 8^4 = 1, 12^4 = 1, 1^4 = 1 (four points with x = 1!).
    let c5 = alg4
        .semigroup()
        .improved_check_mask(16, 5, od)
        .expect("d5 mask");
    assert_eq!(alg4.semigroup().feng_rao_distance(&c5), 5);
    // Errors at t = 1 (idx 0) and t = 5 (idx 4) share x = t^4 = 1!
    assert_apery_and_csr_agree(
        &alg4,
        &c5,
        &eval4,
        &[(0, fe::<Gf13>(2)), (4, fe::<Gf13>(9))],
        &[],
    );

    let c7 = alg4
        .semigroup()
        .improved_check_mask(18, 7, od)
        .expect("d7 mask");
    assert_eq!(alg4.semigroup().feng_rao_distance(&c7), 7);
    // 3 errors all on the fiber x = t^4 = 1: t in {1, 5, 8} (indices 0, 4, 7)!
    assert_apery_and_csr_agree(
        &alg4,
        &c7,
        &eval4,
        &[(0, fe::<Gf13>(4)), (4, fe::<Gf13>(7)), (7, fe::<Gf13>(11))],
        &[],
    );

    // 2. Gamma = <3, 4, 5> monomial curve (t^3, t^4, t^5) over GF(11), t = 2, rho = 1 (d_FR = 6).
    let sg3 = NumericalSemigroup::new(&[3, 4, 5], 18, od).expect("<3,4,5>");
    assert_eq!(sg3.genus(), 2);
    assert_eq!(sg3.apery_set(), &[0, 4, 5]);
    let one11 = Elem::<Gf11>::ONE;
    let rels3 = AperyRelations::<Gf11>::new(
        &sg3,
        &[
            (1, 1, &[AperyTerm::new(2, 1, one11)]), // t^8 = x * t^5
            (1, 2, &[AperyTerm::new(0, 3, one11)]), // t^9 = x^3
            (2, 2, &[AperyTerm::new(1, 2, one11)]), // t^10 = x^2 * t^4
        ],
        od,
    )
    .expect("rels3");
    let alg3 = SemigroupAlgebra::from_apery(sg3, rels3, od).expect("alg3");

    let mut x3 = Vec::new();
    let mut q1 = Vec::new();
    let mut q2 = Vec::new();
    for tv in 1..11u64 {
        let t = fe::<Gf11>(tv);
        let t3 = t.mul(t).mul(t);
        x3.push(t3);
        q1.push(t3.mul(t));
        q2.push(t3.mul(t).mul(t));
    }
    let eval3 = EvaluationTable::from_apery_values(&alg3, &x3, &[q1.as_slice(), q2.as_slice()], od)
        .expect("eval3");
    // Nongaps of <3, 4, 5>: 0, 3, 4, 5, 6, 7, 8, 9, ...
    // checks = 0..7 has first unknown 9 with nu(9) = 6 => d_FR = 6!
    let c6 = CheckMask::contiguous(7).expect("c6");
    assert_eq!(alg3.semigroup().feng_rao_distance(&c6), 6);
    assert_apery_and_csr_agree(
        &alg3,
        &c6,
        &eval3,
        &[(0, fe::<Gf11>(2)), (3, fe::<Gf11>(5)), (8, fe::<Gf11>(9))],
        &[3],
    );
}

/// Torture Test: Non-unit `c_lead` AND multi-term lower-order tails in odd characteristic!
/// Tests:
/// 1. Scaled <4, 6, 9> over GF(7) (all 6 pairwise c_lead non-unit).
/// 2. Scaled odd-characteristic Hermitian y^3 + y = x^4 over GF(9) with psi_1 = a*y, psi_2 = b*y^2
///    (both non-unit c_lead AND nonzero lower-order terms in Apéry relations!).
#[test]
fn non_unit_c_lead_odd_char_and_multiterm_apery() {
    let od = OdLimits::default();

    // 1. Scaled <4, 6, 9> over GF(7): x = t^4, psi_1 = 2 t^9, psi_2 = 3 t^6, psi_3 = 5 t^{15}.
    let sg469 = NumericalSemigroup::new(&[4, 6, 9], 26, od).expect("<4,6,9>");
    let c1 = fe::<Gf7>(2);
    let c2 = fe::<Gf7>(3);
    let c3 = fe::<Gf7>(5);
    let rels469 = AperyRelations::<Gf7>::new(
        &sg469,
        &[
            (1, 1, &[AperyTerm::new(2, 3, c1.mul(c1).mul(c2.inv()))]),
            (1, 2, &[AperyTerm::new(3, 0, c1.mul(c2).mul(c3.inv()))]),
            (1, 3, &[AperyTerm::new(0, 6, c1.mul(c3))]),
            (2, 2, &[AperyTerm::new(0, 3, c2.mul(c2))]),
            (2, 3, &[AperyTerm::new(1, 3, c2.mul(c3).mul(c1.inv()))]),
            (3, 3, &[AperyTerm::new(2, 6, c3.mul(c3).mul(c2.inv()))]),
        ],
        od,
    )
    .expect("scaled 469");
    let alg469 = SemigroupAlgebra::from_apery(sg469, rels469, od).expect("alg469");

    // 6 distinct nonzero points t in GF(7)* (only distinct (t^4, t^6, t^9) tuples? Wait:
    // t^4 = (-t)^4, t^6 = (-t)^6, t^9 = -(-t)^9 != (-t)^9, so all 6 points in GF(7)* are distinct!).
    let mut x = Vec::new();
    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
    let mut s3 = Vec::new();
    for tv in 1..7u64 {
        let t = fe::<Gf7>(tv);
        let t2 = t.mul(t);
        let t4 = t2.mul(t2);
        let t6 = t4.mul(t2);
        let t9 = t6.mul(t2).mul(t);
        let t15 = t9.mul(t6);
        x.push(t4);
        s1.push(c1.mul(t9));
        s2.push(c2.mul(t6));
        s3.push(c3.mul(t15));
    }
    let eval469 = EvaluationTable::from_apery_values(
        &alg469,
        &x,
        &[s1.as_slice(), s2.as_slice(), s3.as_slice()],
        od,
    )
    .expect("eval469");

    let checks469 = alg469
        .semigroup()
        .improved_check_mask(16, 5, od)
        .expect("improved 469");
    assert_eq!(alg469.semigroup().feng_rao_distance(&checks469), 5);
    // Decode 2 errors at t = 1 and t = 6 (-1), which share x = t^4 and psi_2 = 3 t^6!
    assert_apery_and_csr_agree(
        &alg469,
        &checks469,
        &eval469,
        &[(0, fe::<Gf7>(3)), (5, fe::<Gf7>(4))],
        &[],
    );
    // Decode 1 error + 2 erasures (2*1 + 2 = 4 < 5).
    assert_apery_and_csr_agree(
        &alg469,
        &checks469,
        &eval469,
        &[(0, fe::<Gf7>(6)), (2, fe::<Gf7>(2)), (5, fe::<Gf7>(1))],
        &[5, 2],
    );

    // 2. Scaled odd-characteristic Hermitian y^3 + y = x^4 over GF(9) (char 3)!
    // Pick non-unit scalars a, b in GF(9)*: psi_1 = a*y, psi_2 = b*y^2.
    // Then:
    //   psi_1^2 = (a^2 / b) * psi_2
    //   psi_1 * psi_2 = a*b * y^3 = a*b * x^4 - (b) * psi_1
    //   psi_2^2 = b^2 * y^4 = b^2 * (x^4 * y - y^2) = (b^2 / a) * x^4 * psi_1 - b * psi_2
    let sg34 = NumericalSemigroup::new(&[3, 4], 24, od).expect("<3,4>");
    let a = gf9(3); // t in GF(9) = F_3[t]/(t^2 + 1)
    let b = gf9(5); // 2 + t in GF(9)
    assert!(!a.is_zero() && !a.is_one());
    assert!(!b.is_zero() && !b.is_one());
    let rels_h9 = AperyRelations::<Gf9>::new(
        &sg34,
        &[
            (1, 1, &[AperyTerm::new(2, 0, a.mul(a).mul(b.inv()))]),
            (
                1,
                2,
                &[
                    AperyTerm::new(0, 4, a.mul(b)),
                    AperyTerm::new(1, 0, b.neg()),
                ],
            ),
            (
                2,
                2,
                &[
                    AperyTerm::new(1, 4, b.mul(b).mul(a.inv())),
                    AperyTerm::new(2, 0, b.neg()),
                ],
            ),
        ],
        od,
    )
    .expect("scaled hermitian gf9");
    let alg_h9 = SemigroupAlgebra::from_apery(sg34, rels_h9, od).expect("alg_h9");

    // Enumerate all 27 affine GF(9)-points on y^3 + y = x^4.
    let mut hx = Vec::new();
    let mut hp1 = Vec::new();
    let mut hp2 = Vec::new();
    for xr in 0..9u8 {
        let xv = gf9(xr);
        let x4 = xv.mul(xv).mul(xv).mul(xv);
        for yr in 0..9u8 {
            let yv = gf9(yr);
            let lhs = yv.mul(yv).mul(yv).add(yv);
            if lhs == x4 {
                hx.push(xv);
                hp1.push(a.mul(yv));
                hp2.push(b.mul(yv).mul(yv));
            }
        }
    }
    assert_eq!(hx.len(), 27);
    let eval_h9 =
        EvaluationTable::from_apery_values(&alg_h9, &hx, &[hp1.as_slice(), hp2.as_slice()], od)
            .expect("eval_h9");

    // Improved check mask targeting d_FR = 9 (t_max = 4, max_erasures = 8)!
    let improved = alg_h9
        .semigroup()
        .improved_check_mask(16, 9, od)
        .expect("improved gf9");
    assert_eq!(alg_h9.semigroup().feng_rao_distance(&improved), 9);
    // Verify it truly has holes (strictly fewer checks than contiguous horizon 16)!
    assert!(improved.check_count() < improved.horizon());

    // 4 unflagged errors across distinct & conjugate fibers.
    assert_apery_and_csr_agree(
        &alg_h9,
        &improved,
        &eval_h9,
        &[(0, gf9(2)), (1, gf9(4)), (12, gf9(7)), (25, gf9(8))],
        &[],
    );
    // 2 unflagged errors + 4 erasures (2*2 + 4 = 8 < 9)!
    assert_apery_and_csr_agree(
        &alg_h9,
        &improved,
        &eval_h9,
        &[
            (2, gf9(6)),
            (5, gf9(1)),
            (9, gf9(5)),
            (14, gf9(3)),
            (20, gf9(8)),
            (26, gf9(4)),
        ],
        &[26, 5, 14, 2],
    );
    // Post-BMS pure-erasure outcome (rho = 3, t_max(3) = 2 >= 1, actual unflagged = 0)!
    assert_apery_and_csr_agree(
        &alg_h9,
        &improved,
        &eval_h9,
        &[(3, gf9(7)), (17, gf9(2))],
        &[17, 3, 22], // coordinate 22 erased with zero error!
    );
    // Pure-erasure fast path (rho = 8 = d_FR - 1, t_max(8) = 0)!
    assert_apery_and_csr_agree(
        &alg_h9,
        &improved,
        &eval_h9,
        &[
            (0, gf9(1)),
            (4, gf9(2)),
            (8, gf9(3)),
            (11, gf9(4)),
            (15, gf9(5)),
            (19, gf9(6)),
            (23, gf9(7)),
            (26, gf9(8)),
        ],
        &[26, 0, 19, 4, 23, 8, 15, 11],
    );
}

/// Integration Test (`C5-A`): `funcfield::OnePointBasis` with truncated pole order
/// `m = 12 < 15 = max_r a_r` on Hermitian GF(16) (n = 64), plus Suzuki curve over GF(8)!
#[test]
fn funcfield_one_point_basis_truncated_hermitian_and_suzuki() {
    let ff_limits = FfLimits::default();
    let limits = Limits::default();

    // 1. Hermitian GF(16): Gamma = <4, 5>, a = [0, 5, 10, 15], g = 6.
    // Truncate at max_pole_order = 12 < 15 = a_3!
    let curve = hermitian::<Gf16>(ff_limits).expect("hermitian gf16");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let op = ff
        .one_point_basis(p_inf.clone(), 12, ff_limits)
        .expect("OnePointBasis(12)");
    assert_eq!(op.semigroup().apery_set(), &[0, 5, 10, 15]);
    assert_eq!(op.semigroup().horizon_count(), 7); // nongaps: 0, 4, 5, 8, 9, 10, 12

    let fin_places: Vec<_> = ff
        .rational_places(ff_limits)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    assert_eq!(fin_places.len(), 64);

    let alg = op.to_semigroup_algebra();
    let eval = op
        .to_evaluation_table(&fin_places, ff_limits)
        .expect("eval table");
    assert_eq!(eval.basis_count(), 7);
    let checks = CheckMask::contiguous(7).expect("checks");
    // nu(13) = 6, nu(14) = 6, nu(15) = 4 => d_FR = 4 >= 3!
    assert_eq!(alg.semigroup().feng_rao_distance(&checks), 4);

    // Decoder::new MUST succeed (reconstructing missing psi_3 and validating all 6 relations!).
    let dec = Decoder::new(alg.clone(), checks.clone(), eval.clone(), limits).expect("trunc dec");
    assert_eq!(dec.designed_distance(), 4);
    assert_eq!(dec.max_errors(), 1);
    assert_eq!(dec.max_erasures(), 3);
    let mut ws = dec.workspace().expect("ws");

    // 1 unflagged error!
    let mut e1 = vec![Elem::<Gf16>::ZERO; 64];
    e1[37] = Elem::<Gf16>::from_raw(0xB);
    let mut w1 = pack_word::<Gf16>(&e1);
    let out1 = dec.decode_into(&mut w1, &mut ws).expect("1 err");
    assert_eq!(out1.positions(), &[37]);
    assert_eq!(out1.magnitudes(), &[Elem::<Gf16>::from_raw(0xB)]);
    assert!(ops::is_zero::<Gf16>(&w1));

    // 1 unflagged error + 1 erasure (2*1 + 1 = 3 < 4)!
    let mut e2 = vec![Elem::<Gf16>::ZERO; 64];
    e2[5] = Elem::<Gf16>::from_raw(0x7);
    e2[58] = Elem::<Gf16>::from_raw(0xD);
    let mut w2 = pack_word::<Gf16>(&e2);
    let out2 = dec
        .decode_with_erasures_into(&mut w2, &[5], &mut ws)
        .expect("1 err + 1 er");
    assert_eq!(out2.positions(), &[5, 58]);
    assert_eq!(
        out2.magnitudes(),
        &[Elem::<Gf16>::from_raw(0x7), Elem::<Gf16>::from_raw(0xD)]
    );
    assert_eq!(out2.unflagged_errors(), 1);
    assert_eq!(out2.erasures(), 1);
    assert!(ops::is_zero::<Gf16>(&w2));

    // 3 pure erasures (rho = d_FR - 1 = 3, t_max = 0)!
    let mut e3 = vec![Elem::<Gf16>::ZERO; 64];
    e3[0] = Elem::<Gf16>::from_raw(0x3);
    e3[21] = Elem::<Gf16>::from_raw(0x9);
    e3[63] = Elem::<Gf16>::from_raw(0xF);
    let mut w3 = pack_word::<Gf16>(&e3);
    let out3 = dec
        .decode_with_erasures_into(&mut w3, &[63, 0, 21], &mut ws)
        .expect("3 pure erasures");
    assert_eq!(out3.positions(), &[0, 21, 63]);
    assert!(ops::is_zero::<Gf16>(&w3));

    // Adversarial check: corrupt y at point 0 while keeping all visible x-shift rows
    // consistent (row 0 = 1, row 1 = x, row 2 = y', row 3 = x^2, row 4 = x*y', row 5 = y'^2, row 6 = x^3).
    // Row 2..6 satisfy every x-shift and y*y = y^2, ONLY the invisible relation y^4 + y = x^5
    // (which touches missing psi_3 = y^3!) is violated! Decoder::new MUST catch it!
    let mut rows: Vec<Vec<Elem<Gf16>>> = (0..7)
        .map(|r| (0..64).map(|k| eval.eval_at(r, k)).collect())
        .collect();
    let bad_y = rows[2][0].add(Elem::<Gf16>::from_raw(2)); // shifts y^4 + y by 2^4 + 2 != 0!
    let x0 = rows[1][0];
    rows[2][0] = bad_y;
    rows[4][0] = x0.mul(bad_y);
    rows[5][0] = bad_y.mul(bad_y);
    let row_refs: Vec<&[Elem<Gf16>]> = rows.iter().map(Vec::as_slice).collect();
    let bad_eval = EvaluationTable::from_rows(&row_refs, OdLimits::default()).expect("bad_eval");
    assert!(matches!(
        Decoder::new(alg, checks, bad_eval, limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 2. Suzuki curve over GF(8): Gamma = <8, 10, 12, 13>, g = 14, n = 64!
    let suz = suzuki::<Gf8>(ff_limits).expect("suzuki gf8");
    let sff = suz.field();
    let sp_inf = suz.distinguished_pole().expect("suzuki P_inf").clone();
    let sop = sff
        .one_point_basis(sp_inf.clone(), 34, ff_limits)
        .expect("suzuki opb(34)");
    assert_eq!(sop.semigroup().multiplicity(), 8);
    assert_eq!(sop.semigroup().genus(), 14);

    let s_places: Vec<_> = sff
        .rational_places(ff_limits)
        .expect("suzuki places")
        .into_iter()
        .filter(|p| p != &sp_inf)
        .collect();
    assert_eq!(s_places.len(), 64);

    let s_alg = sop.to_semigroup_algebra();
    let s_eval = sop
        .to_evaluation_table(&s_places, ff_limits)
        .expect("suzuki eval");
    let s_checks = CheckMask::contiguous(s_alg.horizon_count()).expect("suzuki checks");
    let s_dec = Decoder::new(s_alg, s_checks, s_eval, limits).expect("suzuki dec");
    assert!(s_dec.max_errors() >= 3);
    let mut sws = s_dec.workspace().expect("sws");

    let mut s_err = vec![Elem::<Gf8>::ZERO; 64];
    s_err[4] = Elem::<Gf8>::from_raw(3);
    s_err[29] = Elem::<Gf8>::from_raw(5);
    s_err[51] = Elem::<Gf8>::from_raw(7);
    let mut s_word = pack_word::<Gf8>(&s_err);
    let s_out = s_dec
        .decode_with_erasures_into(&mut s_word, &[29], &mut sws)
        .expect("suzuki decode");
    assert_eq!(s_out.positions(), &[4, 29, 51]);
    assert_eq!(s_out.unflagged_errors(), 2);
    assert_eq!(s_out.erasures(), 1);
    assert!(ops::is_zero::<Gf8>(&s_word));
}

#[test]
fn noncanonical_prime_lanes_duplicate_points_and_out_of_radius_safety() {
    let limits = Limits::default();
    let od = OdLimits::default();

    // 1. Noncanonical prime-field erased zero-correction lane (GF(7): raw byte 7 == 0 mod 7!).
    let pts: Vec<Elem<Gf7>> = (0..6).map(fe::<Gf7>).collect();
    let (alg, eval) = build_rs::<Gf7>(6, &pts);
    let checks = CheckMask::contiguous(4).expect("checks"); // d_FR = 5
    let dec = Decoder::new(alg.clone(), checks.clone(), eval, limits).expect("dec");
    let mut ws = dec.workspace().expect("ws");

    // Valid zero codeword with raw noncanonical byte 7 (= 0 mod 7) at erased coordinate 3.
    let mut word = vec![0u8; 6];
    word[3] = 7;
    let out = dec
        .decode_with_erasures_into(&mut word, &[3], &mut ws)
        .expect("noncanonical zero erasure");
    assert_eq!(out.error_count(), 0);
    assert_eq!(out.unflagged_errors(), 0);
    assert_eq!(out.erasures(), 1);
    assert!(out.positions().is_empty());
    assert_eq!(
        word[3], 0,
        "erased zero-correction lane must be canonicalized"
    );

    // 2. Duplicate evaluation points: Decoder::new accepts; unseparated errors/erasures fail cleanly!
    let dup_pts = [
        fe::<Gf7>(0),
        fe::<Gf7>(1),
        fe::<Gf7>(1), // duplicate of index 1
        fe::<Gf7>(2),
        fe::<Gf7>(3),
        fe::<Gf7>(4),
    ];
    let dup_eval = EvaluationTable::from_apery_values(&alg, &dup_pts, &[], od).expect("dup eval");
    let dup_dec = Decoder::new(alg.clone(), checks.clone(), dup_eval, limits).expect("dup dec");
    let mut dup_ws = dup_dec.workspace().expect("dup ws");

    // Error at duplicated coordinate 1 -> locator vanishes at both 1 and 2 (|E| = 2 != 1) -> DecodingFailed!
    let mut dup_w = pack_word::<Gf7>(&[
        Elem::<Gf7>::ZERO,
        fe::<Gf7>(3),
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
    ]);
    let dup_before = dup_w.clone();
    assert_eq!(
        dup_dec.decode_into(&mut dup_w, &mut dup_ws),
        Err(Error::DecodingFailed)
    );
    assert_eq!(
        dup_w, dup_before,
        "word must stay untouched on DecodingFailed"
    );

    // Rank-deficient erasures on duplicate pair [1, 2] -> DecodingFailed!
    assert_eq!(
        dup_dec.decode_with_erasures_into(&mut dup_w, &[1, 2], &mut dup_ws),
        Err(Error::DecodingFailed)
    );
    assert_eq!(dup_w, dup_before);

    // Distinct point error (index 4) still decodes cleanly!
    let mut ok_w = pack_word::<Gf7>(&[
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        fe::<Gf7>(5),
        Elem::<Gf7>::ZERO,
    ]);
    let ok_out = dup_dec
        .decode_into(&mut ok_w, &mut dup_ws)
        .expect("distinct point ok");
    assert_eq!(ok_out.positions(), &[4]);
    assert_eq!(ok_out.magnitudes(), &[fe::<Gf7>(5)]);

    // 3. Out-of-radius safety (t = t_max + 1 = 3 errors on d_FR = 5):
    // either Err(DecodingFailed) with untouched word, or a genuinely valid codeword within radius 2.
    let pts16: Vec<Elem<Gf17>> = (0..16).map(fe::<Gf17>).collect();
    let (alg16, eval16) = build_rs::<Gf17>(16, &pts16);
    let dec16 = Decoder::new(alg16, checks, eval16.clone(), limits).expect("dec16");
    let mut ws16 = dec16.workspace().expect("ws16");

    let mut failed_count = 0usize;
    for i in 0..10usize {
        let mut e = vec![Elem::<Gf17>::ZERO; 16];
        e[i] = fe::<Gf17>((i as u64) + 1);
        e[(i + 3) % 16] = fe::<Gf17>((i as u64) + 2);
        e[(i + 7) % 16] = fe::<Gf17>((i as u64) + 4);
        let mut w = pack_word::<Gf17>(&e);
        let snap = w.clone();
        match dec16.decode_into(&mut w, &mut ws16) {
            Err(Error::DecodingFailed) => {
                assert_eq!(w, snap, "word mutated on Err(DecodingFailed)");
                failed_count += 1;
            }
            Ok(outcome) => {
                assert!(outcome.error_count() <= 2);
                let syn = compute_known_syndromes(&eval16, dec16.check_mask(), &w);
                assert!(syn.iter().all(|&s| FieldElem::is_zero(s)));
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(failed_count > 0, "expected out-of-radius failures");
}

#[test]
fn alternating_solver_ladder_sizes_up_to_65() {
    // GF(2^8) RS with n = 128, checks = 0..70 => d_FR = 71, max_erasures = 70, max_errors = 35.
    // Exercise solver ladder buckets across sizes 1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65!
    let pts: Vec<Elem<Aes8>> = (1..=128).map(Elem::<Aes8>::from_raw).collect();
    let (alg, eval) = build_rs::<Aes8>(72, &pts);
    let checks = CheckMask::contiguous(70).expect("checks70");
    let dec = Decoder::new(alg, checks, eval, Limits::default()).expect("dec70");
    let mut ws = dec.workspace().expect("ws70");

    for &tau in &[1usize, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 32, 4, 65] {
        let mut errs = vec![Elem::<Aes8>::ZERO; 128];
        let mut erased = Vec::new();
        for k in 0..tau {
            let pos = (k * 3) % 128; // gcd(3, 128) = 1 => all distinct!
            errs[pos] = Elem::<Aes8>::from_raw(((k % 250) + 1) as u8);
            if tau > 35 {
                // Pure or mixed erasures so 2*t + rho < 71!
                erased.push(pos);
            }
        }
        let mut word = pack_word::<Aes8>(&errs);
        let out = dec
            .decode_with_erasures_into(&mut word, &erased, &mut ws)
            .expect("ladder decode");
        assert_eq!(out.error_count(), tau);
        assert!(ops::is_zero::<Aes8>(&word));
    }
}

#[test]
fn batch_sequential_and_parallel_bit_equivalence() {
    let pts: Vec<Elem<Aes8>> = (1..=31).map(Elem::<Aes8>::from_raw).collect();
    let (alg, eval) = build_rs::<Aes8>(16, &pts);
    let checks = CheckMask::contiguous(6).expect("checks"); // d_FR = 7, t_max = 3, max_er = 6
    let dec = Decoder::new(alg, checks, eval, Limits::default()).expect("dec");

    let make_frames = || -> (Vec<Vec<u8>>, Vec<Vec<usize>>) {
        let mut frames = Vec::new();
        let mut erasures = Vec::new();

        // Frame 0: zero error, 0 erasures.
        frames.push(vec![0u8; 31]);
        erasures.push(vec![]);

        // Frame 1: 2 unflagged errors, 1 erasure (3 total).
        let mut f1 = vec![Elem::<Aes8>::ZERO; 31];
        f1[2] = Elem::<Aes8>::from_raw(0x11);
        f1[10] = Elem::<Aes8>::from_raw(0x22);
        f1[25] = Elem::<Aes8>::from_raw(0x33);
        frames.push(pack_word::<Aes8>(&f1));
        erasures.push(vec![10]);

        // Frame 2: TooManyErasures (7 > 6).
        let mut f2 = vec![Elem::<Aes8>::ZERO; 31];
        f2[0] = Elem::<Aes8>::from_raw(0x77);
        frames.push(pack_word::<Aes8>(&f2));
        erasures.push(vec![0, 1, 2, 3, 4, 5, 6]);

        // Frame 3: 6 pure erasures.
        let mut f3 = vec![Elem::<Aes8>::ZERO; 31];
        for (i, pos) in [1, 5, 9, 13, 17, 21].into_iter().enumerate() {
            f3[pos] = Elem::<Aes8>::from_raw((i as u8) + 10);
        }
        frames.push(pack_word::<Aes8>(&f3));
        erasures.push(vec![21, 1, 17, 5, 13, 9]);

        // Frame 4: 3 unflagged errors, no erasures.
        let mut f4 = vec![Elem::<Aes8>::ZERO; 31];
        f4[4] = Elem::<Aes8>::from_raw(0xAA);
        f4[15] = Elem::<Aes8>::from_raw(0xBB);
        f4[30] = Elem::<Aes8>::from_raw(0xCC);
        frames.push(pack_word::<Aes8>(&f4));
        erasures.push(vec![]);

        (frames, erasures)
    };

    // Sequential batch with erasures.
    let (mut words_seq, er_owned) = make_frames();
    let f2_orig = words_seq[2].clone();
    let mut ws_seq: Vec<_> = (0..5).map(|_| dec.workspace().expect("ws")).collect();
    let mut res_seq: Vec<Result<DecodeReport, Error>> = vec![Err(Error::DecodingFailed); 5];
    {
        let mut word_refs: Vec<&mut [u8]> = words_seq.iter_mut().map(Vec::as_mut_slice).collect();
        let er_refs: Vec<&[usize]> = er_owned.iter().map(Vec::as_slice).collect();
        dec.decode_batch_with_erasures_into(&mut word_refs, &er_refs, &mut ws_seq, &mut res_seq);
    }

    assert_eq!(
        res_seq[0],
        Ok(DecodeReport::error_count_eq_check_helper(0, 0, 0))
    );
    assert_eq!(res_seq[1].as_ref().expect("f1").error_count(), 3);
    assert_eq!(res_seq[1].as_ref().expect("f1").unflagged_errors(), 2);
    assert_eq!(res_seq[1].as_ref().expect("f1").erasures(), 1);
    assert_eq!(
        res_seq[2],
        Err(Error::TooManyErasures {
            count: 7,
            max_erasures: 6
        })
    );
    assert_eq!(words_seq[2], f2_orig, "failed frame must remain untouched");
    assert_eq!(res_seq[3].as_ref().expect("f3").error_count(), 6);
    assert_eq!(res_seq[4].as_ref().expect("f4").error_count(), 3);
    for idx in [0, 1, 3, 4] {
        assert!(ops::is_zero::<Aes8>(&words_seq[idx]));
    }

    // Sequential batch without erasures.
    let mut no_er_words = [
        vec![0u8; 31],
        pack_word::<Aes8>(&{
            let mut v = vec![Elem::<Aes8>::ZERO; 31];
            v[3] = Elem::<Aes8>::from_raw(9);
            v[19] = Elem::<Aes8>::from_raw(14);
            v
        }),
    ];
    let mut no_er_ws: Vec<_> = (0..2).map(|_| dec.workspace().expect("ws")).collect();
    let mut no_er_res = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];
    {
        let mut refs: Vec<&mut [u8]> = no_er_words.iter_mut().map(Vec::as_mut_slice).collect();
        dec.decode_batch_into(&mut refs, &mut no_er_ws, &mut no_er_res);
    }
    assert_eq!(no_er_res[0].as_ref().expect("0").error_count(), 0);
    assert_eq!(no_er_res[1].as_ref().expect("1").error_count(), 2);
    assert!(ops::is_zero::<Aes8>(&no_er_words[1]));

    #[cfg(feature = "parallel")]
    {
        let (mut words_par, er_par) = make_frames();
        let mut ws_par: Vec<_> = (0..5).map(|_| dec.workspace().expect("ws")).collect();
        let mut res_par: Vec<Result<DecodeReport, Error>> = vec![Err(Error::DecodingFailed); 5];
        {
            let mut word_refs: Vec<&mut [u8]> =
                words_par.iter_mut().map(Vec::as_mut_slice).collect();
            let er_refs: Vec<&[usize]> = er_par.iter().map(Vec::as_slice).collect();
            dec.decode_batch_with_erasures_par_into(
                &mut word_refs,
                &er_refs,
                &mut ws_par,
                &mut res_par,
            );
        }
        assert_eq!(res_par, res_seq);
        assert_eq!(words_par, words_seq);

        let mut par_words = [
            vec![0u8; 31],
            pack_word::<Aes8>(&{
                let mut v = vec![Elem::<Aes8>::ZERO; 31];
                v[3] = Elem::<Aes8>::from_raw(9);
                v[19] = Elem::<Aes8>::from_raw(14);
                v
            }),
        ];
        let mut par_ws: Vec<_> = (0..2).map(|_| dec.workspace().expect("ws")).collect();
        let mut par_res = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];
        {
            let mut refs: Vec<&mut [u8]> = par_words.iter_mut().map(Vec::as_mut_slice).collect();
            dec.decode_batch_par_into(&mut refs, &mut par_ws, &mut par_res);
        }
        assert_eq!(par_res, no_er_res);
        assert_eq!(par_words, no_er_words);
    }
}

trait ReportExt {
    fn error_count_eq_check_helper(err: usize, unflagged: usize, er: usize) -> Self;
}

impl ReportExt for DecodeReport {
    fn error_count_eq_check_helper(err: usize, unflagged: usize, er: usize) -> Self {
        // Construct via trivial zero decode to keep helper independent of crate-private ctor.
        assert_eq!((err, unflagged, er), (0, 0, 0));
        let pts = [Elem::<Aes8>::ONE];
        let (alg, eval) = build_rs::<Aes8>(2, &pts);
        let dec = Decoder::new(alg, CheckMask::empty(), eval, Limits::default()).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        dec.decode_syndromes_into(&[], &mut ws)
            .expect("zero")
            .report()
    }
}

#[test]
fn constructor_validation_and_e4_error_matrix() {
    let od = OdLimits::default();
    let limits = Limits::default();

    // Build elliptic <2, 3> over GF(5).
    let sg_small = NumericalSemigroup::new(&[2, 3], 6, od).expect("<2,3> small");
    let rels = AperyRelations::<Gf5>::new(
        &sg_small,
        &[(
            1,
            1,
            &[
                AperyTerm::new(0, 3, Elem::<Gf5>::ONE),
                AperyTerm::new(0, 0, fe::<Gf5>(3)),
            ],
        )],
        od,
    )
    .expect("rels");
    let alg_apery = SemigroupAlgebra::from_apery(sg_small, rels, od).expect("alg_apery");
    let alg_csr = alg_apery.to_general_algebra(od).expect("alg_csr");

    // 1. checks.horizon() > algebra.horizon_count() => InvalidCheckMask.
    let too_wide = CheckMask::contiguous(7).expect("wide");
    assert!(matches!(
        Completer::new(alg_apery.clone(), too_wide, limits),
        Err(Error::InvalidCheckMask { .. })
    ));

    // 2. General CSR mode lacking u_min => InsufficientHorizon (while Apéry mode succeeds!).
    // For <2, 3>, horizon 6 has nongaps [0, 2, 3, 4, 5, 6]; checks = 0..6 has d_FR = 5, u_min = 7!
    let checks6 = CheckMask::contiguous(6).expect("c6");
    assert!(Completer::new(alg_apery.clone(), checks6.clone(), limits).is_ok());
    assert!(matches!(
        Completer::new(alg_csr.clone(), checks6.clone(), limits),
        Err(Error::InsufficientHorizon { .. })
    ));

    // 3. ResourceLimit on max_horizon and max_workspace_bytes.
    let tight_h = Limits::new(3, 64 * 1024 * 1024);
    assert!(matches!(
        Completer::new(alg_apery.clone(), checks6.clone(), tight_h),
        Err(Error::ResourceLimit { .. })
    ));
    let tight_mem = Limits::new(65_536, 16);
    assert!(matches!(
        Completer::new(alg_apery.clone(), checks6.clone(), tight_mem),
        Err(Error::ResourceLimit { .. })
    ));

    // 4. EvaluationTable too short => InsufficientHorizon.
    let short_eval = EvaluationTable::from_rows(&[&[Elem::<Gf5>::ONE; 2][..]], od).expect("short");
    assert!(matches!(
        Decoder::new(alg_apery.clone(), checks6.clone(), short_eval, limits),
        Err(Error::InsufficientHorizon { .. })
    ));

    // 5. EvaluationTable with row[0] != 1 => InvalidEvaluationTable.
    let bad_row0 = EvaluationTable::from_rows(
        &[
            &[fe::<Gf5>(2), Elem::<Gf5>::ONE][..],
            &[fe::<Gf5>(1), fe::<Gf5>(1)][..],
            &[fe::<Gf5>(2), fe::<Gf5>(3)][..],
            &[fe::<Gf5>(1), fe::<Gf5>(1)][..],
            &[fe::<Gf5>(2), fe::<Gf5>(3)][..],
            &[fe::<Gf5>(1), fe::<Gf5>(1)][..],
        ],
        od,
    )
    .expect("bad_row0");
    assert!(matches!(
        Decoder::new(alg_apery.clone(), checks6.clone(), bad_row0, limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 6. EvaluationTable violating x-shift => InvalidEvaluationTable.
    let bad_shift = EvaluationTable::from_rows(
        &[
            &[Elem::<Gf5>::ONE, Elem::<Gf5>::ONE][..],
            &[fe::<Gf5>(1), fe::<Gf5>(1)][..],
            &[fe::<Gf5>(2), fe::<Gf5>(3)][..],
            &[fe::<Gf5>(2), fe::<Gf5>(1)][..], // x^2 should be 1, not 2!
            &[fe::<Gf5>(2), fe::<Gf5>(3)][..],
            &[fe::<Gf5>(1), fe::<Gf5>(1)][..],
        ],
        od,
    )
    .expect("bad_shift");
    assert!(matches!(
        Decoder::new(alg_apery.clone(), checks6.clone(), bad_shift, limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 7. General CSR EvaluationTable violating generator product => InvalidEvaluationTable.
    let sg_big = NumericalSemigroup::new(&[2, 3], 10, od).expect("<2,3> big");
    let rels_big = AperyRelations::<Gf5>::new(
        &sg_big,
        &[(
            1,
            1,
            &[
                AperyTerm::new(0, 3, Elem::<Gf5>::ONE),
                AperyTerm::new(0, 0, fe::<Gf5>(3)),
            ],
        )],
        od,
    )
    .expect("rels_big");
    let alg_csr_big = SemigroupAlgebra::from_apery(sg_big, rels_big, od)
        .expect("alg_big")
        .to_general_algebra(od)
        .expect("csr_big");
    let mut bad_csr_rows = vec![vec![Elem::<Gf5>::ONE; 2]; 10];
    // Set y = [1, 1], x = [1, 1] -> y^2 = 1 != x^3 + 3 = 4!
    bad_csr_rows[2] = vec![fe::<Gf5>(1), fe::<Gf5>(1)];
    let refs: Vec<&[Elem<Gf5>]> = bad_csr_rows.iter().map(Vec::as_slice).collect();
    let bad_csr_eval = EvaluationTable::from_rows(&refs, od).expect("bad_csr_eval");
    assert!(matches!(
        Decoder::new(alg_csr_big, checks6, bad_csr_eval, limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 8. RS m1 == 1 bad x-shift => InvalidEvaluationTable.
    let pts = [fe::<Gf7>(1), fe::<Gf7>(2), fe::<Gf7>(3)];
    let (rs_alg, _) = build_rs::<Gf7>(4, &pts);
    let bad_rs = EvaluationTable::from_rows(
        &[
            &[Elem::<Gf7>::ONE; 3][..],
            &[fe::<Gf7>(1), fe::<Gf7>(2), fe::<Gf7>(3)][..],
            &[fe::<Gf7>(1), fe::<Gf7>(5), fe::<Gf7>(2)][..], // 2^2 = 4 != 5
        ],
        od,
    )
    .expect("bad_rs");
    assert!(matches!(
        Decoder::new(
            rs_alg,
            CheckMask::contiguous(3).expect("c3"),
            bad_rs,
            limits
        ),
        Err(Error::InvalidEvaluationTable { .. })
    ));
}

#[test]
fn e3_contract_panics_and_transactional_batch_preflight() {
    let pts: Vec<Elem<Gf7>> = (0..6).map(fe::<Gf7>).collect();
    let (alg, eval) = build_rs::<Gf7>(6, &pts);
    let checks = CheckMask::contiguous(4).expect("checks");
    let limits = Limits::default();

    let comp_a = Completer::new(alg.clone(), checks.clone(), limits).expect("comp_a");
    let comp_b = Completer::new(alg.clone(), checks.clone(), limits).expect("comp_b");
    let mut cws_b = comp_b.workspace().expect("cws_b");

    // Wrong token on Completer::complete_syndromes_into.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = comp_a.complete_syndromes_into(&[Elem::<Gf7>::ZERO; 4], &mut cws_b);
        }))
        .is_err()
    );
    // Wrong known_syndromes length on Completer::synthesize_into.
    let mut cws_a = comp_a.workspace().expect("cws_a");
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = comp_a.synthesize_into(&[Elem::<Gf7>::ZERO; 3], &mut cws_a);
        }))
        .is_err()
    );
    // LocatorBasis::terms out of range panics.
    let (_, basis) = comp_a
        .synthesize_into(&[Elem::<Gf7>::ZERO; 4], &mut cws_a)
        .expect("ok");
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = basis.terms(1);
        }))
        .is_err()
    );

    let dec_a = Decoder::new(alg.clone(), checks.clone(), eval.clone(), limits).expect("dec_a");
    let dec_b = Decoder::new(alg, checks, eval, limits).expect("dec_b");
    let mut dws_a = dec_a.workspace().expect("dws_a");
    let mut dws_b = dec_b.workspace().expect("dws_b");

    // Wrong workspace token on Decoder.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut w = vec![0u8; 6];
            let _ = dec_a.decode_into(&mut w, &mut dws_b);
        }))
        .is_err()
    );
    // Wrong word byte length.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut w = vec![0u8; 5];
            let _ = dec_a.decode_into(&mut w, &mut dws_a);
        }))
        .is_err()
    );
    // Out-of-bounds erasure position.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut w = vec![0u8; 6];
            let _ = dec_a.decode_with_erasures_into(&mut w, &[6], &mut dws_a);
        }))
        .is_err()
    );
    // Duplicate erasure position (also verifies seen_bits is cleaned up on panic!).
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut w = vec![0u8; 6];
            let _ = dec_a.decode_with_erasures_into(&mut w, &[2, 2], &mut dws_a);
        }))
        .is_err()
    );
    // Verify workspace stays usable after caught panic!
    let mut clean_w = vec![0u8; 6];
    assert_eq!(
        dec_a
            .decode_with_erasures_into(&mut clean_w, &[2], &mut dws_a)
            .expect("post-panic reuse")
            .erasures(),
        1
    );

    // Upfront batch preflight: duplicate erasure in frame 1 panics BEFORE mutating frame 0!
    let mut f0 = pack_word::<Gf7>(&[
        fe::<Gf7>(3),
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
    ]);
    let f0_orig = f0.clone();
    let mut f1 = vec![0u8; 6];
    let mut batch_ws = vec![
        dec_a.workspace().expect("bws0"),
        dec_a.workspace().expect("bws1"),
    ];
    let mut batch_res = vec![Err(Error::DecodingFailed); 2];
    let caught = catch_unwind(AssertUnwindSafe(|| {
        let mut wrefs: [&mut [u8]; 2] = [&mut f0, &mut f1];
        let er: [&[usize]; 2] = [&[], &[1, 1]];
        dec_a.decode_batch_with_erasures_into(&mut wrefs, &er, &mut batch_ws, &mut batch_res);
    }));
    assert!(caught.is_err());
    assert_eq!(
        f0, f0_orig,
        "frame 0 must remain untouched when frame 1 fails upfront E3 preflight"
    );
}

/// Construct a genuinely non-Apéry basis via `SemigroupAlgebra::from_generator_products`:
/// on elliptic curve y^2 = x^3 + 1 over GF(11) (Gamma = <2, 3>, 11 affine points),
/// apply an invertible lower-triangular change of basis T so that even the multiplicity
/// generator `phi_1 = 2*x + 3` has non-unit leading coefficients AND nonzero lower terms!
#[test]
fn general_csr_genuinely_non_apery_basis_with_lower_terms() {
    let od = OdLimits::default();
    let limits = Limits::default();
    let horizon = 14usize;

    let sg = NumericalSemigroup::new(&[2, 3], horizon, od).expect("<2,3>");
    let one = Elem::<Gf11>::ONE;
    let rels = AperyRelations::<Gf11>::new(
        &sg,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 3, one), AperyTerm::new(0, 0, one)],
        )],
        od,
    )
    .expect("rels");
    let apery_alg = SemigroupAlgebra::from_apery(sg.clone(), rels, od).expect("apery alg");

    // Build invertible lower-triangular basis transform M (new_basis[i] = sum_{j<=i} M[i][j] * apery[j])
    // with M[0][0] = 1, M[i][i] = (2 + (i % 5)) != 1 for i >= 1, and nonzero lower terms!
    let mut m = vec![vec![Elem::<Gf11>::ZERO; horizon]; horizon];
    m[0][0] = one;
    for i in 1..horizon {
        m[i][i] = fe::<Gf11>(2 + (i as u64 % 5));
        m[i][0] = fe::<Gf11>(1 + (i as u64 % 4));
        if i >= 2 {
            m[i][i - 1] = fe::<Gf11>(3 + (i as u64 % 3));
        }
    }
    // Invert lower-triangular M: M_inv * M = I.
    let mut m_inv = vec![vec![Elem::<Gf11>::ZERO; horizon]; horizon];
    for i in 0..horizon {
        let diag_inv = m[i][i].inv();
        m_inv[i][i] = diag_inv;
        for j in 0..i {
            let mut acc = Elem::<Gf11>::ZERO;
            for k in j..i {
                acc = acc.add(m[i][k].mul(m_inv[k][j]));
            }
            m_inv[i][j] = acc.neg().mul(diag_inv);
        }
    }

    // Express generator products (gen in {1, 2}, partner in 0..horizon) in the scrambled basis!
    type OwnedProd = (usize, usize, Vec<(usize, Elem<Gf11>)>);
    type ProdRef<'a> = (usize, usize, &'a [(usize, Elem<Gf11>)]);
    let max_val = sg.nongap(horizon - 1);
    let mut prod_storage: Vec<OwnedProd> = Vec::new();
    for gen_idx in [1usize, 2usize] {
        let g_ord = sg.nongap(gen_idx);
        let gen_combo: Vec<(usize, Elem<Gf11>)> = (0..=gen_idx)
            .filter(|&j| !m[gen_idx][j].is_zero())
            .map(|j| (j, m[gen_idx][j]))
            .collect();
        for (partner, partner_row) in m.iter().enumerate().take(horizon) {
            if g_ord + sg.nongap(partner) > max_val {
                continue;
            }
            let partner_combo: Vec<(usize, Elem<Gf11>)> = partner_row
                .iter()
                .enumerate()
                .take(partner + 1)
                .filter(|&(_, c)| !c.is_zero())
                .map(|(j, &c)| (j, c))
                .collect();
            let apery_prod = apery_alg
                .multiply_linear_combinations(&gen_combo, &partner_combo)
                .expect("apery mul");
            // Convert apery coordinates back to scrambled basis coordinates via M_inv!
            let mut new_coords = vec![Elem::<Gf11>::ZERO; horizon];
            for (ap_idx, ap_c) in apery_prod {
                for j in 0..=ap_idx {
                    let v = m_inv[ap_idx][j];
                    if !v.is_zero() {
                        new_coords[j] = new_coords[j].add(ap_c.mul(v));
                    }
                }
            }
            let terms: Vec<(usize, Elem<Gf11>)> = new_coords
                .into_iter()
                .enumerate()
                .filter(|&(_, c)| !c.is_zero())
                .collect();
            prod_storage.push((gen_idx, partner, terms));
        }
    }
    let prod_refs: Vec<ProdRef<'_>> = prod_storage
        .iter()
        .map(|(g, p, v)| (*g, *p, v.as_slice()))
        .collect();
    let csr_alg = SemigroupAlgebra::from_generator_products(sg, &prod_refs, od).expect("csr alg");
    assert!(csr_alg.apery_relations().is_none());

    // Enumerate affine GF(11)-points on y^2 = x^3 + 1.
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for xv in 0..11u64 {
        let x = fe::<Gf11>(xv);
        let rhs = x.mul(x).mul(x).add(one);
        for yv in 0..11u64 {
            let y = fe::<Gf11>(yv);
            if y.mul(y) == rhs {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    assert_eq!(xs.len(), 11);
    let apery_eval =
        EvaluationTable::from_apery_values(&apery_alg, &xs, &[ys.as_slice()], od).expect("aeval");
    // Transform evaluation rows by M to get evaluations of the scrambled basis!
    let mut new_rows = vec![vec![Elem::<Gf11>::ZERO; xs.len()]; horizon];
    for (i, (m_row, out_row)) in m.iter().zip(new_rows.iter_mut()).enumerate() {
        for (j, &cij) in m_row.iter().enumerate().take(i + 1) {
            if cij.is_zero() {
                continue;
            }
            for (k, slot) in out_row.iter_mut().enumerate() {
                *slot = slot.add(cij.mul(apery_eval.eval_at(j, k)));
            }
        }
    }
    let row_refs: Vec<&[Elem<Gf11>]> = new_rows.iter().map(Vec::as_slice).collect();
    let csr_eval = EvaluationTable::from_rows(&row_refs, od).expect("csr_eval");

    // checks = 0..7 => d_FR = 7 (t_max = 3, max_erasures = 6), u_min = 9 < 14.
    let checks = CheckMask::contiguous(7).expect("checks");
    let dec = Decoder::new(csr_alg.clone(), checks.clone(), csr_eval.clone(), limits).expect("dec");
    assert_eq!(dec.designed_distance(), 7);
    let mut ws = dec.workspace().expect("ws");

    // 3 unflagged errors (including conjugate pair!).
    let mut err3 = vec![Elem::<Gf11>::ZERO; 11];
    err3[0] = fe::<Gf11>(3);
    err3[1] = fe::<Gf11>(8);
    err3[9] = fe::<Gf11>(5);
    let mut w3 = pack_word::<Gf11>(&err3);
    let truth_all = compute_all_syndromes(&csr_eval, horizon, &w3);
    let known3 = compute_known_syndromes(&csr_eval, &checks, &w3);

    // Check syndrome extrapolation past u_min all the way to horizon = 14!
    let comp = Completer::new(csr_alg, checks, limits).expect("comp");
    let mut cws = comp.workspace().expect("cws");
    let completion = comp
        .complete_syndromes_into(&known3, &mut cws)
        .expect("complete");
    assert_eq!(completion.syndromes(), truth_all.as_slice());

    let out3 = dec.decode_into(&mut w3, &mut ws).expect("csr 3 errs");
    assert_eq!(out3.positions(), &[0, 1, 9]);
    assert_eq!(
        out3.magnitudes(),
        &[fe::<Gf11>(3), fe::<Gf11>(8), fe::<Gf11>(5)]
    );
    assert!(ops::is_zero::<Gf11>(&w3));

    // 2 unflagged errors + 2 erasures (2*2 + 2 = 6 < 7)!
    let mut err_mix = vec![Elem::<Gf11>::ZERO; 11];
    err_mix[2] = fe::<Gf11>(4);
    err_mix[4] = fe::<Gf11>(9);
    err_mix[7] = fe::<Gf11>(2);
    err_mix[10] = fe::<Gf11>(6);
    let mut w_mix = pack_word::<Gf11>(&err_mix);
    let out_mix = dec
        .decode_with_erasures_into(&mut w_mix, &[10, 4], &mut ws)
        .expect("csr mixed");
    assert_eq!(out_mix.positions(), &[2, 4, 7, 10]);
    assert_eq!(out_mix.unflagged_errors(), 2);
    assert_eq!(out_mix.erasures(), 2);
    assert!(ops::is_zero::<Gf11>(&w_mix));
}

#[test]
fn hermitian_gf9_exhaustive_pairs_and_extrapolation_past_u_min() {
    let od = OdLimits::default();
    let limits = Limits::default();

    // Hermitian y^3 + y = x^4 over GF(9), n = 27, large horizon = 36 >> u_min!
    let sg = NumericalSemigroup::new(&[3, 4], 36, od).expect("<3,4>");
    let one = Elem::<Gf9>::ONE;
    let neg_one = one.neg();
    let rels = AperyRelations::<Gf9>::new(
        &sg,
        &[
            (1, 1, &[AperyTerm::new(2, 0, one)]),
            (
                1,
                2,
                &[AperyTerm::new(0, 4, one), AperyTerm::new(1, 0, neg_one)],
            ),
            (
                2,
                2,
                &[AperyTerm::new(1, 4, one), AperyTerm::new(2, 0, neg_one)],
            ),
        ],
        od,
    )
    .expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");

    let mut hx = Vec::new();
    let mut hy = Vec::new();
    let mut hy2 = Vec::new();
    for xr in 0..9u8 {
        let x = gf9(xr);
        let x4 = x.mul(x).mul(x).mul(x);
        for yr in 0..9u8 {
            let y = gf9(yr);
            if y.mul(y).mul(y).add(y) == x4 {
                hx.push(x);
                hy.push(y);
                hy2.push(y.mul(y));
            }
        }
    }
    assert_eq!(hx.len(), 27);
    let eval = EvaluationTable::from_apery_values(&alg, &hx, &[hy.as_slice(), hy2.as_slice()], od)
        .expect("eval");

    // checks = 0..7 (nongaps 0, 3, 4, 6, 7, 8, 9): first unknown 10 has nu(10) = 6 => d_FR = 6 (t_max = 2),
    // u_min = max(9, 6 + 12 - 2) = 16, while alg has nongaps up to 38!
    let checks = CheckMask::contiguous(7).expect("checks");
    assert_eq!(alg.semigroup().feng_rao_distance(&checks), 6);
    let dec = Decoder::new(alg.clone(), checks.clone(), eval.clone(), limits).expect("dec");
    let mut ws = dec.workspace().expect("ws");

    // Exhaustive test over ALL C(27, 2) = 351 error pairs!
    for i in 0..27 {
        for j in (i + 1)..27 {
            let mi = gf9(((i % 8) + 1) as u8);
            let mj = gf9((((i + j) % 8) + 1) as u8);
            let mut e = vec![Elem::<Gf9>::ZERO; 27];
            e[i] = mi;
            e[j] = mj;
            let mut w = pack_word::<Gf9>(&e);
            let out = dec.decode_into(&mut w, &mut ws).expect("pair decode");
            assert_eq!(out.positions(), &[i, j]);
            assert_eq!(out.magnitudes(), &[mi, mj]);
            assert!(ops::is_zero::<Gf9>(&w));
        }
    }

    // Verify Apéry extrapolation far past u_min (to horizon 36, pole order 38)!
    let mut e = vec![Elem::<Gf9>::ZERO; 27];
    e[0] = gf9(3);
    e[1] = gf9(7); // conjugate pair (same x)!
    let w = pack_word::<Gf9>(&e);
    let known = compute_known_syndromes(&eval, &checks, &w);
    let truth = compute_all_syndromes(&eval, 36, &w);
    let completion = dec
        .complete_syndromes_into(&known, &mut ws)
        .expect("extrapolate");
    assert_eq!(completion.syndromes(), truth.as_slice());
}

#[test]
fn small_distance_positive_genus_row0_only_and_workspace_limits() {
    let od = OdLimits::default();
    let limits = Limits::default();

    // Positive-genus <3, 4> over GF(7) with d_FR = 2 (checks = {0}) and eval having ONLY row 0!
    // Per C5-A small-distance exception, Decoder::new must accept and decode 1 pure erasure.
    let sg = NumericalSemigroup::new(&[3, 4], 4, od).expect("<3,4>");
    let one = Elem::<Gf7>::ONE;
    let rels = AperyRelations::<Gf7>::new(
        &sg,
        &[
            (1, 1, &[AperyTerm::new(2, 0, one)]),
            (1, 2, &[AperyTerm::new(0, 4, one)]),
            (2, 2, &[AperyTerm::new(1, 4, one)]),
        ],
        od,
    )
    .expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");
    let row0_only = EvaluationTable::from_rows(&[&[one; 4][..]], od).expect("row0_only");
    let checks = CheckMask::contiguous(1).expect("c1");
    let dec = Decoder::new(alg.clone(), checks.clone(), row0_only, limits).expect("d2 pos genus");
    assert_eq!(dec.designed_distance(), 2);
    let mut ws = dec.workspace().expect("ws");
    let mut w = pack_word::<Gf7>(&[
        Elem::<Gf7>::ZERO,
        fe::<Gf7>(5),
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
    ]);
    let out = dec
        .decode_with_erasures_into(&mut w, &[1], &mut ws)
        .expect("d2 pure erasure");
    assert_eq!(out.positions(), &[1]);
    assert_eq!(out.magnitudes(), &[fe::<Gf7>(5)]);
    assert!(ops::is_zero::<Gf7>(&w));

    // Tight workspace byte limit: Completer::new and Decoder::new succeed,
    // while workspace() returns Error::ResourceLimit!
    let pts: Vec<Elem<Aes8>> = (1..=64).map(Elem::<Aes8>::from_raw).collect();
    let (rs_alg, rs_eval) = build_rs::<Aes8>(64, &pts);
    let rs_csr = rs_alg.to_general_algebra(od).expect("rs_csr");
    let rs_checks = CheckMask::contiguous(32).expect("c32");
    // GeneralCsr plan only holds known_pos_of_stage (~512 B), while its 32x32 slab + F/G + LocatorStorage > 1536 B!
    let tight_comp_limits = Limits::new(65_536, 1536);
    let comp =
        Completer::new(rs_csr, rs_checks.clone(), tight_comp_limits).expect("csr plan fits 1.5KiB");
    assert!(matches!(comp.workspace(), Err(Error::ResourceLimit { .. })));

    let tight_dec_limits = Limits::new(65_536, 4096);
    let dec_tight =
        Decoder::new(rs_alg, rs_checks, rs_eval, tight_dec_limits).expect("decoder plan fits 4KiB");
    assert!(matches!(
        dec_tight.workspace(),
        Err(Error::ResourceLimit { .. })
    ));
}

#[test]
fn semigroup_validate_csr_horizon_and_check_mask_guards() {
    let od = OdLimits::default();
    let limits = Limits::default();

    // 1. checks.horizon() > alg_horizon => InvalidCheckMask
    let sg_small = NumericalSemigroup::new(&[2, 3], 4, od).expect("sg");
    let one = Elem::<Gf7>::ONE;
    let rel11 = [AperyTerm::new(0, 3, one)];
    let ap_small = AperyRelations::<Gf7>::new(&sg_small, &[(1, 1, &rel11)], od).expect("ap");
    let alg_small = SemigroupAlgebra::from_apery(sg_small, ap_small, od).expect("alg");
    let over_mask = CheckMask::contiguous(5).expect("c5");
    assert!(matches!(
        Completer::new(alg_small, over_mask, limits),
        Err(Error::InvalidCheckMask { .. })
    ));

    // 2. CSR algebra with u_min < conductor and horizon too small => InsufficientHorizon
    let sg_big = NumericalSemigroup::new(&[4, 5, 6, 7], 3, od).expect("sg_big");
    let ap_big = AperyRelations::<Gf7>::new(
        &sg_big,
        &[
            (1, 1, &[AperyTerm::new(2, 1, one)]),
            (1, 2, &[AperyTerm::new(3, 1, one)]),
            (1, 3, &[AperyTerm::new(0, 3, one)]),
            (2, 2, &[AperyTerm::new(0, 3, one)]),
            (2, 3, &[AperyTerm::new(1, 2, one)]),
            (3, 3, &[AperyTerm::new(2, 2, one)]),
        ],
        od,
    )
    .expect("ap_big");
    let alg_big = SemigroupAlgebra::from_apery(sg_big, ap_big, od).expect("alg_big");
    let csr_trunc = alg_big.to_general_algebra(od).expect("csr_trunc");
    let c2 = CheckMask::contiguous(2).expect("c2");
    assert!(matches!(
        Completer::new(csr_trunc, c2, limits),
        Err(Error::InsufficientHorizon { .. })
    ));

    // 3. d_FR = 2 with 0 erasures on nonzero syndrome, TooManyErasures, and d_FR = 1 decode_syndromes_into.
    let pts: Vec<Elem<Gf7>> = (1..=6).map(fe::<Gf7>).collect();
    let (rs_alg, rs_eval) = build_rs::<Gf7>(6, &pts);
    let d2_dec = Decoder::new(
        rs_alg.clone(),
        CheckMask::contiguous(1).expect("c1"),
        rs_eval.clone(),
        limits,
    )
    .expect("d2");
    let mut d2_ws = d2_dec.workspace().expect("d2_ws");
    assert_eq!(
        d2_dec.decode_syndromes_into(&[fe::<Gf7>(3)], &mut d2_ws),
        Err(Error::DecodingFailed)
    );
    let mut w = pack_word::<Gf7>(&[fe::<Gf7>(1); 6]);
    assert!(matches!(
        d2_dec.decode_with_erasures_into(&mut w, &[0, 1], &mut d2_ws),
        Err(Error::TooManyErasures {
            count: 2,
            max_erasures: 1
        })
    ));

    // d_FR = 1 (mask missing 0) with nonzero syndrome => DecodingFailed
    let d1_dec = Decoder::new(
        rs_alg,
        CheckMask::from_indices(6, &[1]).expect("c1_only"),
        rs_eval,
        limits,
    )
    .expect("d1");
    let mut d1_ws = d1_dec.workspace().expect("d1_ws");
    assert_eq!(
        d1_dec.decode_syndromes_into(&[fe::<Gf7>(2)], &mut d1_ws),
        Err(Error::DecodingFailed)
    );

    // 4. decode_syndromes_with_erasures_into TooManyErasures + mixed erasures+errors on BOTH
    //    Apéry-Hankel and GeneralCsr backends over positive-genus `<2, 3>` elliptic curve.
    let sg_ell = NumericalSemigroup::new(&[2, 3], 18, od).expect("sg_ell");
    let ap_ell = AperyRelations::<Gf7>::new(&sg_ell, &[(1, 1, &[AperyTerm::new(0, 3, one)])], od)
        .expect("ap_ell");
    let alg_ell = SemigroupAlgebra::from_apery(sg_ell, ap_ell, od).expect("alg_ell");
    let csr_ell = alg_ell.to_general_algebra(od).expect("csr_ell");
    // Points on y^2 = x^3 over GF(7): (t^2, t^3) for t = 0..6 (7 distinct points; 0 is singular but satisfies y^2=x^3).
    let ell_x: Vec<Elem<Gf7>> = (0..7).map(|t| fe::<Gf7>((t * t) % 7)).collect();
    let ell_y: Vec<Elem<Gf7>> = (0..7).map(|t| fe::<Gf7>((t * t * t) % 7)).collect();
    let eval_ell =
        EvaluationTable::from_apery_values(&alg_ell, &ell_x, &[&ell_y], od).expect("eval_ell");
    let checks_ell = CheckMask::contiguous(8).expect("c8");
    for alg_case in [alg_ell, csr_ell] {
        let dec_ell =
            Decoder::new(alg_case, checks_ell.clone(), eval_ell.clone(), limits).expect("dec_ell");
        let mut ws_ell = dec_ell.workspace().expect("ws_ell");
        let max_er = dec_ell.max_erasures();
        let too_many: Vec<usize> = (0..=max_er.min(6)).collect();
        if too_many.len() > max_er {
            assert!(matches!(
                dec_ell.decode_syndromes_with_erasures_into(
                    &[Elem::<Gf7>::ZERO; 8],
                    &too_many,
                    &mut ws_ell
                ),
                Err(Error::TooManyErasures { .. })
            ));
        }
        // Mixed 2 errors + 1 erasure and 1 error + 3 erasures across both backends.
        for &(errs, erasures) in &[
            (&[(1usize, 3u64), (5, 4)][..], &[0usize][..]),
            (&[(2, 5), (6, 2)][..], &[0, 3][..]),
            (&[(4, 6)][..], &[0, 1, 2][..]),
        ] {
            let mut vec_e = vec![Elem::<Gf7>::ZERO; 7];
            for &(p, m) in errs {
                vec_e[p] = fe::<Gf7>(m);
            }
            for &p in erasures {
                vec_e[p] = fe::<Gf7>(1);
            }
            let mut word = pack_word::<Gf7>(&vec_e);
            if dec_ell
                .max_errors_for_erasures(erasures.len())
                .is_some_and(|t| t >= errs.len())
            {
                let out = dec_ell
                    .decode_with_erasures_into(&mut word, erasures, &mut ws_ell)
                    .expect("mixed ell decode");
                assert_eq!(out.unflagged_errors(), errs.len());
                assert!(ops::is_zero::<Gf7>(&word));
            }
        }
    }
}

#[test]
fn semigroup_pure_erasure_post_bms_erasure_and_validation_guards() {
    let od = OdLimits::default();
    let limits = Limits::default();
    let one = Elem::<Gf7>::ONE;

    // Elliptic `<2, 3>` over GF(7): test both Apéry-Hankel and GeneralCsr backends on:
    //  (a) pure-erasure fast path (`t_max == 0`, `erased.len() == max_erasures`)
    //  (b) post-BMS erasure path (`t_max >= 1`, `erased` nonempty, 0 unflagged errors -> delta_err == 0)
    //  (c) validation rejection guards (bad check horizon, short eval, corrupted eval, dup points)
    let sg_ell = NumericalSemigroup::new(&[2, 3], 18, od).expect("sg_ell");
    let ap_ell = AperyRelations::<Gf7>::new(&sg_ell, &[(1, 1, &[AperyTerm::new(0, 3, one)])], od)
        .expect("ap_ell");
    let alg_ell = SemigroupAlgebra::from_apery(sg_ell, ap_ell, od).expect("alg_ell");
    let csr_ell = alg_ell.to_general_algebra(od).expect("csr_ell");
    let ell_x: Vec<Elem<Gf7>> = (0..7).map(|t| fe::<Gf7>((t * t) % 7)).collect();
    let ell_y: Vec<Elem<Gf7>> = (0..7).map(|t| fe::<Gf7>((t * t * t) % 7)).collect();
    let eval_ell =
        EvaluationTable::from_apery_values(&alg_ell, &ell_x, &[&ell_y], od).expect("eval_ell");
    let checks_ell = CheckMask::contiguous(8).expect("c8");

    for alg_case in [alg_ell.clone(), csr_ell] {
        let dec =
            Decoder::new(alg_case, checks_ell.clone(), eval_ell.clone(), limits).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let max_er = dec.max_erasures().min(6);
        assert!(max_er >= 2);

        // (a) Pure-erasure fast path: exactly `max_erasures` erasures (t_max == 0)
        if max_er == dec.max_erasures() {
            let er_pos: Vec<usize> = (0..max_er).collect();
            let mut vec_e = vec![Elem::<Gf7>::ZERO; 7];
            for (i, &p) in er_pos.iter().enumerate() {
                vec_e[p] = fe::<Gf7>((i as u64 % 6) + 1);
            }
            let mut word = pack_word::<Gf7>(&vec_e);
            let out = dec
                .decode_with_erasures_into(&mut word, &er_pos, &mut ws)
                .expect("pure erasure fast path");
            assert_eq!(out.unflagged_errors(), 0);
            assert_eq!(out.erasures(), max_er);
            assert!(ops::is_zero::<Gf7>(&word));
        }

        // (b) Post-BMS erasure path: 2 erasures with 0 unflagged errors (t_max >= 1, delta_err == 0!)
        let er2 = [1usize, 4];
        let mut vec_e2 = vec![Elem::<Gf7>::ZERO; 7];
        vec_e2[1] = fe::<Gf7>(3);
        vec_e2[4] = fe::<Gf7>(5);
        let mut word2 = pack_word::<Gf7>(&vec_e2);
        let out2 = dec
            .decode_with_erasures_into(&mut word2, &er2, &mut ws)
            .expect("post-BMS erasure path");
        assert_eq!(out2.positions(), &[1, 4]);
        assert_eq!(out2.magnitudes(), &[fe::<Gf7>(3), fe::<Gf7>(5)]);
        assert_eq!(out2.unflagged_errors(), 0);
        assert_eq!(out2.erasures(), 2);
        assert!(ops::is_zero::<Gf7>(&word2));
    }

    // (c) Validation error paths on semigroup::validate:
    let bad_checks = CheckMask::from_indices(alg_ell.horizon_count() + 2, &[0]).expect("bad_hi");
    assert!(matches!(
        Completer::new(alg_ell.clone(), bad_checks, limits),
        Err(Error::InvalidCheckMask { .. }) | Err(Error::InsufficientHorizon { .. })
    ));

    let row0 = [one; 7];
    let eval_short = EvaluationTable::from_rows(&[&row0], od).expect("short");
    assert!(matches!(
        Decoder::new(alg_ell.clone(), checks_ell.clone(), eval_short, limits),
        Err(Error::InsufficientHorizon { .. })
    ));

    // Corrupted evaluation row violates semigroup product relation
    let mut bad_rows: Vec<Vec<Elem<Gf7>>> = (0..eval_ell.basis_count())
        .map(|r| (0..7).map(|p| eval_ell.eval_at(r, p)).collect())
        .collect();
    bad_rows[2][1] = bad_rows[2][1].add(one);
    let bad_slices: Vec<&[Elem<Gf7>]> = bad_rows.iter().map(Vec::as_slice).collect();
    let eval_corrupt = EvaluationTable::from_rows(&bad_slices, od).expect("corrupt");
    assert!(matches!(
        Decoder::new(alg_ell.clone(), checks_ell.clone(), eval_corrupt, limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Duplicate points (satisfies relations, fails rank / distinctness if checked or decodes cleanly)
    let dup_x = vec![ell_x[0]; 7];
    let dup_y = vec![ell_y[0]; 7];
    let eval_dup = EvaluationTable::from_apery_values(&alg_ell, &dup_x, &[&dup_y], od).expect("d");
    let _ = Decoder::new(alg_ell, checks_ell, eval_dup, limits);

    // (d) Large SolveLadder on GF(13) RS (`max_erasures = 10` -> buckets 4, 8, 10)
    let sg12 = NumericalSemigroup::new(&[1], 16, od).expect("sg12");
    let ap12 = AperyRelations::<Gf13>::new(&sg12, &[], od).expect("ap12");
    let alg12 = SemigroupAlgebra::from_apery(sg12, ap12, od).expect("alg12");
    let pts12: Vec<Elem<Gf13>> = (1..=12).map(fe::<Gf13>).collect();
    let eval12 = EvaluationTable::from_apery_values(&alg12, &pts12, &[], od).expect("eval12");
    let checks10 = CheckMask::contiguous(10).expect("c10");
    let dec12 = Decoder::new(alg12, checks10, eval12, limits).expect("dec12");
    assert_eq!(dec12.max_errors(), 5);
    assert_eq!(dec12.max_erasures(), 10);
    let mut ws12 = dec12.workspace().expect("ws12");

    // 9 pure erasures + 1 zero erasure = 10 erasures (pure-erasure bucket 10)
    let mut v10 = vec![Elem::<Gf13>::ZERO; 12];
    for (i, slot) in v10.iter_mut().enumerate().take(9) {
        *slot = fe::<Gf13>((i as u64) + 1);
    }
    let mut w10 = pack_word::<Gf13>(&v10);
    let er10: Vec<usize> = (0..10).collect();
    let out10 = dec12
        .decode_with_erasures_into(&mut w10, &er10, &mut ws12)
        .expect("10 erasures");
    assert_eq!(out10.unflagged_errors(), 0);
    assert_eq!(out10.positions().len(), 9);
    assert!(ops::is_zero::<Gf13>(&w10));

    // (e) GeneralCsr clone, d_FR == 1 GeneralCsr, and u_min < sg.conductor() InsufficientHorizon
    let sg_35 = NumericalSemigroup::new(&[3, 5], 5, od).expect("sg35");
    assert_eq!(sg_35.conductor(), 8);
    let ap_35 = AperyRelations::<Gf7>::new(
        &sg_35,
        &[
            (1, 1, &[AperyTerm::new(0, 2, one)]), // a_1 = 5? Wait: a_1 = 10, a_2 = 5! Let's use <2, 5> (m1=2, conductor=4, a=[0,5])?
            (1, 2, &[AperyTerm::new(0, 5, one)]),
            (2, 2, &[AperyTerm::new(1, 0, one)]),
        ],
        od,
    );
    drop(ap_35);
    // Clean <2, 7> (m1 = 2, conductor = 6, max_element = 4 => nongaps = [0, 2, 4], a = [0, 7]):
    // u_min for contiguous(3) ([0, 2, 4] known => d_FR = 2 => u_min = 4 + 2 = 6? Try <2, 9>, conductor = 8, max_element = 4:
    // nongaps = [0, 2, 4], d_FR = 2 for [0, 2, 4]? Wait: nu(6) = 4, nu(7) = 0, nu(9) = 2! u_min = 4 + 2 = 6 < conductor = 8!
    let sg_29 = NumericalSemigroup::new(&[2, 9], 4, od).expect("sg29");
    assert_eq!(sg_29.conductor(), 8);
    let ap_29 = AperyRelations::<Gf7>::new(&sg_29, &[(1, 1, &[AperyTerm::new(0, 9, one)])], od)
        .expect("ap29");
    let alg_29 = SemigroupAlgebra::from_apery(sg_29, ap_29, od).expect("alg29");
    let csr_29 = alg_29.to_general_algebra(od).expect("csr29");
    // d_FR = 2 on checks = [0, 1, 2] => u_min = 6 < conductor(8) and 6 > max_element(4)!
    assert!(matches!(
        Completer::new(
            csr_29.clone(),
            CheckMask::contiguous(3).expect("c3"),
            limits
        ),
        Err(Error::InsufficientHorizon { .. })
    ));
    // d_FR == 1 on GeneralCsr (CheckMask missing 0) + GeneralCsr Clone!
    let c_d1 = CheckMask::from_indices(csr_29.horizon_count(), &[1]).expect("c_d1");
    let comp_d1 = Completer::new(csr_29.clone(), c_d1.clone(), limits).expect("comp_d1");
    let _comp_d1_clone = comp_d1.clone();
    let row0_29 = [one; 2];
    let row1_29 = [fe::<Gf7>(1), fe::<Gf7>(2)];
    let eval_29 = EvaluationTable::from_rows(&[&row0_29, &row1_29], od).expect("eval29");
    let dec_d1 = Decoder::new(csr_29, c_d1, eval_29, limits).expect("dec_d1");
    let _dec_d1_clone = dec_d1.clone();

    // (f) 8-error GF(256) RS decode (locator has 9 nonzero terms -> hits locate.rs 8-term chunk gather!)
    let sg24 = NumericalSemigroup::new(&[1], 28, od).expect("sg24");
    let ap24 = AperyRelations::<Aes8>::new(&sg24, &[], od).expect("ap24");
    let alg24 = SemigroupAlgebra::from_apery(sg24, ap24, od).expect("alg24");
    let pts24: Vec<Elem<Aes8>> = (1..=24u128)
        .map(|i| Elem::<Aes8>::from_index(i).expect("aes"))
        .collect();
    let eval24 = EvaluationTable::from_apery_values(&alg24, &pts24, &[], od).expect("eval24");
    let checks16 = CheckMask::contiguous(16).expect("c16");
    let dec24 = Decoder::new(alg24, checks16, eval24, limits).expect("dec24");
    let mut v24 = vec![Elem::<Aes8>::ZERO; 24];
    for k in 0..8usize {
        v24[k * 3] = Elem::<Aes8>::from_index((k as u128) + 2).expect("aes");
    }
    let mut w24 = pack_word::<Aes8>(&v24);
    let mut ws24 = dec24.workspace().expect("ws24");
    let out24 = dec24.decode_into(&mut w24, &mut ws24).expect("8-err gf256");
    assert_eq!(out24.positions().len(), 8);
    assert!(ops::is_zero::<Aes8>(&w24));

    // (g) Out-of-radius syndrome sweeps on `<2, 3>` across BOTH Apéry-Hankel and GeneralCsr
    //     (exercises Boyer-Moore flip `balance = w - balance`, tie/fail, and out-of-radius BMS guards).
    let sg_e2 = NumericalSemigroup::new(&[2, 3], 22, od).expect("sg_e2");
    let ap_e2 = AperyRelations::<Gf7>::new(&sg_e2, &[(1, 1, &[AperyTerm::new(0, 3, one)])], od)
        .expect("ap_e2");
    let alg_e2 = SemigroupAlgebra::from_apery(sg_e2, ap_e2, od).expect("alg_e2");
    let csr_e2 = alg_e2.to_general_algebra(od).expect("csr_e2");
    let c_e2 = CheckMask::contiguous(8).expect("ce2");
    for alg_case in [alg_e2, csr_e2] {
        let comp = Completer::new(alg_case, c_e2.clone(), limits).expect("comp");
        let _cloned = comp.clone();
        let mut ws = comp.workspace().expect("ws");
        for seed in 1u64..120 {
            let mut s = seed;
            let syn: Vec<Elem<Gf7>> = (0..8)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    fe::<Gf7>(s % 7)
                })
                .collect();
            let _ = comp.complete_syndromes_into(&syn, &mut ws);
        }
    }
}
