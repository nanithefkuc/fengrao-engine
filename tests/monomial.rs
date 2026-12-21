//! Comprehensive integration and torture tests for `fengrao_engine::monomial`.

#![forbid(unsafe_code)]

use fgf::binary::{AES, Polynomial as BinPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::{AffineQuotient, GroebnerBasis};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

use fengrao_engine::error::Error;
use fengrao_engine::monomial::{Completer, CompleterWorkspace, Decoder, MonomialBasis, Workspace};
use fengrao_engine::params::Limits;

type F2 = FiniteField<2, 1>;
type F3 = FiniteField<3, 1>;
type F5 = FiniteField<5, 1>;
type F7 = FiniteField<7, 1>;
type Gf4 = FiniteField<2, 2, BinPoly<0b111>>;
type Gf8 = FiniteField<2, 3, BinPoly<0b1011>>;
type Gf16 = FiniteField<2, 4, BinPoly<0b10011>>;
type Gf256 = FiniteField<2, 8, BinPoly<AES>>;

fn all_field_elems<F: FieldBuffer>() -> Vec<Elem<F>> {
    let q = usize::try_from(F::ORDER).expect("small field");
    (0..q)
        .map(|i| Elem::<F>::from_index(i as u128).expect("elem"))
        .collect()
}

fn affine_space_points<F: FieldBuffer, const R: usize>() -> Vec<[Elem<F>; R]> {
    let elems = all_field_elems::<F>();
    let q = elems.len();
    let mut total = 1usize;
    for _ in 0..R {
        total *= q;
    }
    let mut out = Vec::with_capacity(total);
    let mut cur = [0usize; R];
    loop {
        let mut pt = [Elem::<F>::ZERO; R];
        for axis in 0..R {
            pt[axis] = elems[cur[axis]];
        }
        out.push(pt);
        let mut advanced = false;
        for axis in (0..R).rev() {
            if cur[axis] + 1 < q {
                cur[axis] += 1;
                advanced = true;
                break;
            }
            cur[axis] = 0;
        }
        if !advanced {
            break;
        }
    }
    out
}

fn poly<F: FieldBuffer, const R: usize>(pairs: &[([usize; R], Elem<F>)]) -> SparsePolynomial<F, R> {
    let terms = pairs
        .iter()
        .map(|&(exp, coeff)| Term {
            exponents: MultiIndex::new(exp),
            coefficient: coeff,
        })
        .collect();
    SparsePolynomial::from_terms(terms)
}

fn make_word<F: FieldBuffer>(n: usize, errors: &[(usize, Elem<F>)]) -> Vec<u8> {
    let mut elems = vec![Elem::<F>::ZERO; n];
    for &(pos, mag) in errors {
        elems[pos] = elems[pos].add(mag);
    }
    let mut word = vec![0u8; n * F::BYTES];
    ops::pack::<F>(&mut word, &elems);
    word
}

fn full_syndromes<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    grid_len: usize,
    word: &[u8],
) -> Vec<Elem<F>> {
    (0..grid_len)
        .map(|b| ops::dot_product::<F>(eval.basis_row(b), word))
        .collect()
}

fn known_syndromes_of<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    checks: &CheckMask,
    word: &[u8],
) -> Vec<Elem<F>> {
    checks
        .known_indices()
        .iter()
        .map(|&b| ops::dot_product::<F>(eval.basis_row(b), word))
        .collect()
}

fn assert_basis_vanishes_on_points<F: FieldBuffer, const R: usize>(
    basis: MonomialBasis<'_, F, R>,
    order: MonomialOrder<R>,
    points: &[[Elem<F>; R]],
    support: &[usize],
) {
    // Leading monomials strictly ascending under `order`.
    for i in 1..basis.len() {
        assert!(
            order
                .compare(basis.leading_monomial(i - 1), basis.leading_monomial(i))
                .is_lt()
        );
    }
    for i in 0..basis.len() {
        let terms = basis.terms(i);
        assert!(!terms.is_empty());
        let last = terms.last().expect("non-empty");
        assert_eq!(&last.exponents, basis.leading_monomial(i));
        assert!(last.coefficient.is_one());
        for t in 1..terms.len() {
            assert!(
                order
                    .compare(&terms[t - 1].exponents, &terms[t].exponents)
                    .is_lt()
            );
            assert!(!terms[t - 1].coefficient.is_zero());
        }
        let sp = SparsePolynomial::from_terms(terms.to_vec());
        for &pos in support {
            assert!(
                sp.evaluate(&points[pos]).is_zero(),
                "locator {i} failed to vanish at error position {pos}"
            );
        }
    }
}

#[test]
fn trait_bounds_and_debug_impls() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    fn assert_copy_eq_debug<T: Copy + Clone + Eq + PartialEq + std::fmt::Debug>() {}

    assert_send::<Completer<Gf16, 2>>();
    assert_sync::<Completer<Gf16, 2>>();
    assert_send::<CompleterWorkspace<Gf16, 2>>();
    assert_send::<Decoder<Gf16, 2>>();
    assert_sync::<Decoder<Gf16, 2>>();
    assert_send::<Workspace<Gf16, 2>>();
    assert_copy_eq_debug::<MonomialBasis<'_, Gf16, 2>>();

    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("checks");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");

    let comp = Completer::new(aq.clone(), checks.clone(), Limits::default()).expect("comp");
    let comp_clone = comp.clone();
    let ws_c = comp.workspace().expect("ws_c");
    let dec = Decoder::new(aq, checks, eval, Limits::default()).expect("dec");
    let dec_clone = dec.clone();
    let ws_d = dec.workspace().expect("ws_d");

    assert!(format!("{comp:?}").contains("Completer"));
    assert!(format!("{comp_clone:?}").contains("Completer"));
    assert!(format!("{ws_c:?}").contains("CompleterWorkspace"));
    assert!(format!("{dec:?}").contains("Decoder"));
    assert!(format!("{dec_clone:?}").contains("Decoder"));
    assert!(format!("{ws_d:?}").contains("Workspace"));
}

#[test]
fn univariate_r1_reed_solomon_all_orders_completion_and_erasures() {
    let orders = [
        MonomialOrder::Lex,
        MonomialOrder::GradedLex,
        MonomialOrder::Weighted([3]),
    ];
    let pts = affine_space_points::<Gf8, 1>();
    let elems = all_field_elems::<Gf8>();

    for order in orders {
        let aq = AffineQuotient::<Gf8, 1>::field_equations(order, OdLimits::default()).expect("aq");
        let eval =
            EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
        // Check degrees 0..4 => d_FR = 5 (t_max = 2, max_erasures = 4).
        let checks = CheckMask::from_indices(aq.grid().len(), &[0, 1, 2, 3]).expect("checks");

        let comp = Completer::new(aq.clone(), checks.clone(), Limits::default()).expect("comp");
        assert_eq!(comp.designed_distance(), 5);
        assert_eq!(comp.max_errors(), 2);
        let mut cws = comp.workspace().expect("cws");

        let dec =
            Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
        assert_eq!(dec.designed_distance(), 5);
        assert_eq!(dec.point_count(), 8);
        assert_eq!(dec.max_errors(), 2);
        assert_eq!(dec.max_erasures(), 4);
        assert_eq!(dec.max_errors_for_erasures(0), Some(2));
        assert_eq!(dec.max_errors_for_erasures(1), Some(1));
        assert_eq!(dec.max_errors_for_erasures(2), Some(1));
        assert_eq!(dec.max_errors_for_erasures(3), Some(0));
        assert_eq!(dec.max_errors_for_erasures(4), Some(0));
        assert_eq!(dec.max_errors_for_erasures(5), None);
        let mut dws = dec.workspace().expect("dws");

        // All pairs of 2 errors.
        for p1 in 0..8 {
            for p2 in (p1 + 1)..8 {
                let errs = [(p1, elems[3]), (p2, elems[5])];
                let mut word = make_word::<Gf8>(8, &errs);
                let full_s = full_syndromes(&eval, aq.grid().len(), &word);
                let known_s = known_syndromes_of(&eval, &checks, &word);

                let (completion, basis) = comp.synthesize_into(&known_s, &mut cws).expect("synth");
                assert_eq!(completion.syndromes(), full_s.as_slice());
                assert_eq!(completion.footprint_indices(), &[0, 1]);
                assert_eq!(basis.len(), 1);
                assert_eq!(basis.leading_monomial(0), &MultiIndex::new([2]));
                assert_basis_vanishes_on_points(basis, order, &pts, &[p1, p2]);

                let outcome = dec.decode_into(&mut word, &mut dws).expect("decode");
                assert_eq!(outcome.positions(), &[p1, p2]);
                assert_eq!(outcome.magnitudes(), &[elems[3], elems[5]]);
                assert_eq!(outcome.error_count(), 2);
                assert_eq!(outcome.unflagged_errors(), 2);
                assert_eq!(outcome.erasures(), 0);
                assert!(word.iter().all(|&b| b == 0));
            }
        }

        // Combined 2 erasures + 1 unflagged error (2*1 + 2 = 4 < 5).
        let errs = [(1, elems[2]), (4, elems[6]), (7, elems[4])];
        let mut word = make_word::<Gf8>(8, &errs);
        let outcome = dec
            .decode_with_erasures_into(&mut word, &[7, 1], &mut dws)
            .expect("erasure+error");
        assert_eq!(outcome.positions(), &[1, 4, 7]);
        assert_eq!(outcome.magnitudes(), &[elems[2], elems[6], elems[4]]);
        assert_eq!(outcome.unflagged_errors(), 1);
        assert_eq!(outcome.erasures(), 2);
        assert!(word.iter().all(|&b| b == 0));

        // Pure 4 erasures (t_max(4) = 0, fast path).
        let errs4 = [(0, elems[1]), (2, elems[3]), (5, elems[7]), (6, elems[2])];
        let mut word4 = make_word::<Gf8>(8, &errs4);
        let outcome4 = dec
            .decode_with_erasures_into(&mut word4, &[6, 0, 5, 2], &mut dws)
            .expect("pure erasures");
        assert_eq!(outcome4.positions(), &[0, 2, 5, 6]);
        assert_eq!(outcome4.unflagged_errors(), 0);
        assert_eq!(outcome4.erasures(), 4);
        assert!(word4.iter().all(|&b| b == 0));
    }
}

#[test]
fn f3_sq_lex_three_collinear_errors_on_x1_zero() {
    // Carbon F3 counterexample: F_3^2 under Lex (`x_0 > x_1`), d_FR = 7 (`t_max = 3`),
    // 3 errors on the line `x_1 = 0`: `(0, 0), (1, 0), (2, 0)`.
    // Quotient-relative C6-A synthesizes interior locator `x_1` while `x_0^3 - x_0` stays static.
    let aq = AffineQuotient::<F3, 2>::field_equations(MonomialOrder::Lex, OdLimits::default())
        .expect("f3^2 lex");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = aq.grid().hyperbolic_check_mask(7).expect("d=7");
    assert_eq!(aq.grid().feng_rao_distance(&checks), 9); // nu in {1,2,3,4,6,9} => d_FR = 9!
    // Also test exact d_FR = 7 by masking nu < 7 explicitly (missing (2, 2) with nu=9,
    // wait: nu values on [0,2]^2 are 1,2,3,2,4,6,3,6,9; so missing (2,2) has d_FR=9,
    // and missing (1,2),(2,1),(2,2) has d_FR=6. For t=3 we need d_FR >= 7, so d_FR=9 works!).
    let comp = Completer::new(aq.clone(), checks.clone(), Limits::default()).expect("comp");
    let dec =
        Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
    assert!(dec.max_errors() >= 3);

    let one = Elem::<F3>::ONE;
    let two = Elem::<F3>::from_residue(2).expect("2");
    // Locate the 3 points with x_1 == 0.
    let line_pos: Vec<usize> = pts
        .iter()
        .enumerate()
        .filter(|(_, p)| p[1].is_zero())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(line_pos.len(), 3);

    let errs = [(line_pos[0], one), (line_pos[1], two), (line_pos[2], one)];
    let mut word = make_word::<F3>(pts.len(), &errs);
    let full_s = full_syndromes(&eval, aq.grid().len(), &word);
    let known_s = known_syndromes_of(&eval, &checks, &word);

    let mut cws = comp.workspace().expect("cws");
    let (completion, basis) = comp.synthesize_into(&known_s, &mut cws).expect("synth");
    assert_eq!(completion.syndromes(), full_s.as_slice());
    assert_eq!(completion.footprint_indices().len(), 3);
    // Interior minimal corner must be `[0, 1]` (`x_1`), NOT `[3, 0]` (`x_0^3 - x_0` is static!).
    assert_eq!(basis.len(), 1);
    assert_eq!(basis.leading_monomial(0), &MultiIndex::new([0, 1]));
    assert_basis_vanishes_on_points(basis, MonomialOrder::Lex, &pts, &line_pos);

    let mut dws = dec.workspace().expect("dws");
    let outcome = dec.decode_into(&mut word, &mut dws).expect("decode");
    assert_eq!(outcome.positions(), line_pos.as_slice());
    assert_eq!(outcome.magnitudes(), &[one, two, one]);
    assert!(word.iter().all(|&b| b == 0));
}

#[test]
fn gf4_sq_hyperbolic_all_orders_errors_and_erasures() {
    type ErrPattern<'a> = (&'a [(usize, Elem<Gf4>)], &'a [usize]);
    let pts = affine_space_points::<Gf4, 2>();
    let elems = all_field_elems::<Gf4>();

    for order in [
        MonomialOrder::GradedLex,
        MonomialOrder::Lex,
        MonomialOrder::Weighted([2, 3]),
    ] {
        let aq = AffineQuotient::<Gf4, 2>::field_equations(order, OdLimits::default()).expect("aq");
        let eval =
            EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
        let checks = aq.grid().hyperbolic_check_mask(8).expect("hyp 8");
        assert_eq!(aq.grid().feng_rao_distance(&checks), 8);

        let dec =
            Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
        assert_eq!(dec.max_errors(), 3);
        assert_eq!(dec.max_erasures(), 7);
        let mut ws = dec.workspace().expect("ws");

        // 3 non-collinear errors + 1 erasure (2*3 + 1 = 7 < 8).
        let patterns: &[ErrPattern<'_>] = &[
            (&[(0, elems[1]), (5, elems[2]), (14, elems[3])], &[]),
            (&[(2, elems[3]), (3, elems[1]), (6, elems[2])], &[]),
            (
                &[(1, elems[2]), (4, elems[1]), (9, elems[3]), (15, elems[2])],
                &[9],
            ),
            (
                &[
                    (0, elems[1]),
                    (3, elems[2]),
                    (7, elems[3]),
                    (12, elems[1]),
                    (14, elems[2]),
                ],
                &[12, 3, 0],
            ),
            (
                &[
                    (0, elems[1]),
                    (1, elems[2]),
                    (2, elems[3]),
                    (5, elems[1]),
                    (8, elems[2]),
                    (11, elems[3]),
                ],
                &[0, 1, 2, 5, 8],
            ),
            (
                &[
                    (0, elems[1]),
                    (2, elems[2]),
                    (4, elems[3]),
                    (6, elems[1]),
                    (8, elems[2]),
                    (10, elems[3]),
                    (12, elems[1]),
                ],
                &[12, 10, 8, 6, 4, 2, 0],
            ),
        ];

        for &(errs, erased) in patterns {
            let mut word = make_word::<Gf4>(pts.len(), errs);
            let full_s = full_syndromes(&eval, aq.grid().len(), &word);
            let known_s = known_syndromes_of(&eval, &checks, &word);

            // When no erasures, check Decoder::synthesize_into matches full syndromes.
            if erased.is_empty() {
                let (comp_res, basis) = dec.synthesize_into(&known_s, &mut ws).expect("synth");
                assert_eq!(comp_res.syndromes(), full_s.as_slice());
                let supp: Vec<usize> = errs.iter().map(|&(p, _)| p).collect();
                assert_basis_vanishes_on_points(basis, order, &pts, &supp);
            }

            let out = dec
                .decode_with_erasures_into(&mut word, erased, &mut ws)
                .expect("decode");
            let mut expected = errs.to_vec();
            expected.sort_by_key(|&(p, _)| p);
            let exp_pos: Vec<usize> = expected.iter().map(|&(p, _)| p).collect();
            let exp_mag: Vec<Elem<Gf4>> = expected.iter().map(|&(_, m)| m).collect();
            assert_eq!(out.positions(), exp_pos.as_slice());
            assert_eq!(out.magnitudes(), exp_mag.as_slice());
            assert_eq!(out.erasures(), erased.len());
            assert!(word.iter().all(|&b| b == 0));
        }

        // Erased coordinate with zero actual error magnitude: omitted from positions, counted in erasures.
        let errs = [(3, elems[2]), (11, elems[1])];
        let mut word = make_word::<Gf4>(pts.len(), &errs);
        let out = dec
            .decode_with_erasures_into(&mut word, &[7, 3], &mut ws)
            .expect("zero-mag erasure");
        assert_eq!(out.positions(), &[3, 11]);
        assert_eq!(out.magnitudes(), &[elems[2], elems[1]]);
        assert_eq!(out.error_count(), 2);
        assert_eq!(out.unflagged_errors(), 1);
        assert_eq!(out.erasures(), 2);
        assert!(word.iter().all(|&b| b == 0));
    }
}

#[test]
fn rm2_1_4_field_equation_corners_and_erasures() {
    // RM_2(1, 4): F_2^4, check degree <= 2, 11 checks, d_FR = 8 (t_max = 3, max_erasures = 7).
    let aq =
        AffineQuotient::<F2, 4>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("f2^4");
    let pts = affine_space_points::<F2, 4>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = aq.grid().reed_muller_check_mask(2).expect("rm mask");
    assert_eq!(checks.check_count(), 11);
    assert_eq!(aq.grid().feng_rao_distance(&checks), 8);

    let dec =
        Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let one = Elem::<F2>::ONE;

    // Every single error (16 cases).
    for p in 0..16 {
        let mut word = make_word::<F2>(16, &[(p, one)]);
        let out = dec.decode_into(&mut word, &mut ws).expect("1-err");
        assert_eq!(out.positions(), &[p]);
        assert!(word.iter().all(|&b| b == 0));
    }

    // All pairs of 2 errors (120 cases) — includes field-equation corner pairs like (0, 1), (0, 8).
    for p1 in 0..16 {
        for p2 in (p1 + 1)..16 {
            let mut word = make_word::<F2>(16, &[(p1, one), (p2, one)]);
            let out = dec.decode_into(&mut word, &mut ws).expect("2-err");
            assert_eq!(out.positions(), &[p1, p2]);
            assert!(word.iter().all(|&b| b == 0));
        }
    }

    // Sample of 3-error patterns including cube faces & diagonals (all 560 triples!).
    for p1 in 0..16 {
        for p2 in (p1 + 1)..16 {
            for p3 in (p2 + 1)..16 {
                let mut word = make_word::<F2>(16, &[(p1, one), (p2, one), (p3, one)]);
                let out = dec.decode_into(&mut word, &mut ws).expect("3-err");
                assert_eq!(out.positions(), &[p1, p2, p3]);
                assert!(word.iter().all(|&b| b == 0));
            }
        }
    }

    // Mixed 3 erasures + 2 unflagged errors (2*2 + 3 = 7 < 8).
    let mut word = make_word::<F2>(16, &[(0, one), (3, one), (5, one), (10, one), (15, one)]);
    let out = dec
        .decode_with_erasures_into(&mut word, &[15, 0, 5], &mut ws)
        .expect("3er+2err");
    assert_eq!(out.positions(), &[0, 3, 5, 10, 15]);
    assert_eq!(out.unflagged_errors(), 2);
    assert_eq!(out.erasures(), 3);
    assert!(word.iter().all(|&b| b == 0));
}

#[test]
fn trivariate_r3_f3_cube_weighted_and_graded_lex() {
    let pts = affine_space_points::<F3, 3>();
    let one = Elem::<F3>::ONE;
    let two = Elem::<F3>::from_residue(2).expect("2");

    for order in [MonomialOrder::GradedLex, MonomialOrder::Weighted([1, 2, 3])] {
        let aq = AffineQuotient::<F3, 3>::field_equations(order, OdLimits::default()).expect("aq");
        let eval =
            EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
        // Hyperbolic target distance 6 => t_max = 2, max_erasures = 5.
        let checks = aq.grid().hyperbolic_check_mask(6).expect("hyp 6");
        assert_eq!(aq.grid().feng_rao_distance(&checks), 6);

        let dec =
            Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
        let mut ws = dec.workspace().expect("ws");

        let mut word = make_word::<F3>(pts.len(), &[(1, one), (13, two), (25, one)]);
        let out = dec
            .decode_with_erasures_into(&mut word, &[13], &mut ws)
            .expect("r3 decode");
        assert_eq!(out.positions(), &[1, 13, 25]);
        assert_eq!(out.magnitudes(), &[one, two, one]);
        assert_eq!(out.unflagged_errors(), 2);
        assert_eq!(out.erasures(), 1);
        assert!(word.iter().all(|&b| b == 0));

        // Syndrome completion via Decoder::complete_syndromes_into on 2 errors.
        let word2 = make_word::<F3>(pts.len(), &[(4, two), (22, one)]);
        let full_s = full_syndromes(&eval, aq.grid().len(), &word2);
        let known_s = known_syndromes_of(&eval, &checks, &word2);
        let completion = dec
            .complete_syndromes_into(&known_s, &mut ws)
            .expect("complete");
        assert_eq!(completion.syndromes(), full_s.as_slice());
        assert_eq!(completion.footprint_indices().len(), 2);
    }
}

#[test]
fn hermitian_gf16_from_groebner_weighted_4_5() {
    // Hermitian curve y^4 + y = x^5 over GF(16) under Weighted([4, 5]):
    // 64 affine rational points, 64 standard monomials, shifted-tail reductions modulo y^4 + y + x^5.
    let one = Elem::<Gf16>::ONE;
    let curve = poly::<Gf16, 2>(&[([0, 4], one), ([0, 1], one), ([5, 0], one)]);
    let fx = poly::<Gf16, 2>(&[([16, 0], one), ([1, 0], one)]);
    let fy = poly::<Gf16, 2>(&[([0, 16], one), ([0, 1], one)]);
    let gb = GroebnerBasis::from_generators(
        MonomialOrder::Weighted([4, 5]),
        &[curve, fx, fy],
        OdLimits::default(),
    )
    .expect("gb");
    let aq = AffineQuotient::from_groebner(gb, OdLimits::default()).expect("aq");
    assert_eq!(aq.grid().len(), 64);

    let all_pts = affine_space_points::<Gf16, 2>();
    let curve_pts: Vec<[Elem<Gf16>; 2]> = all_pts
        .into_iter()
        .filter(|pt| aq.satisfies_point(pt))
        .collect();
    assert_eq!(curve_pts.len(), 64);

    let eval =
        EvaluationTable::from_affine_points(&aq, &curve_pts, OdLimits::default()).expect("eval");
    let checks = aq.grid().hyperbolic_check_mask(8).expect("hyp 8");
    assert_eq!(aq.grid().feng_rao_distance(&checks), 8);

    let dec =
        Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let elems = all_field_elems::<Gf16>();

    // 3 unflagged errors (requiring shifted-tail modulo-I reductions during Sakata BMS!).
    let errs3 = [(0, elems[3]), (17, elems[9]), (61, elems[14])];
    let mut word3 = make_word::<Gf16>(64, &errs3);
    let full_s = full_syndromes(&eval, aq.grid().len(), &word3);
    let known_s = known_syndromes_of(&eval, &checks, &word3);
    let (completion, basis) = dec.synthesize_into(&known_s, &mut ws).expect("herm synth");
    assert_eq!(completion.syndromes(), full_s.as_slice());
    assert_basis_vanishes_on_points(
        basis,
        MonomialOrder::Weighted([4, 5]),
        &curve_pts,
        &[0, 17, 61],
    );

    let out3 = dec.decode_into(&mut word3, &mut ws).expect("herm 3-err");
    assert_eq!(out3.positions(), &[0, 17, 61]);
    assert_eq!(out3.magnitudes(), &[elems[3], elems[9], elems[14]]);
    assert!(word3.iter().all(|&b| b == 0));

    // 3 erasures + 2 unflagged errors (2*2 + 3 = 7 < 8).
    let errs5 = [
        (2, elems[5]),
        (11, elems[7]),
        (29, elems[11]),
        (44, elems[13]),
        (63, elems[2]),
    ];
    let mut word5 = make_word::<Gf16>(64, &errs5);
    let out5 = dec
        .decode_with_erasures_into(&mut word5, &[44, 2, 29], &mut ws)
        .expect("herm er+err");
    assert_eq!(out5.positions(), &[2, 11, 29, 44, 63]);
    assert_eq!(out5.unflagged_errors(), 2);
    assert_eq!(out5.erasures(), 3);
    assert!(word5.iter().all(|&b| b == 0));
}

#[test]
fn general_from_groebner_missing_3ek_and_nonradical_ideals() {
    let f7 = |v: u64| Elem::<F7>::from_residue(v).expect("f7");

    // 1. General quotient where `3 e_k` is NOT in `frontier_exponents`:
    // I = <x^2 - 1, y^2 - 4> over F_7 => 4 points (±1, ±2), grid = {1, y, x, xy}, max deg 2.
    // `3 e_0 = [3, 0]` is outside `grid + grid = [0, 2]^2`!
    let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 0], f7(6))]);
    let g1 = poly::<F7, 2>(&[([0, 2], f7(1)), ([0, 0], f7(3))]);
    let gb =
        GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0, g1], OdLimits::default())
            .expect("gb");
    let aq = AffineQuotient::from_groebner(gb, OdLimits::default()).expect("aq");
    assert!(aq.try_reduce_exponent(&MultiIndex::new([3, 0])).is_none());
    let pts = [
        [f7(1), f7(2)],
        [f7(1), f7(5)],
        [f7(6), f7(2)],
        [f7(6), f7(5)],
    ];
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("hyp 4");
    assert_eq!(aq.grid().feng_rao_distance(&checks), 4);

    let dec = Decoder::new(aq, checks, eval, Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    for p in 0..4 {
        let mut word = make_word::<F7>(4, &[(p, f7(4))]);
        let out = dec.decode_into(&mut word, &mut ws).expect("1-err");
        assert_eq!(out.positions(), &[p]);
        assert_eq!(out.magnitudes(), &[f7(4)]);
        assert!(word.iter().all(|&b| b == 0));
    }

    // 2. Nonradical zero-dimensional ideal: I = <(x^3 - x)^2, y^2 - y> over F_7.
    // (x^3 - x)^2 = x^6 - 2x^4 + x^2 = x^6 + 5x^4 + x^2; V(I) has 6 points ({0, 1, 6} x {0, 1}),
    // while standard grid has 6 * 2 = 12 monomials!
    let nr0 = poly::<F7, 2>(&[([6, 0], f7(1)), ([4, 0], f7(5)), ([2, 0], f7(1))]);
    let nr1 = poly::<F7, 2>(&[([0, 2], f7(1)), ([0, 1], f7(6))]);
    let gb_nr =
        GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[nr0, nr1], OdLimits::default())
            .expect("gb_nr");
    let aq_nr = AffineQuotient::from_groebner(gb_nr, OdLimits::default()).expect("aq_nr");
    assert_eq!(aq_nr.grid().len(), 12);

    let nr_pts: Vec<[Elem<F7>; 2]> = [f7(0), f7(1), f7(6)]
        .into_iter()
        .flat_map(|x| [f7(0), f7(1)].into_iter().map(move |y| [x, y]))
        .collect();
    let eval_nr =
        EvaluationTable::from_affine_points(&aq_nr, &nr_pts, OdLimits::default()).expect("eval_nr");
    // Target distance 5 (t_max = 2, max_erasures = 4).
    let checks_nr = aq_nr.grid().hyperbolic_check_mask(5).expect("hyp 5");
    assert_eq!(aq_nr.grid().feng_rao_distance(&checks_nr), 5);

    let dec_nr = Decoder::new(aq_nr, checks_nr, eval_nr, Limits::default()).expect("dec_nr");
    let mut ws_nr = dec_nr.workspace().expect("ws_nr");

    // 2 unflagged errors on nonradical ideal.
    let mut nr_word = make_word::<F7>(6, &[(1, f7(3)), (4, f7(5))]);
    let out_nr = dec_nr
        .decode_into(&mut nr_word, &mut ws_nr)
        .expect("nr 2-err");
    assert_eq!(out_nr.positions(), &[1, 4]);
    assert_eq!(out_nr.magnitudes(), &[f7(3), f7(5)]);
    assert!(nr_word.iter().all(|&b| b == 0));

    // Erasure seeding + 1 unflagged error on nonradical ideal (rho = 2, t = 1 => 2*1 + 2 = 4 < 5).
    let mut nr_word2 = make_word::<F7>(6, &[(0, f7(2)), (3, f7(6)), (5, f7(4))]);
    let out_nr2 = dec_nr
        .decode_with_erasures_into(&mut nr_word2, &[5, 0], &mut ws_nr)
        .expect("nr er+err");
    assert_eq!(out_nr2.positions(), &[0, 3, 5]);
    assert_eq!(out_nr2.magnitudes(), &[f7(2), f7(6), f7(4)]);
    assert_eq!(out_nr2.unflagged_errors(), 1);
    assert_eq!(out_nr2.erasures(), 2);
    assert!(nr_word2.iter().all(|&b| b == 0));

    // 3. Eliminated coordinate `e_0` absent from grid under Lex: I = <x_0 - y^2, y^3 - y> over F_7.
    let el0 = poly::<F7, 2>(&[([1, 0], f7(1)), ([0, 2], f7(6))]);
    let el1 = poly::<F7, 2>(&[([0, 3], f7(1)), ([0, 1], f7(6))]);
    let gb_el =
        GroebnerBasis::from_generators(MonomialOrder::Lex, &[el0, el1], OdLimits::default())
            .expect("gb_el");
    let aq_el = AffineQuotient::from_groebner(gb_el, OdLimits::default()).expect("aq_el");
    assert_eq!(aq_el.grid().len(), 3);
    assert!(aq_el.grid().index_of(&MultiIndex::new([1, 0])).is_none());

    let el_pts = [[f7(0), f7(0)], [f7(1), f7(1)], [f7(1), f7(6)]];
    let eval_el =
        EvaluationTable::from_affine_points(&aq_el, &el_pts, OdLimits::default()).expect("eval_el");
    let checks_el = CheckMask::from_indices(3, &[0, 1]).expect("checks_el");
    let dec_el =
        Decoder::new(aq_el.clone(), checks_el.clone(), eval_el, Limits::default()).expect("dec_el");
    let mut ws_el = dec_el.workspace().expect("ws_el");
    let mut el_word = make_word::<F7>(3, &[(2, f7(5))]);
    let out_el = dec_el
        .decode_into(&mut el_word, &mut ws_el)
        .expect("el 1-err");
    assert_eq!(out_el.positions(), &[2]);
    assert_eq!(out_el.magnitudes(), &[f7(5)]);
    assert!(el_word.iter().all(|&b| b == 0));

    // Reject an off-variety point (y = 2 violates y^3 - y = 0) built via from_rows!
    let bad_rows: &[&[Elem<F7>]] = &[&[f7(1), f7(1)], &[f7(0), f7(2)], &[f7(0), f7(4)]];
    let bad_eval = EvaluationTable::from_rows(bad_rows, OdLimits::default()).expect("bad_eval");
    assert!(matches!(
        Decoder::new(aq_el, checks_el, bad_eval, Limits::default()),
        Err(Error::InvalidEvaluationTable { .. })
    ));
}

#[test]
fn empty_grid_empty_check_mask_and_small_distance_boundaries() {
    let f7 = |v: u64| Elem::<F7>::from_residue(v).expect("f7");

    // 1. Unit ideal -> empty grid -> InsufficientHorizon.
    let one_poly = poly::<F7, 2>(&[([0, 0], f7(1))]);
    let gb_unit = GroebnerBasis::from_reduced(MonomialOrder::Lex, &[one_poly], OdLimits::default())
        .expect("unit");
    let aq_unit = AffineQuotient::from_groebner(gb_unit, OdLimits::default()).expect("aq_unit");
    assert!(aq_unit.grid().is_empty());
    assert_eq!(
        Completer::new(aq_unit.clone(), CheckMask::empty(), Limits::default()).unwrap_err(),
        Error::InsufficientHorizon {
            required: 1,
            available: 0
        }
    );

    // 2. CheckMask::empty() normalized to grid.len(), d_FR = 1.
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("f3^2");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");

    let comp_empty =
        Completer::new(aq.clone(), CheckMask::empty(), Limits::default()).expect("empty mask");
    assert_eq!(comp_empty.check_mask().horizon(), aq.grid().len());
    assert!(comp_empty.check_mask().is_empty());
    assert_eq!(comp_empty.designed_distance(), 1);
    assert_eq!(comp_empty.max_errors(), 0);
    let mut cws = comp_empty.workspace().expect("cws");
    let (completion, basis) = comp_empty
        .synthesize_into(&[], &mut cws)
        .expect("empty syn");
    assert_eq!(completion.len(), aq.grid().len());
    assert!(completion.syndromes().iter().all(|s| s.is_zero()));
    assert_eq!(completion.footprint_indices(), []);
    assert_eq!(basis.len(), 1);
    assert_eq!(basis.leading_monomial(0), &MultiIndex::new([0, 0]));

    let dec_empty = Decoder::new(
        aq.clone(),
        CheckMask::empty(),
        eval.clone(),
        Limits::default(),
    )
    .expect("dec empty");
    assert_eq!(dec_empty.designed_distance(), 1);
    assert_eq!(dec_empty.max_errors(), 0);
    assert_eq!(dec_empty.max_erasures(), 0);
    assert_eq!(dec_empty.max_errors_for_erasures(0), Some(0));
    assert_eq!(dec_empty.max_errors_for_erasures(1), None);
    let mut dws = dec_empty.workspace().expect("dws");
    let mut word = make_word::<F3>(pts.len(), &[(2, Elem::<F3>::ONE)]);
    let saved = word.clone();
    let out = dec_empty.decode_into(&mut word, &mut dws).expect("d=1 ok");
    assert_eq!(out.error_count(), 0);
    assert_eq!(word, saved);
    assert_eq!(
        dec_empty
            .decode_with_erasures_into(&mut word, &[0], &mut dws)
            .unwrap_err(),
        Error::TooManyErasures {
            count: 1,
            max_erasures: 0
        }
    );

    // 3. Nonempty mask missing index 0 => d_FR = 1; nonzero syndrome must return DecodingFailed.
    let mask_no0 = CheckMask::from_indices(aq.grid().len(), &[1]).expect("no0");
    let comp_no0 = Completer::new(aq.clone(), mask_no0.clone(), Limits::default()).expect("no0");
    assert_eq!(comp_no0.designed_distance(), 1);
    let mut cws_no0 = comp_no0.workspace().expect("cws_no0");
    assert_eq!(
        comp_no0
            .complete_syndromes_into(&[Elem::<F3>::ONE], &mut cws_no0)
            .unwrap_err(),
        Error::DecodingFailed
    );
    let dec_no0 =
        Decoder::new(aq.clone(), mask_no0, eval.clone(), Limits::default()).expect("dec_no0");
    let mut dws_no0 = dec_no0.workspace().expect("dws_no0");
    let mut w_no0 = make_word::<F3>(pts.len(), &[(1, Elem::<F3>::ONE)]);
    let saved_no0 = w_no0.clone();
    assert_eq!(
        dec_no0.decode_into(&mut w_no0, &mut dws_no0).unwrap_err(),
        Error::DecodingFailed
    );
    assert_eq!(w_no0, saved_no0);

    // 4. d_FR = 2 (checks = { 0 }): 0-erasure nonzero fails; 1-erasure succeeds via pure-erasure fast path.
    let mask_d2 = CheckMask::from_indices(aq.grid().len(), &[0]).expect("d2");
    let dec_d2 = Decoder::new(aq, mask_d2, eval, Limits::default()).expect("dec_d2");
    assert_eq!(dec_d2.designed_distance(), 2);
    assert_eq!(dec_d2.max_errors(), 0);
    assert_eq!(dec_d2.max_erasures(), 1);
    let mut dws_d2 = dec_d2.workspace().expect("dws_d2");
    let mut w_d2 = make_word::<F3>(pts.len(), &[(4, Elem::<F3>::from_residue(2).expect("2"))]);
    assert_eq!(
        dec_d2.decode_into(&mut w_d2, &mut dws_d2).unwrap_err(),
        Error::DecodingFailed
    );
    let out_d2 = dec_d2
        .decode_with_erasures_into(&mut w_d2, &[4], &mut dws_d2)
        .expect("1 erasure");
    assert_eq!(out_d2.positions(), &[4]);
    assert_eq!(
        out_d2.magnitudes(),
        &[Elem::<F3>::from_residue(2).expect("2")]
    );
    assert!(w_d2.iter().all(|&b| b == 0));
}

#[test]
fn constructor_validation_errors_limits_and_duplicate_points() {
    let aq = AffineQuotient::<F5, 1>::field_equations(MonomialOrder::Lex, OdLimits::default())
        .expect("f5^1");
    let checks = CheckMask::from_indices(5, &[0, 1, 2, 3]).expect("checks");
    let f5 = |v: u64| Elem::<F5>::from_residue(v).expect("f5");

    // Mismatched CheckMask horizon.
    let bad_mask = CheckMask::contiguous(4).expect("bad");
    assert!(matches!(
        Completer::new(aq.clone(), bad_mask, Limits::default()),
        Err(Error::InvalidCheckMask { .. })
    ));

    // Insufficient eval basis_count.
    let short_rows: &[&[Elem<F5>]] = &[&[f5(1), f5(1)], &[f5(0), f5(1)]];
    let short_eval = EvaluationTable::from_rows(short_rows, OdLimits::default()).expect("short");
    assert_eq!(
        Decoder::new(aq.clone(), checks.clone(), short_eval, Limits::default()).unwrap_err(),
        Error::InsufficientHorizon {
            required: 5,
            available: 2
        }
    );

    // Bad constant row (row[0] != 1).
    let bad_const_rows: &[&[Elem<F5>]] = &[
        &[f5(1), f5(2)],
        &[f5(0), f5(1)],
        &[f5(0), f5(1)],
        &[f5(0), f5(1)],
        &[f5(0), f5(1)],
    ];
    let bad_const = EvaluationTable::from_rows(bad_const_rows, OdLimits::default()).expect("bc");
    assert!(matches!(
        Decoder::new(aq.clone(), checks.clone(), bad_const, Limits::default()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Broken multiplicative recurrence (`x^2` wrong).
    let bad_mul_rows: &[&[Elem<F5>]] = &[
        &[f5(1), f5(1)],
        &[f5(1), f5(2)],
        &[f5(1), f5(3)], // should be 4
        &[f5(1), f5(3)],
        &[f5(1), f5(1)],
    ];
    let bad_mul = EvaluationTable::from_rows(bad_mul_rows, OdLimits::default()).expect("bm");
    assert!(matches!(
        Decoder::new(aq.clone(), checks.clone(), bad_mul, Limits::default()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Tight limits reject horizon & workspace bytes.
    assert!(matches!(
        Completer::new(
            aq.clone(),
            checks.clone(),
            Limits::default().with_max_horizon(4)
        ),
        Err(Error::ResourceLimit { .. })
    ));
    let comp_tiny_ws = Completer::new(
        aq.clone(),
        checks.clone(),
        Limits::default().with_max_workspace_bytes(16),
    );
    assert!(matches!(comp_tiny_ws, Err(Error::ResourceLimit { .. })));

    // Duplicate evaluation points -> rank-deficient erasure set MUST fail even when syndromes == 0!
    let dup_pts = [[f5(1)], [f5(1)], [f5(2)], [f5(3)], [f5(4)]];
    let dup_eval =
        EvaluationTable::from_affine_points(&aq, &dup_pts, OdLimits::default()).expect("dup");
    let dup_dec =
        Decoder::new(aq.clone(), checks.clone(), dup_eval, Limits::default()).expect("dup_dec");
    let mut dup_ws = dup_dec.workspace().expect("dup_ws");
    let mut zero_word = vec![0u8; 5 * F5::BYTES];
    assert_eq!(
        dup_dec
            .decode_with_erasures_into(&mut zero_word, &[0, 1], &mut dup_ws)
            .unwrap_err(),
        Error::DecodingFailed
    );

    // TooManyErasures checked BEFORE zero-syndrome fast exit!
    assert_eq!(
        dup_dec
            .decode_with_erasures_into(&mut zero_word, &[0, 1, 2, 3, 4], &mut dup_ws)
            .unwrap_err(),
        Error::TooManyErasures {
            count: 5,
            max_erasures: 4
        }
    );
    assert_eq!(
        dup_dec
            .decode_syndromes_with_erasures_into(&[f5(0); 4], &[0, 1, 2, 3, 4], &mut dup_ws)
            .unwrap_err(),
        Error::TooManyErasures {
            count: 5,
            max_erasures: 4
        }
    );
}

#[test]
fn noncanonical_prime_erased_zero_lane_canonicalization_and_transactional_failure() {
    type F251 = FiniteField<251, 1>;
    let aq = AffineQuotient::<F251, 1>::field_equations(MonomialOrder::Lex, OdLimits::default())
        .expect("f251");
    let pts: Vec<[Elem<F251>; 1]> = (0..12u64)
        .map(|i| [Elem::<F251>::from_residue(i).expect("res")])
        .collect();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = CheckMask::from_indices(aq.grid().len(), &[0, 1, 2, 3]).expect("d=5");

    let dec = Decoder::new(aq, checks, eval, Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");

    // Noncanonical prime-field encoding: residue 251 == 0 mod 251 (byte value 251 in u8 lane!).
    let mut word = vec![0u8; 12 * F251::BYTES];
    assert_eq!(F251::BYTES, 1);
    word[3] = 251; // noncanonical zero at erased coordinate 3!
    let out = dec
        .decode_with_erasures_into(&mut word, &[3], &mut ws)
        .expect("canonicalize zero erasure");
    assert_eq!(out.positions(), &[]);
    assert_eq!(out.magnitudes(), &[]);
    assert_eq!(out.error_count(), 0);
    assert_eq!(out.unflagged_errors(), 0);
    assert_eq!(out.erasures(), 1);
    assert_eq!(word[3], 0); // canonicalized!

    // Out-of-radius 4 errors (d_FR = 5, max_errors = 2) -> DecodingFailed, word untouched.
    let res = |v: u64| Elem::<F251>::from_residue(v).expect("res");
    let mut bad_word =
        make_word::<F251>(12, &[(0, res(7)), (2, res(13)), (5, res(19)), (9, res(29))]);
    let saved = bad_word.clone();
    assert_eq!(
        dec.decode_into(&mut bad_word, &mut ws).unwrap_err(),
        Error::DecodingFailed
    );
    assert_eq!(bad_word, saved);

    // Workspace remains 100% reusable after failure!
    let mut good_word = make_word::<F251>(12, &[(1, res(42)), (8, res(99))]);
    let out_good = dec.decode_into(&mut good_word, &mut ws).expect("reuse");
    assert_eq!(out_good.positions(), &[1, 8]);
    assert_eq!(out_good.magnitudes(), &[res(42), res(99)]);
    assert!(good_word.iter().all(|&b| b == 0));
}

#[test]
#[allow(clippy::too_many_lines)]
fn batch_sequential_and_parallel_and_zero_steady_state_allocations() {
    let aq =
        AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("gf4^2");
    let pts = affine_space_points::<Gf4, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = aq.grid().hyperbolic_check_mask(8).expect("hyp 8");
    let elems = all_field_elems::<Gf4>();

    let comp = Completer::new(aq.clone(), checks.clone(), Limits::default()).expect("comp");
    let mut cws = comp.workspace().expect("cws");

    let dec =
        Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
    let mut dws = dec.workspace().expect("dws");

    // Pre-build test inputs outside allocation tracking.
    let w1 = make_word::<Gf4>(16, &[(2, elems[1])]);
    let w2 = make_word::<Gf4>(16, &[(0, elems[2]), (7, elems[3])]);
    let w3 = make_word::<Gf4>(16, &[(1, elems[1]), (6, elems[2]), (15, elems[3])]);
    let w4 = make_word::<Gf4>(
        16,
        &[
            (0, elems[1]),
            (3, elems[2]),
            (5, elems[3]),
            (9, elems[1]),
            (12, elems[2]),
            (14, elems[3]),
        ],
    );
    let s1 = known_syndromes_of(&eval, &checks, &w1);
    let s3 = known_syndromes_of(&eval, &checks, &w3);
    let s_bad = known_syndromes_of(&eval, &checks, &w4);

    let mut frame_a = w1.clone();
    let mut frame_b = w2.clone();
    let mut frame_c = w3.clone();
    let mut frame_d = w4.clone();
    let mut frame_e = w4.clone();

    let mut batch_words_storage = [w1.clone(), w2.clone(), w3.clone(), w4.clone()];
    let mut batch_ws: Vec<Workspace<Gf4, 2>> =
        (0..4).map(|_| dec.workspace().expect("bws")).collect();
    let mut batch_res: Vec<Result<_, Error>> = vec![Err(Error::DecodingFailed); 4];

    // Reuse across ALL hot paths (alternating sizes + error paths; zero-alloc
    // is verified globally in `tests/zero_alloc.rs`).
    {
        assert!(comp.complete_syndromes_into(&s1, &mut cws).is_ok());
        assert!(comp.synthesize_into(&s3, &mut cws).is_ok());
        let _ = comp.complete_syndromes_into(&s_bad, &mut cws);
        assert!(comp.synthesize_into(&s1, &mut cws).is_ok());

        assert!(dec.complete_syndromes_into(&s3, &mut dws).is_ok());
        assert!(dec.synthesize_into(&s1, &mut dws).is_ok());
        assert!(dec.decode_syndromes_into(&s3, &mut dws).is_ok());
        assert!(
            dec.decode_syndromes_with_erasures_into(&s_bad, &[0, 3, 5, 9, 12, 14], &mut dws)
                .is_ok()
        );

        assert!(dec.decode_into(&mut frame_a, &mut dws).is_ok());
        assert!(dec.decode_into(&mut frame_b, &mut dws).is_ok());
        assert!(dec.decode_into(&mut frame_c, &mut dws).is_ok());
        // Failure + recovery reuse.
        let _ = dec.decode_into(&mut frame_d, &mut dws);
        assert!(
            dec.decode_with_erasures_into(&mut frame_e, &[0, 3, 5, 9, 12, 14], &mut dws)
                .is_ok()
        );

        // Batch sequential (no erasures).
        let mut word_refs: [&mut [u8]; 4] = {
            let (s0, rest) = batch_words_storage.split_at_mut(1);
            let (s1, rest) = rest.split_at_mut(1);
            let (s2, s3) = rest.split_at_mut(1);
            [&mut s0[0], &mut s1[0], &mut s2[0], &mut s3[0]]
        };
        dec.decode_batch_into(&mut word_refs, &mut batch_ws, &mut batch_res);
    }
    assert_eq!(batch_res[0].as_ref().expect("b0").error_count(), 1);
    assert_eq!(batch_res[1].as_ref().expect("b1").error_count(), 2);
    assert_eq!(batch_res[2].as_ref().expect("b2").error_count(), 3);
    assert!(batch_words_storage[0].iter().all(|&b| b == 0));
    assert!(batch_words_storage[1].iter().all(|&b| b == 0));
    assert!(batch_words_storage[2].iter().all(|&b| b == 0));

    // Batch with erasures (sequential).
    let mut er_words_storage = [w1.clone(), w3.clone(), w4.clone()];
    let erasures: [&[usize]; 3] = [&[], &[15], &[0, 3, 5, 9, 12, 14]];
    let mut er_ws: Vec<Workspace<Gf4, 2>> = (0..3).map(|_| dec.workspace().expect("ews")).collect();
    let mut er_outcomes = vec![Err(Error::DecodingFailed); 3];
    let mut er_slices: Vec<&mut [u8]> =
        er_words_storage.iter_mut().map(Vec::as_mut_slice).collect();
    dec.decode_batch_with_erasures_into(&mut er_slices, &erasures, &mut er_ws, &mut er_outcomes);
    assert_eq!(er_outcomes[0].as_ref().expect("e0").error_count(), 1);
    assert_eq!(er_outcomes[1].as_ref().expect("e1").unflagged_errors(), 2);
    assert_eq!(er_outcomes[1].as_ref().expect("e1").erasures(), 1);
    assert_eq!(er_outcomes[2].as_ref().expect("e2").error_count(), 6);
    assert_eq!(er_outcomes[2].as_ref().expect("e2").unflagged_errors(), 0);
    assert!(er_words_storage.iter().all(|w| w.iter().all(|&b| b == 0)));

    #[cfg(feature = "parallel")]
    {
        let mut par_words = [w1.clone(), w2.clone(), w3.clone()];
        let mut par_ws: Vec<Workspace<Gf4, 2>> =
            (0..3).map(|_| dec.workspace().expect("pws")).collect();
        let mut par_outcomes = vec![Err(Error::DecodingFailed); 3];
        let mut par_slices: Vec<&mut [u8]> = par_words.iter_mut().map(Vec::as_mut_slice).collect();
        dec.decode_batch_par_into(&mut par_slices, &mut par_ws, &mut par_outcomes);
        assert_eq!(par_outcomes[0].as_ref().expect("p0").error_count(), 1);
        assert_eq!(par_outcomes[1].as_ref().expect("p1").error_count(), 2);
        assert_eq!(par_outcomes[2].as_ref().expect("p2").error_count(), 3);
        assert!(par_words.iter().all(|w| w.iter().all(|&b| b == 0)));

        let mut par_er_words = [w1, w3, w4];
        let mut par_er_ws: Vec<Workspace<Gf4, 2>> =
            (0..3).map(|_| dec.workspace().expect("pews")).collect();
        let mut par_er_outcomes = vec![Err(Error::DecodingFailed); 3];
        let mut par_er_slices: Vec<&mut [u8]> =
            par_er_words.iter_mut().map(Vec::as_mut_slice).collect();
        dec.decode_batch_with_erasures_par_into(
            &mut par_er_slices,
            &erasures,
            &mut par_er_ws,
            &mut par_er_outcomes,
        );
        assert_eq!(par_er_outcomes[0].as_ref().expect("pe0").error_count(), 1);
        assert_eq!(
            par_er_outcomes[1].as_ref().expect("pe1").unflagged_errors(),
            2
        );
        assert_eq!(par_er_outcomes[2].as_ref().expect("pe2").error_count(), 6);
        assert!(par_er_words.iter().all(|w| w.iter().all(|&b| b == 0)));
    }
}

#[test]
fn gf256_univariate_post_horizon_recurrence_and_large_bucket_solve() {
    // 1D RS over GF(256) with d_FR = 17 (t_max = 8, max_erasures = 16) testing
    // post-horizon recurrence (`post_grid_indices` of length ~240) and solver ladder buckets!
    let aq =
        AffineQuotient::<Gf256, 1>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("gf256");
    let pts: Vec<[Elem<Gf256>; 1]> = (0..64u128)
        .map(|i| [Elem::<Gf256>::from_index(i).expect("idx")])
        .collect();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = CheckMask::from_indices(aq.grid().len(), &(0..16).collect::<Vec<_>>()).expect("k");
    assert_eq!(aq.grid().feng_rao_distance(&checks), 17);

    let dec =
        Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");

    // 8 errors (bucket 8) + full 256-syndrome completion via post-horizon recurrence!
    let errs8: Vec<(usize, Elem<Gf256>)> = [1, 7, 15, 22, 31, 40, 53, 62]
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            (
                p,
                Elem::<Gf256>::from_index((i as u128 + 1) * 17).expect("e"),
            )
        })
        .collect();
    let mut word8 = make_word::<Gf256>(64, &errs8);
    let full_s = full_syndromes(&eval, aq.grid().len(), &word8);
    let known_s = known_syndromes_of(&eval, &checks, &word8);

    let completion = dec
        .complete_syndromes_into(&known_s, &mut ws)
        .expect("complete 256");
    assert_eq!(completion.len(), 256);
    assert_eq!(completion.syndromes(), full_s.as_slice());

    let out8 = dec.decode_into(&mut word8, &mut ws).expect("8-err");
    assert_eq!(out8.error_count(), 8);
    assert!(word8.iter().all(|&b| b == 0));

    // 10 erasures + 3 unflagged errors (tau = 13 -> bucket 16!).
    let mut errs13 = errs8;
    for &(p, v) in &[(3, 101u128), (11, 103), (27, 107), (44, 109), (60, 113)] {
        errs13.push((p, Elem::<Gf256>::from_index(v).expect("e")));
    }
    let erased10 = [1, 3, 7, 11, 15, 22, 27, 31, 40, 44];
    let mut word13 = make_word::<Gf256>(64, &errs13);
    let out13 = dec
        .decode_with_erasures_into(&mut word13, &erased10, &mut ws)
        .expect("10er+3err");
    assert_eq!(out13.error_count(), 13);
    assert_eq!(out13.unflagged_errors(), 3);
    assert_eq!(out13.erasures(), 10);
    assert!(word13.iter().all(|&b| b == 0));
}

#[test]
#[should_panic(expected = "workspace does not belong")]
fn e3_mismatched_completer_workspace_panics() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("c");
    let c1 = Completer::new(aq.clone(), checks.clone(), Limits::default()).expect("c1");
    let c2 = Completer::new(aq, checks, Limits::default()).expect("c2");
    let mut ws2 = c2.workspace().expect("ws2");
    let known = vec![Elem::<F3>::ZERO; c1.check_mask().check_count()];
    let _ = c1.complete_syndromes_into(&known, &mut ws2);
}

#[test]
#[should_panic(expected = "workspace does not belong")]
fn e3_mismatched_decoder_workspace_panics() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("c");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let d1 = Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("d1");
    let d2 = Decoder::new(aq, checks, eval, Limits::default()).expect("d2");
    let mut ws2 = d2.workspace().expect("ws2");
    let mut word = vec![0u8; pts.len() * F3::BYTES];
    let _ = d1.decode_into(&mut word, &mut ws2);
}

#[test]
#[should_panic(expected = "duplicate erasure coordinate")]
fn e3_duplicate_erasure_panics() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("c");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let dec = Decoder::new(aq, checks, eval, Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let mut word = vec![0u8; pts.len() * F3::BYTES];
    let _ = dec.decode_with_erasures_into(&mut word, &[2, 2], &mut ws);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn e3_oob_erasure_panics() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("c");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let dec = Decoder::new(aq, checks, eval, Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let mut word = vec![0u8; pts.len() * F3::BYTES];
    let _ = dec.decode_with_erasures_into(&mut word, &[9], &mut ws);
}

#[test]
fn e3_batch_preflight_leaves_earlier_words_untouched_on_later_panic() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let checks = aq.grid().hyperbolic_check_mask(4).expect("c");
    let pts = affine_space_points::<F3, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let dec = Decoder::new(aq, checks, eval, Limits::default()).expect("dec");

    let mut w0 = make_word::<F3>(pts.len(), &[(1, Elem::<F3>::ONE)]);
    let saved_w0 = w0.clone();
    let mut w1 = vec![0u8; pts.len() * F3::BYTES];
    let mut ws = [dec.workspace().expect("ws0"), dec.workspace().expect("ws1")];
    let mut outcomes = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];

    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut word_slices: [&mut [u8]; 2] = [&mut w0, &mut w1];
        let erasures: [&[usize]; 2] = [&[], &[99]];
        dec.decode_batch_with_erasures_into(&mut word_slices, &erasures, &mut ws, &mut outcomes);
    }));
    assert!(caught.is_err());
    assert_eq!(
        w0, saved_w0,
        "frame 0 must remain untouched after preflight panic"
    );
}

#[test]
#[should_panic(expected = "out of bounds")]
fn e3_monomial_basis_leading_monomial_oob_panics() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let comp = Completer::new(aq, CheckMask::empty(), Limits::default()).expect("comp");
    let mut ws = comp.workspace().expect("ws");
    let (_, basis) = comp.synthesize_into(&[], &mut ws).expect("syn");
    let _ = basis.leading_monomial(1);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn e3_monomial_basis_terms_oob_panics() {
    let aq =
        AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq");
    let comp = Completer::new(aq, CheckMask::empty(), Limits::default()).expect("comp");
    let mut ws = comp.workspace().expect("ws");
    let (_, basis) = comp.synthesize_into(&[], &mut ws).expect("syn");
    let _ = basis.terms(1);
}

#[test]
fn simultaneous_overlapping_case_b_and_zero_sum_footprint_jumps() {
    // F_7^2 under GradedLex, hyperbolic d_FR = 10 (`t_max = 4`, `max_erasures = 9`).
    let f7 = |v: u64| Elem::<F7>::from_residue(v).expect("f7");
    let aq =
        AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("f7^2");
    let pts = affine_space_points::<F7, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let checks = aq.grid().hyperbolic_check_mask(10).expect("hyp 10");
    assert_eq!(aq.grid().feng_rao_distance(&checks), 10);

    let dec =
        Decoder::new(aq.clone(), checks.clone(), eval.clone(), Limits::default()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let find_pt = |x: u64, y: u64| -> usize {
        pts.iter()
            .position(|p| p[0] == f7(x) && p[1] == f7(y))
            .expect("point")
    };

    // 1. Zero-sum 2x2 square {(0,0),(1,0),(0,1),(1,1)} with magnitudes (+1,-1,-1,+1):
    // s_{0,0} = s_{0,1} = s_{1,0} = s_{0,2} = 0, first failure at u = [1, 1] jumps |Delta_err| 0 -> 4!
    let p00 = find_pt(0, 0);
    let p10 = find_pt(1, 0);
    let p01 = find_pt(0, 1);
    let p11 = find_pt(1, 1);
    let mut sq_word = make_word::<F7>(
        pts.len(),
        &[(p00, f7(1)), (p10, f7(6)), (p01, f7(6)), (p11, f7(1))],
    );
    let full_s = full_syndromes(&eval, aq.grid().len(), &sq_word);
    let known_s = known_syndromes_of(&eval, &checks, &sq_word);
    let (completion, basis) = dec
        .synthesize_into(&known_s, &mut ws)
        .expect("zero-sum synth");
    assert_eq!(completion.syndromes(), full_s.as_slice());
    assert_eq!(completion.footprint_indices().len(), 4);
    assert_basis_vanishes_on_points(basis, MonomialOrder::GradedLex, &pts, &[p00, p10, p01, p11]);

    let out_sq = dec
        .decode_into(&mut sq_word, &mut ws)
        .expect("zero-sum decode");
    assert_eq!(out_sq.error_count(), 4);
    assert!(sq_word.iter().all(|&b| b == 0));

    // 2. Simultaneous overlapping Case B failures with erasure seeding (C10 & C11!):
    // Erase (0, 0) (`Delta_U = {[0,0]}`, `F_U = {x_1, x_0}`), place 4 unflagged errors at
    // (1, 1), (2, 1), (1, 2), (2, 2) with magnitudes (+1, -1, -1, +1) => 2*4 + 1 = 9 < 10!
    // At stage u = [1, 1], BOTH x_1 (`beta = [1, 0]`) and x_0 (`beta = [0, 1]`) trigger Case B
    // simultaneously with overlapping failure downsets at `[0, 0]`, giving |Delta_err| = 3 (not 4)!
    let p21 = find_pt(2, 1);
    let p12 = find_pt(1, 2);
    let p22 = find_pt(2, 2);
    let mut overlap_word = make_word::<F7>(
        pts.len(),
        &[(p11, f7(1)), (p21, f7(6)), (p12, f7(6)), (p22, f7(1))],
    );
    let out_ov = dec
        .decode_with_erasures_into(&mut overlap_word, &[p00], &mut ws)
        .expect("simultaneous overlapping case B");
    assert_eq!(out_ov.error_count(), 4);
    assert_eq!(out_ov.unflagged_errors(), 4);
    assert_eq!(out_ov.erasures(), 1);
    assert!(overlap_word.iter().all(|&b| b == 0));
}

#[test]
fn contiguous_full_checks_small_point_count_and_e3_length_panics() {
    let f7 = |v: u64| Elem::<F7>::from_residue(v).expect("f7");

    // 1. All checks known (`CheckMask::contiguous(grid.len())`) => d_FR = grid.len() + 1.
    let aq =
        AffineQuotient::<F2, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("f2^2");
    let pts = affine_space_points::<F2, 2>();
    let eval = EvaluationTable::from_affine_points(&aq, &pts, OdLimits::default()).expect("eval");
    let full_checks = CheckMask::contiguous(aq.grid().len()).expect("full");
    let dec_full = Decoder::new(aq, full_checks, eval, Limits::default()).expect("dec_full");
    assert_eq!(dec_full.designed_distance(), 5);
    assert_eq!(dec_full.max_erasures(), 4);
    assert_eq!(dec_full.max_errors(), 2);
    let mut ws_full = dec_full.workspace().expect("ws_full");

    // All 4 positions erased (pure-erasure fast path, tau = 4 == grid.len()).
    let one = Elem::<F2>::ONE;
    let mut word_all = make_word::<F2>(4, &[(0, one), (1, one), (2, one), (3, one)]);
    let out_all = dec_full
        .decode_with_erasures_into(&mut word_all, &[3, 1, 2, 0], &mut ws_full)
        .expect("all erased");
    assert_eq!(out_all.positions(), &[0, 1, 2, 3]);
    assert!(word_all.iter().all(|&b| b == 0));

    // 2. point_count < completer.max_errors(): Decoder still supports full Completer radius
    // in `complete_syndromes_into` while physically capping `max_errors` / `max_erasures`!
    let aq_big =
        AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("gf4^2");
    let big_checks = aq_big.grid().hyperbolic_check_mask(8).expect("hyp 8");
    let all_pts = affine_space_points::<Gf4, 2>();
    let eval_two = EvaluationTable::from_affine_points(&aq_big, &all_pts[..2], OdLimits::default())
        .expect("2 pts");
    let dec_two = Decoder::new(
        aq_big.clone(),
        big_checks.clone(),
        eval_two,
        Limits::default(),
    )
    .expect("dec_two");
    assert_eq!(dec_two.designed_distance(), 8);
    assert_eq!(dec_two.point_count(), 2);
    assert_eq!(dec_two.max_erasures(), 2);
    assert_eq!(dec_two.max_errors(), 2);
    assert_eq!(dec_two.max_errors_for_erasures(1), Some(1));
    assert_eq!(dec_two.max_errors_for_erasures(2), Some(0));
    assert_eq!(dec_two.max_errors_for_erasures(3), None);

    // 3-error syndrome vector from all 16 points completes accurately via `dec_two.complete_syndromes_into`!
    let eval_all =
        EvaluationTable::from_affine_points(&aq_big, &all_pts, OdLimits::default()).expect("all");
    let elems = all_field_elems::<Gf4>();
    let word3 = make_word::<Gf4>(16, &[(0, elems[1]), (5, elems[2]), (14, elems[3])]);
    let full_s3 = full_syndromes(&eval_all, aq_big.grid().len(), &word3);
    let known_s3 = known_syndromes_of(&eval_all, &big_checks, &word3);
    let mut ws_two = dec_two.workspace().expect("ws_two");
    let comp3 = dec_two
        .complete_syndromes_into(&known_s3, &mut ws_two)
        .expect("complete 3 errs on 2-pt decoder");
    assert_eq!(comp3.syndromes(), full_s3.as_slice());

    // 3. Single-point nilpotent ideal I = <x^2, y^2> over F_7 (grid len 4, 1 affine point).
    let x2 = poly::<F7, 2>(&[([2, 0], f7(1))]);
    let y2 = poly::<F7, 2>(&[([0, 2], f7(1))]);
    let gb_nil =
        GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[x2, y2], OdLimits::default())
            .expect("gb_nil");
    let aq_nil = AffineQuotient::from_groebner(gb_nil, OdLimits::default()).expect("aq_nil");
    let eval_nil =
        EvaluationTable::from_affine_points(&aq_nil, &[[f7(0), f7(0)]], OdLimits::default())
            .expect("eval_nil");
    let checks_nil = CheckMask::from_indices(4, &[0, 1, 2]).expect("c_nil");
    let dec_nil = Decoder::new(aq_nil, checks_nil, eval_nil, Limits::default()).expect("dec_nil");
    let mut ws_nil = dec_nil.workspace().expect("ws_nil");
    let mut nil_word = make_word::<F7>(1, &[(0, f7(5))]);
    let out_nil = dec_nil
        .decode_into(&mut nil_word, &mut ws_nil)
        .expect("nil 1-err");
    assert_eq!(out_nil.positions(), &[0]);
    assert_eq!(out_nil.magnitudes(), &[f7(5)]);
    assert!(nil_word.iter().all(|&b| b == 0));

    // 4. E3 panics on wrong known_syndromes length and wrong word byte length.
    let bad_syn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = dec_nil.complete_syndromes_into(&[f7(0)], &mut ws_nil);
    }));
    assert!(bad_syn.is_err());

    let bad_word = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut short = [0u8; 0];
        let _ = dec_nil.decode_into(&mut short, &mut ws_nil);
    }));
    assert!(bad_word.is_err());
}

#[test]
fn monomial_lex_r2_ideal_violation_and_batch_preflight_coverage() {
    let f5 = |v: u64| Elem::<F5>::from_residue(v).expect("f5");

    // 1. MonomialOrder::Lex with R = 2 on x^2 - y = 0, x^5 - x = 0 over F_5
    //    (also exercises Reduction::Monomial in fold_reduction_into!).
    let rel_y = poly::<F5, 2>(&[([0, 1], f5(1)), ([2, 0], f5(4))]); // y - x^2
    let rel_x5 = poly::<F5, 2>(&[([5, 0], f5(1)), ([1, 0], f5(4))]); // x^5 - x
    let gb_lex = GroebnerBasis::from_generators(
        MonomialOrder::Lex,
        &[rel_y.clone(), rel_x5.clone()],
        OdLimits::default(),
    )
    .expect("gb_lex");
    let aq_lex = AffineQuotient::from_groebner(gb_lex, OdLimits::default()).expect("aq_lex");
    let pts_lex: Vec<[Elem<F5>; 2]> = (0u64..5).map(|x| [f5(x), f5((x * x) % 5)]).collect();
    let eval_lex =
        EvaluationTable::from_affine_points(&aq_lex, &pts_lex, OdLimits::default()).expect("eval");
    let checks_lex = CheckMask::from_indices(aq_lex.grid().len(), &[0, 1, 2, 3]).expect("checks");
    let dec_lex = Decoder::new(
        aq_lex.clone(),
        checks_lex.clone(),
        eval_lex.clone(),
        Limits::default(),
    )
    .expect("dec_lex");
    let mut ws_lex = dec_lex.workspace().expect("ws_lex");
    let mut word_lex = make_word::<F5>(pts_lex.len(), &[(2, f5(3))]);
    let out_lex = dec_lex
        .decode_into(&mut word_lex, &mut ws_lex)
        .expect("lex 1-err");
    assert_eq!(out_lex.positions(), &[2]);
    assert_eq!(out_lex.magnitudes(), &[f5(3)]);

    // 2. Ideal vanishing check failure on a degree >= 2 generator (`x^2 = y` under GradedLex where LM = x^2 -> y,
    //    so Reduction::Monomial is exercised AND points NOT on the parabola trigger `InvalidEvaluationTable`!).
    let gb_gl = GroebnerBasis::from_generators(
        MonomialOrder::GradedLex,
        &[rel_y, rel_x5],
        OdLimits::default(),
    )
    .expect("gb_gl");
    let aq_gl = AffineQuotient::from_groebner(gb_gl, OdLimits::default()).expect("aq_gl");
    let bad_pts = [[f5(1), f5(2)], [f5(2), f5(3)], [f5(3), f5(1)]]; // x^2 != y
    let bad_row_vecs: Vec<Vec<Elem<F5>>> = (0..aq_gl.grid().len())
        .map(|b| {
            let exps = aq_gl.grid().monomial(b).exponents();
            bad_pts
                .iter()
                .map(|p| {
                    let mut v = Elem::<F5>::ONE;
                    for _ in 0..exps[0] {
                        v = v.mul(p[0]);
                    }
                    for _ in 0..exps[1] {
                        v = v.mul(p[1]);
                    }
                    v
                })
                .collect()
        })
        .collect();
    let bad_row_refs: Vec<&[Elem<F5>]> = bad_row_vecs.iter().map(Vec::as_slice).collect();
    let bad_eval = EvaluationTable::from_rows(&bad_row_refs, OdLimits::default()).expect("bad");
    let checks_gl = CheckMask::from_indices(aq_gl.grid().len(), &[0, 1, 2, 3]).expect("checks_gl");
    let err_ideal = Decoder::new(aq_gl, checks_gl, bad_eval, Limits::default()).unwrap_err();
    assert!(matches!(err_ideal, Error::InvalidEvaluationTable { .. }));

    // 3. Weighted order with post_grid_indices (low known check ceiling on larger grid).
    let aq_w = AffineQuotient::<F5, 2>::field_equations(
        MonomialOrder::Weighted([2, 3]),
        OdLimits::default(),
    )
    .expect("aq_w");
    let checks_w = CheckMask::from_indices(aq_w.grid().len(), &[0, 1, 2, 3]).expect("cw");
    let comp_w = Completer::new(aq_w, checks_w, Limits::default()).expect("comp_w");
    assert!(comp_w.designed_distance() >= 2);

    // 4. Batch E3 preflight panics (length mismatches & foreign workspace token).
    let dec_other =
        Decoder::new(aq_lex, checks_lex, eval_lex, Limits::default()).expect("dec_other");
    let ws_other = dec_other.workspace().expect("ws_other");

    let mut w0 = vec![0u8; pts_lex.len() * F5::BYTES];
    let mut w1 = vec![0u8; pts_lex.len() * F5::BYTES];
    let mut res1 = [Err(Error::DecodingFailed)];
    let mut res2 = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];

    // words.len() != workspaces.len()
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws_arr = [dec_lex.workspace().unwrap()];
            let mut words: [&mut [u8]; 2] = [&mut w0, &mut w1];
            dec_lex.decode_batch_into(&mut words, &mut ws_arr, &mut res2);
        }))
        .is_err()
    );

    // words.len() != results.len()
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws_arr = [dec_lex.workspace().unwrap(), dec_lex.workspace().unwrap()];
            let mut words: [&mut [u8]; 2] = [&mut w0, &mut w1];
            dec_lex.decode_batch_into(&mut words, &mut ws_arr, &mut res1);
        }))
        .is_err()
    );

    // foreign workspace token in batch
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws_owned = [ws_other];
            let mut words2: [&mut [u8]; 1] = [&mut w0];
            dec_lex.decode_batch_into(&mut words2, &mut ws_owned, &mut res1);
        }))
        .is_err()
    );

    // decode_batch_with_erasures_into length mismatches (erasures, workspaces, results)
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws_arr = [dec_lex.workspace().unwrap()];
            let mut words: [&mut [u8]; 1] = [&mut w0];
            let er: [&[usize]; 2] = [&[], &[]];
            dec_lex.decode_batch_with_erasures_into(&mut words, &er, &mut ws_arr, &mut res1);
        }))
        .is_err()
    );

    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws_arr = [dec_lex.workspace().unwrap(), dec_lex.workspace().unwrap()];
            let mut words: [&mut [u8]; 1] = [&mut w0];
            let er: [&[usize]; 1] = [&[]];
            dec_lex.decode_batch_with_erasures_into(&mut words, &er, &mut ws_arr, &mut res1);
        }))
        .is_err()
    );

    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws_arr = [dec_lex.workspace().unwrap()];
            let mut words: [&mut [u8]; 1] = [&mut w0];
            let er: [&[usize]; 1] = [&[]];
            dec_lex.decode_batch_with_erasures_into(&mut words, &er, &mut ws_arr, &mut res2);
        }))
        .is_err()
    );

    // Tight max_horizon on exterior stages in collect_exterior_stages.
    let aq_f4 =
        AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("gf4^2");
    let checks_f4 = aq_f4.grid().hyperbolic_check_mask(8).expect("hyp8");
    let err_stages = Completer::new(
        aq_f4.clone(),
        checks_f4.clone(),
        Limits::default().with_max_horizon(16),
    );
    assert!(matches!(err_stages, Err(Error::ResourceLimit { .. })));

    // 5. Out-of-radius arbitrary/corrupted syndrome vectors on GF(4)^2 and Weighted F_5^2
    //    exercise out-of-radius BMS rejection guards and post_grid_indices completion cleanly.
    let comp_f4 = Completer::new(aq_f4.clone(), checks_f4.clone(), Limits::default()).expect("c");
    let mut ws_f4 = comp_f4.workspace().expect("ws");
    let elems4 = all_field_elems::<Gf4>();
    let k_len = checks_f4.known_indices().len();
    for seed in 1u64..40 {
        let mut s = seed;
        let bad_syn: Vec<Elem<Gf4>> = (0..k_len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                elems4[(s as usize) % elems4.len()]
            })
            .collect();
        let _ = comp_f4.complete_syndromes_into(&bad_syn, &mut ws_f4);
    }

    // Complete a 1-error syndrome on a Weighted(2, 3) grid with non-empty `post_grid_indices`.
    let aq_w2 = AffineQuotient::<F5, 2>::field_equations(
        MonomialOrder::Weighted([2, 3]),
        OdLimits::default(),
    )
    .expect("aq_w2");
    let checks_w2 = aq_w2.grid().hyperbolic_check_mask(4).expect("hyp4");
    let pts_w2 = affine_space_points::<F5, 2>();
    let eval_w2 =
        EvaluationTable::from_affine_points(&aq_w2, &pts_w2, OdLimits::default()).expect("eval_w2");
    let dec_w2 = Decoder::new(aq_w2.clone(), checks_w2, eval_w2, Limits::default()).expect("dec");
    let mut ws_w2 = dec_w2.workspace().expect("ws_w2");
    let mut word_w2 = make_word::<F5>(pts_w2.len(), &[(7, f5(4))]);
    let out_w2 = dec_w2
        .decode_into(&mut word_w2, &mut ws_w2)
        .expect("1-err weighted");
    assert_eq!(out_w2.positions(), &[7]);
    assert_eq!(out_w2.magnitudes(), &[f5(4)]);

    // Weighted(2, 3) with low known check ceiling so post_grid_indices is populated and exercised.
    let checks_w3 = CheckMask::from_indices(aq_w2.grid().len(), &[0, 1, 2, 3, 4, 5]).expect("cw3");
    let comp_w3 = Completer::new(aq_w2.clone(), checks_w3.clone(), Limits::default()).expect("c3");
    let mut ws_w3 = comp_w3.workspace().expect("ws3");
    let eval_w3 =
        EvaluationTable::from_affine_points(&aq_w2, &pts_w2, OdLimits::default()).expect("eval_w3");
    let word_w3 = make_word::<F5>(pts_w2.len(), &[(3, f5(2))]);
    let syn_w3 = known_syndromes_of(&eval_w3, &checks_w3, &word_w3);
    let _ = comp_w3.complete_syndromes_into(&syn_w3, &mut ws_w3);

    // 6. 2-error Sakata BMS on parabola `x^2 = y, x^5 = x` under GradedLex where LM(x^2 - y) = x^2
    //    reduces via `Reduction::Monomial(y, 1)` inside `acc_add_reduction` (`monomial/bms.rs`).
    let rel_y2 = poly::<F5, 2>(&[([0, 1], f5(1)), ([2, 0], f5(4))]);
    let rel_x5_2 = poly::<F5, 2>(&[([5, 0], f5(1)), ([1, 0], f5(4))]);
    let gb_para = GroebnerBasis::from_generators(
        MonomialOrder::GradedLex,
        &[rel_y2, rel_x5_2],
        OdLimits::default(),
    )
    .expect("gb_para");
    let aq_para = AffineQuotient::from_groebner(gb_para, OdLimits::default()).expect("aq_para");
    let pts_para: Vec<[Elem<F5>; 2]> = (0u64..5).map(|x| [f5(x), f5((x * x) % 5)]).collect();
    let eval_para = EvaluationTable::from_affine_points(&aq_para, &pts_para, OdLimits::default())
        .expect("eval");
    let checks_para = CheckMask::from_indices(aq_para.grid().len(), &[0, 1, 2, 3]).expect("cp");
    let dec_para =
        Decoder::new(aq_para, checks_para, eval_para, Limits::default()).expect("dec_para");
    let mut ws_para = dec_para.workspace().expect("ws_para");
    // 2 errors when d_FR >= 5, or 1 error + 1 erasure to force locator promotion through x^2 -> y!
    let mut w_para = make_word::<F5>(5, &[(1, f5(2)), (4, f5(3))]);
    let out_para = dec_para
        .decode_with_erasures_into(&mut w_para, &[1], &mut ws_para)
        .expect("parabola 1-err 1-erasure");
    assert_eq!(out_para.positions(), &[1, 4]);
    assert_eq!(out_para.magnitudes(), &[f5(2), f5(3)]);
}

#[test]
fn monomial_validation_guards_lex_univariate_and_zero_radius() {
    let f7 = |v: u64| Elem::<F7>::from_residue(v).expect("f7");
    let f5 = |v: u64| Elem::<F5>::from_residue(v).expect("f5");

    // 1. Univariate R = 1 MonomialOrder::Lex with prefix checks (exercises R == 1 Lex
    //    partitioning + post_grid_indices + 2-error + erasure decoding).
    let aq_uni = AffineQuotient::<F7, 1>::field_equations(MonomialOrder::Lex, OdLimits::default())
        .expect("aq_uni");
    let pts_uni: Vec<[Elem<F7>; 1]> = (0..7).map(|x| [f7(x)]).collect();
    let eval_uni =
        EvaluationTable::from_affine_points(&aq_uni, &pts_uni, OdLimits::default()).expect("e1");
    let checks_uni = CheckMask::from_indices(aq_uni.grid().len(), &[0, 1, 2, 3]).expect("c4");
    let dec_uni = Decoder::new(
        aq_uni.clone(),
        checks_uni,
        eval_uni.clone(),
        Limits::default(),
    )
    .expect("dec_uni");
    let mut ws_uni = dec_uni.workspace().expect("ws_uni");
    let mut w_uni = make_word::<F7>(7, &[(1, f7(3)), (5, f7(6))]);
    let out_uni = dec_uni
        .decode_into(&mut w_uni, &mut ws_uni)
        .expect("uni 2-err");
    assert_eq!(out_uni.positions(), &[1, 5]);
    assert_eq!(out_uni.magnitudes(), &[f7(3), f7(6)]);
    assert!(w_uni.iter().all(|&b| b == 0));

    // 2. Empty CheckMask (horizon == 0) normalization, mismatched horizon, and zero-radius d_FR <= 2.
    let empty_mask = CheckMask::from_indices(0, &[]).expect("empty0");
    let comp_empty = Completer::new(aq_uni.clone(), empty_mask, Limits::default()).expect("ce");
    assert!(comp_empty.designed_distance() <= 2);
    let wrong_mask = CheckMask::from_indices(3, &[0, 1]).expect("wrong3");
    assert!(matches!(
        Completer::new(aq_uni.clone(), wrong_mask, Limits::default()),
        Err(Error::InvalidCheckMask { .. })
    ));
    let mask_d2 = CheckMask::from_indices(aq_uni.grid().len(), &[0]).expect("d2");
    let dec_d2 =
        Decoder::new(aq_uni.clone(), mask_d2, eval_uni.clone(), Limits::default()).expect("dec_d2");
    assert_eq!(dec_d2.designed_distance(), 2);
    assert_eq!(dec_d2.max_errors(), 0);
    let mut ws_d2 = dec_d2.workspace().expect("ws_d2");
    let mut w_er = make_word::<F7>(7, &[(4, f7(5))]);
    let out_er = dec_d2
        .decode_with_erasures_into(&mut w_er, &[4], &mut ws_d2)
        .expect("d2 pure erasure");
    assert_eq!(out_er.positions(), &[4]);
    assert_eq!(out_er.magnitudes(), &[f7(5)]);

    // 3. validate_evaluation_table rejection branches:
    //    (a) basis_count < grid_len -> InsufficientHorizon
    let row0 = [Elem::<F7>::ONE; 7];
    let eval_short = EvaluationTable::from_rows(&[&row0], OdLimits::default()).expect("short");
    let checks_ok = CheckMask::from_indices(aq_uni.grid().len(), &[0, 1, 2, 3]).expect("c_ok");
    assert!(matches!(
        Decoder::new(
            aq_uni.clone(),
            checks_ok.clone(),
            eval_short,
            Limits::default()
        ),
        Err(Error::InsufficientHorizon { .. })
    ));

    //    (b) constant row != 1 -> InvalidEvaluationTable
    let mut rows_const: Vec<Vec<Elem<F7>>> = (0..eval_uni.basis_count())
        .map(|r| (0..7).map(|p| eval_uni.eval_at(r, p)).collect())
        .collect();
    rows_const[0][0] = f7(2);
    let rc_slices: Vec<&[Elem<F7>]> = rows_const.iter().map(Vec::as_slice).collect();
    let eval_bad_const = EvaluationTable::from_rows(&rc_slices, OdLimits::default()).expect("bc");
    assert!(matches!(
        Decoder::new(
            aq_uni.clone(),
            checks_ok.clone(),
            eval_bad_const,
            Limits::default()
        ),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    //    (c) multiplicative recurrence violation (x^2 row corrupted) -> InvalidEvaluationTable
    let mut rows_mul: Vec<Vec<Elem<F7>>> = (0..eval_uni.basis_count())
        .map(|r| (0..7).map(|p| eval_uni.eval_at(r, p)).collect())
        .collect();
    rows_mul[2][1] = rows_mul[2][1].add(Elem::<F7>::ONE);
    let rm_slices: Vec<&[Elem<F7>]> = rows_mul.iter().map(Vec::as_slice).collect();
    let eval_bad_mul = EvaluationTable::from_rows(&rm_slices, OdLimits::default()).expect("bm");
    assert!(matches!(
        Decoder::new(aq_uni, checks_ok, eval_bad_mul, Limits::default()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    //    (d) ideal relation violation: point (1, 3) does NOT lie on parabola y = x^2 over F_5!
    let rel_y = poly::<F5, 2>(&[([0, 1], f5(1)), ([2, 0], f5(4))]);
    let rel_x5 = poly::<F5, 2>(&[([5, 0], f5(1)), ([1, 0], f5(4))]);
    let gb_p = GroebnerBasis::from_generators(
        MonomialOrder::GradedLex,
        &[rel_y, rel_x5],
        OdLimits::default(),
    )
    .expect("gb_p");
    let aq_p = AffineQuotient::from_groebner(gb_p, OdLimits::default()).expect("aq_p");
    let bad_pts = [[f5(0), f5(0)], [f5(1), f5(3)], [f5(2), f5(4)]];
    let bad_rows: Vec<Vec<Elem<F5>>> = (0..aq_p.grid().len())
        .map(|b| {
            let exps = aq_p.grid().monomial(b).exponents();
            bad_pts
                .iter()
                .map(|pt| {
                    let mut val = Elem::<F5>::ONE;
                    for _ in 0..exps[0] {
                        val = val.mul(pt[0]);
                    }
                    for _ in 0..exps[1] {
                        val = val.mul(pt[1]);
                    }
                    val
                })
                .collect()
        })
        .collect();
    let bad_slices: Vec<&[Elem<F5>]> = bad_rows.iter().map(Vec::as_slice).collect();
    let eval_off = EvaluationTable::from_rows(&bad_slices, OdLimits::default()).expect("off");
    let checks_p = CheckMask::from_indices(aq_p.grid().len(), &[0, 1, 2]).expect("cp");
    assert!(matches!(
        Decoder::new(aq_p, checks_p, eval_off, Limits::default()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 4. Out-of-radius pseudorandom syndrome sweep with and without erasures on F_5^2
    //    (exercises Boyer-Moore majority vote flip `bal = w - bal` and Case B guards).
    let aq5 =
        AffineQuotient::<F5, 2>::field_equations(MonomialOrder::GradedLex, OdLimits::default())
            .expect("aq5");
    let c5 = aq5.grid().hyperbolic_check_mask(6).expect("hyp6");
    let pts5 = affine_space_points::<F5, 2>();
    let eval5 = EvaluationTable::from_affine_points(&aq5, &pts5, OdLimits::default()).expect("e5");
    let dec5 = Decoder::new(aq5, c5.clone(), eval5, Limits::default()).expect("dec5");
    let mut ws5 = dec5.workspace().expect("ws5");
    let k5 = c5.known_indices().len();
    for seed in 1u64..120 {
        let mut s = seed;
        let syn: Vec<Elem<F5>> = (0..k5)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                f5(s % 5)
            })
            .collect();
        let _ = dec5.decode_syndromes_into(&syn, &mut ws5);
        let _ = dec5.decode_syndromes_with_erasures_into(&syn, &[0], &mut ws5);
    }
}
