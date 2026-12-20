//! Cross-engine differential equivalence, standalone mathematical oracles
//! (scalar 1D BM+Chien+Forney & naive O(M^4) Gaussian matrix Feng–Rao), and
//! end-to-end `funcfield::OnePointBasis` algebraic-geometry curve & tower sweeps.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation
)]

use fengrao_engine::matrix;
use fengrao_engine::monomial;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use funcfield::curves::{
    elliptic, garcia_stichtenoth_wild, hermitian, klein_quartic, norm_trace, suzuki,
};
use funcfield::params::Limits as FfLimits;
use funcfield::place::RationalPlace;
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;

type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type Gf8 = FiniteField<2, 3, BinaryPoly<0xb>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;
type F7 = FiniteField<7, 1, Residue>;
type F11 = FiniteField<11, 1, Residue>;
type F17 = FiniteField<17, 1, Residue>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

/// Independent scalar 1D Berlekamp–Massey + Chien + Vandermonde Forney oracle
/// over arbitrary distinct evaluation points `X_k` (works in char 2 and odd char).
fn oracle_1d_rs_decode<F: FieldBuffer>(
    points: &[Elem<F>],
    syndromes: &[Elem<F>],
) -> Option<(Vec<usize>, Vec<Elem<F>>)> {
    let m = syndromes.len();
    // Berlekamp–Massey for sigma(z) = 1 + sigma_1 z + ... + sigma_L z^L
    // satisfying sum_{j=0}^L sigma_j S_{r - j} = 0.
    let mut c = vec![Elem::<F>::ONE];
    let mut b = vec![Elem::<F>::ONE];
    let mut l = 0usize;
    let mut shift = 1usize;
    let mut b_disc = Elem::<F>::ONE;

    for r in 0..m {
        let mut d = syndromes[r];
        for i in 1..=l {
            if i < c.len() {
                d = d.add(c[i].mul(syndromes[r - i]));
            }
        }
        if d.is_zero() {
            shift += 1;
        } else {
            let t = c.clone();
            let factor = d.mul(b_disc.inv());
            let need = b.len() + shift;
            if c.len() < need {
                c.resize(need, Elem::<F>::ZERO);
            }
            for (i, &bi) in b.iter().enumerate() {
                c[i + shift] = c[i + shift].sub(factor.mul(bi));
            }
            if 2 * l <= r {
                l = r + 1 - l;
                b = t;
                b_disc = d;
                shift = 1;
            } else {
                shift += 1;
            }
        }
    }

    if 2 * l > m {
        return None;
    }
    if l == 0 {
        return Some((Vec::new(), Vec::new()));
    }

    // Locate roots: monic locator in X is sum_{j=0}^L c[j] * X^{L - j} == 0!
    let mut positions = Vec::new();
    for (k, &xk) in points.iter().enumerate() {
        let mut acc = Elem::<F>::ZERO;
        for &cj in c.iter().take(l + 1) {
            acc = acc.mul(xk).add(cj);
        }
        if acc.is_zero() {
            positions.push(k);
        }
    }
    if positions.len() != l {
        return None;
    }

    // Solve L x L Vandermonde system sum_j e_j * X_{pos[j]}^r = S_r via Gaussian elimination.
    let mut a = vec![vec![Elem::<F>::ZERO; l + 1]; l];
    for r in 0..l {
        for (col, &p) in positions.iter().enumerate() {
            let mut pow = Elem::<F>::ONE;
            for _ in 0..r {
                pow = pow.mul(points[p]);
            }
            a[r][col] = pow;
        }
        a[r][l] = syndromes[r];
    }
    for col in 0..l {
        let piv = (col..l).find(|&r| !a[r][col].is_zero())?;
        a.swap(col, piv);
        let inv = a[col][col].inv();
        for cell in &mut a[col][col..=l] {
            *cell = cell.mul(inv);
        }
        for r in 0..l {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f.is_zero() {
                continue;
            }
            for k in col..=l {
                let prod = f.mul(a[col][k]);
                a[r][k] = a[r][k].sub(prod);
            }
        }
    }
    let mags: Vec<Elem<F>> = (0..l).map(|r| a[r][l]).collect();
    Some((positions, mags))
}

/// Independent naive Gaussian matrix Feng–Rao majority-voting oracle over any
/// `OrderTable<F>` (both WB and WWB).
fn oracle_naive_matrix_complete<F: FieldBuffer>(
    table: &OrderTable<F>,
    checks: &CheckMask,
    known: &[Elem<F>],
) -> Option<Vec<Elem<F>>> {
    let h = table.syndrome_horizon();
    let rows = table.row_count();
    let cols = table.col_count();
    let mut s = vec![Elem::<F>::ZERO; h];
    let mut known_map = vec![None; h];
    for (pos, &idx) in checks.known_indices().iter().enumerate() {
        known_map[idx] = Some(known[pos]);
    }
    let mut mat = vec![vec![Elem::<F>::ZERO; cols]; rows];

    for u in 0..h {
        let val = if let Some(kval) = known_map[u] {
            kval
        } else {
            let mut votes: Vec<(Elem<F>, usize)> = Vec::new();
            let mut total_voters = 0usize;
            for &(ri, cj) in table.stage_cells(u) {
                let i = ri as usize;
                let j = cj as usize;
                let j_cols: Vec<usize> = (0..cols)
                    .filter(|&q| table.cell_order(i, q).is_some_and(|w| w < u))
                    .collect();
                // Check if mat[0..i, j] in colspan(mat[0..i, j_cols]) and
                // mat[i, j_cols] in rowspan(mat[0..i, j_cols]).
                let Some(pred_cell) = naive_submatrix_predict(&mat, i, j, &j_cols) else {
                    continue;
                };
                let (lead, lower) = table.cell_expansion(i, j);
                let mut rhs = pred_cell;
                for &(v, c) in lower {
                    rhs = rhs.sub(c.mul(s[v as usize]));
                }
                let vote = rhs.mul(lead.inv());
                total_voters += 1;
                if let Some((_, cnt)) = votes.iter_mut().find(|(cand, _)| *cand == vote) {
                    *cnt += 1;
                } else {
                    votes.push((vote, 1));
                }
            }
            let (best_val, best_cnt) = votes.into_iter().max_by_key(|&(_, c)| c)?;
            if 2 * best_cnt <= total_voters {
                return None;
            }
            best_val
        };
        s[u] = val;
        for &(ri, cj) in table.stage_cells(u) {
            let i = ri as usize;
            let j = cj as usize;
            let (lead, lower) = table.cell_expansion(i, j);
            let mut acc = lead.mul(val);
            for &(v, c) in lower {
                acc = acc.add(c.mul(s[v as usize]));
            }
            mat[i][j] = acc;
        }
    }
    Some(s)
}

fn naive_submatrix_predict<F: FieldBuffer>(
    mat: &[Vec<Elem<F>>],
    i: usize,
    j: usize,
    j_cols: &[usize],
) -> Option<Elem<F>> {
    // Row-reduce [A | b] where A = mat[0..i, j_cols], b = mat[0..i, j].
    let m = i;
    let k = j_cols.len();
    let mut aug = vec![vec![Elem::<F>::ZERO; k + 1]; m];
    for r in 0..m {
        for (c, &col) in j_cols.iter().enumerate() {
            aug[r][c] = mat[r][col];
        }
        aug[r][k] = mat[r][j];
    }
    let mut piv_cols = Vec::new();
    let mut rank = 0usize;
    for c in 0..k {
        if let Some(p) = (rank..m).find(|&r| !aug[r][c].is_zero()) {
            aug.swap(rank, p);
            let inv = aug[rank][c].inv();
            for cell in &mut aug[rank][c..=k] {
                *cell = cell.mul(inv);
            }
            for r in 0..m {
                if r == rank {
                    continue;
                }
                let f = aug[r][c];
                if f.is_zero() {
                    continue;
                }
                for col in c..=k {
                    let prod = f.mul(aug[rank][col]);
                    aug[r][col] = aug[r][col].sub(prod);
                }
            }
            piv_cols.push(c);
            rank += 1;
        }
    }
    // (R2) b in colspan(A) iff all rows r >= rank have aug[r][k] == 0.
    for row in &aug[rank..m] {
        if !row[k].is_zero() {
            return None;
        }
    }
    // (R1) c = mat[i, j_cols] in rowspan(A): reduce c by RREF rows `aug[0..rank]`.
    let mut c_row: Vec<Elem<F>> = j_cols.iter().map(|&col| mat[i][col]).collect();
    let mut pred = Elem::<F>::ZERO;
    for (r, &pc) in piv_cols.iter().enumerate() {
        let f = c_row[pc];
        if f.is_zero() {
            continue;
        }
        for col in 0..k {
            let prod = f.mul(aug[r][col]);
            c_row[col] = c_row[col].sub(prod);
        }
        pred = pred.add(f.mul(aug[r][k]));
    }
    if c_row.iter().any(|v| !v.is_zero()) {
        return None;
    }
    Some(pred)
}

#[test]
fn genus_zero_four_way_equivalence_binary_and_prime() {
    fn run_case<F: FieldBuffer>(n: usize, m: usize, error_patterns: &[(&[usize], &[u128])]) {
        let od = OdLimits::default();
        let lim = Limits::default();
        let pts: Vec<Elem<F>> = (0..n)
            .map(|i| Elem::<F>::from_index(i as u128).expect("pt"))
            .collect();
        let mut rows: Vec<Vec<Elem<F>>> = Vec::with_capacity(n);
        for d in 0..n {
            rows.push(
                pts.iter()
                    .map(|&p| {
                        let mut v = Elem::<F>::ONE;
                        for _ in 0..d {
                            v = v.mul(p);
                        }
                        v
                    })
                    .collect(),
            );
        }
        let slices: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
        let eval = EvaluationTable::from_rows(&slices, od).expect("eval");

        let sg = NumericalSemigroup::new(&[1], n, od).expect("sg");
        let rels = AperyRelations::<F>::new(&sg, &[], od).expect("rels");
        let alg_ap = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg ap");
        let alg_csr = alg_ap.to_general_algebra(od).expect("alg csr");
        let checks = CheckMask::from_indices(n, &(0..m).collect::<Vec<_>>()).expect("ch");

        let sg_ap_dec = semigroup::Decoder::new(alg_ap.clone(), checks.clone(), eval.clone(), lim)
            .expect("sg ap");
        let sg_csr_dec =
            semigroup::Decoder::new(alg_csr, checks.clone(), eval.clone(), lim).expect("sg csr");
        let tbl = OrderTable::from_semigroup(&alg_ap, od).expect("tbl");
        let mat_dec =
            matrix::Decoder::new(tbl.clone(), checks.clone(), eval.clone(), lim).expect("mat");

        let mut ws_ap = sg_ap_dec.workspace().expect("ws ap");
        let mut ws_csr = sg_csr_dec.workspace().expect("ws csr");
        let mut ws_mat = mat_dec.workspace().expect("ws mat");

        // Monomial 1D over full field (when n == F::ORDER)
        let mon_pair = if n as u128 == F::ORDER {
            let q =
                AffineQuotient::<F, 1>::field_equations(MonomialOrder::GradedLex, od).expect("q");
            let pts1: Vec<[Elem<F>; 1]> = pts.iter().map(|&p| [p]).collect();
            let ev1 = EvaluationTable::from_affine_points(&q, &pts1, od).expect("ev1");
            let dec1 = monomial::Decoder::new(q, checks.clone(), ev1, lim).expect("mon1");
            let ws1 = dec1.workspace().expect("ws1");
            Some((dec1, ws1))
        } else {
            None
        };
        let mut mon_pair = mon_pair;

        for &(pos, vals) in error_patterns {
            let mut elems = vec![Elem::<F>::ZERO; n];
            let expected_mags: Vec<Elem<F>> = vals
                .iter()
                .map(|&v| Elem::<F>::from_index(v).expect("e"))
                .collect();
            for (&p, &v) in pos.iter().zip(expected_mags.iter()) {
                elems[p] = v;
            }
            let word = pack_word::<F>(&elems);
            let known: Vec<Elem<F>> = (0..m)
                .map(|i| ops::dot_product::<F>(eval.basis_row(i), &word))
                .collect();

            // Standalone scalar 1D BM oracle
            let (o_pos, o_mag) = oracle_1d_rs_decode::<F>(&pts, &known).expect("1d oracle");
            assert_eq!(o_pos, pos);
            assert_eq!(o_mag, expected_mags);

            // Naive O(M^4) Gaussian matrix oracle
            let o_syn = oracle_naive_matrix_complete(&tbl, &checks, &known).expect("naive mat");

            // All 3/4 engines must match bit-identically!
            let mut w_ap = word.clone();
            let out_ap = sg_ap_dec.decode_into(&mut w_ap, &mut ws_ap).expect("ap");
            let mut w_csr = word.clone();
            let out_csr = sg_csr_dec
                .decode_into(&mut w_csr, &mut ws_csr)
                .expect("csr");
            let mut w_mat = word.clone();
            let out_mat = mat_dec.decode_into(&mut w_mat, &mut ws_mat).expect("mat");

            assert_eq!(out_ap.positions(), pos);
            assert_eq!(out_ap.magnitudes(), expected_mags.as_slice());
            assert_eq!(out_csr.positions(), pos);
            assert_eq!(out_csr.magnitudes(), expected_mags.as_slice());
            assert_eq!(out_mat.positions(), pos);
            assert_eq!(out_mat.magnitudes(), expected_mags.as_slice());
            assert_eq!(w_ap, w_csr);
            assert_eq!(w_ap, w_mat);

            let mat_comp = mat_dec
                .complete_syndromes_into(&known, &mut ws_mat)
                .expect("mat comp");
            assert_eq!(mat_comp.syndromes(), o_syn.as_slice());
            let ap_comp = sg_ap_dec
                .complete_syndromes_into(&known, &mut ws_ap)
                .expect("ap comp");
            assert_eq!(ap_comp.syndromes(), o_syn.as_slice());

            if let Some((ref dec1, ref mut ws1)) = mon_pair {
                let mut w_mon = word.clone();
                let out_mon = dec1.decode_into(&mut w_mon, ws1).expect("mon1");
                assert_eq!(out_mon.positions(), pos);
                assert_eq!(out_mon.magnitudes(), expected_mags.as_slice());
                assert_eq!(w_mon, w_ap);
            }
        }
    }

    run_case::<F17>(
        17,
        6,
        &[
            (&[], &[]),
            (&[0], &[5]),
            (&[3, 14], &[7, 16]),
            (&[0, 8, 16], &[1, 9, 15]),
        ],
    );
    run_case::<Gf256>(
        32,
        8,
        &[
            (&[], &[]),
            (&[0], &[1]),
            (&[4, 19], &[0x3a, 0xf1]),
            (&[0, 11, 22, 31], &[0x11, 0x22, 0x44, 0x88]),
        ],
    );
}

#[test]
fn funcfield_curves_and_towers_end_to_end_cross_check() {
    // Helper: extract OnePointBasis from a funcfield Curve, decode errors+erasures
    // via semigroup Apéry, General CSR, and (when full-rank) matrix WB + naive oracle.
    #[allow(clippy::too_many_arguments)]
    fn test_curve<F: FieldBuffer>(
        name: &str,
        curve: &funcfield::curves::Curve<F>,
        pole: RationalPlace<F>,
        eval_places: &[RationalPlace<F>],
        max_pole_order: usize,
        checks_override: Option<CheckMask>,
        err_positions: &[usize],
        erased: &[usize],
        check_matrix: bool,
    ) {
        let ff_lim = FfLimits::default();
        let od = OdLimits::default();
        let lim = Limits::default();
        let opb = curve
            .field()
            .one_point_basis(pole, max_pole_order, ff_lim)
            .unwrap_or_else(|e| panic!("{name}: one_point_basis failed: {e}"));
        let alg = opb.to_semigroup_algebra();
        let eval = opb
            .to_evaluation_table(eval_places, ff_lim)
            .unwrap_or_else(|e| panic!("{name}: to_evaluation_table failed: {e}"));
        let checks = checks_override.unwrap_or_else(|| {
            CheckMask::contiguous(alg.horizon_count()).expect("contiguous checks")
        });

        let dec = semigroup::Decoder::new(alg.clone(), checks.clone(), eval.clone(), lim)
            .unwrap_or_else(|e| panic!("{name}: semigroup::Decoder::new failed: {e}"));
        let mut ws = dec.workspace().expect("ws");

        let n = eval_places.len();
        let mut word_elems = vec![Elem::<F>::ZERO; n];
        let mut expected_mags = Vec::new();
        for (idx, &p) in err_positions.iter().enumerate() {
            let v = Elem::<F>::from_index(((idx as u128) % (F::ORDER - 1)) + 1).expect("e");
            word_elems[p] = v;
            expected_mags.push(v);
        }
        let orig = pack_word::<F>(&word_elems);

        let mut w_ap = orig.clone();
        let out_ap = dec
            .decode_with_erasures_into(&mut w_ap, erased, &mut ws)
            .unwrap_or_else(|e| panic!("{name}: Apéry decode failed: {e}"));
        assert_eq!(
            out_ap.positions(),
            err_positions,
            "{name}: positions mismatch"
        );
        assert_eq!(
            out_ap.magnitudes(),
            expected_mags.as_slice(),
            "{name}: mags mismatch"
        );
        assert!(w_ap.iter().all(|&b| b == 0), "{name}: nonzero residual");

        if check_matrix && alg.horizon_count() >= n {
            let tbl = OrderTable::from_semigroup(&alg, od).expect("tbl");
            if let Ok(mat_dec) =
                matrix::Decoder::new(tbl.clone(), checks.clone(), eval.clone(), lim)
            {
                let mut mws = mat_dec.workspace().expect("mws");
                let mut w_mat = orig;
                let out_mat = mat_dec
                    .decode_with_erasures_into(&mut w_mat, erased, &mut mws)
                    .unwrap_or_else(|e| panic!("{name}: matrix decode failed: {e}"));
                assert_eq!(out_mat.positions(), err_positions);
                assert_eq!(out_mat.magnitudes(), expected_mags.as_slice());

                if erased.is_empty() {
                    let known: Vec<Elem<F>> = checks
                        .known_indices()
                        .iter()
                        .map(|&i| {
                            ops::dot_product::<F>(eval.basis_row(i), &pack_word::<F>(&word_elems))
                        })
                        .collect();
                    let o_syn = oracle_naive_matrix_complete(&tbl, &checks, &known)
                        .expect("naive matrix oracle");
                    let m_comp = mat_dec
                        .complete_syndromes_into(&known, &mut mws)
                        .expect("mat comp");
                    assert_eq!(m_comp.syndromes(), o_syn.as_slice());
                }
            }
        }
    }

    let ff_lim = FfLimits::default();
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. Elliptic curve y^2 = x^3 + x + 1 over GF(11)
    {
        let z = Elem::<F11>::ZERO;
        let one = Elem::<F11>::ONE;
        let c = elliptic::<F11>(z, z, z, one, one, ff_lim).expect("elliptic");
        let places = c.field().rational_places(ff_lim).expect("places");
        let inf = places
            .iter()
            .find(|p| p.as_place().is_infinite())
            .expect("inf")
            .clone();
        let fin: Vec<RationalPlace<F11>> = places
            .into_iter()
            .filter(|p| !p.as_place().is_infinite())
            .collect();
        test_curve(
            "elliptic GF(11)",
            &c,
            inf,
            &fin,
            fin.len() + 2,
            Some(CheckMask::from_indices(fin.len() + 2, &[0, 1, 2, 3, 4, 5, 6]).expect("ch")),
            &[0, 4, 9],
            &[4],
            true,
        );
    }

    // 2. Hermitian curve over GF(16) (64 affine points, g = 6) with improved AG CheckMask tilde{C}(d)!
    {
        let c = hermitian::<Gf16>(ff_lim).expect("hermitian");
        let places = c.field().rational_places(ff_lim).expect("places");
        let inf = places
            .iter()
            .find(|p| p.as_place().is_infinite())
            .expect("inf")
            .clone();
        let fin: Vec<RationalPlace<Gf16>> = places
            .into_iter()
            .filter(|p| !p.as_place().is_infinite())
            .collect();
        assert_eq!(fin.len(), 64);
        let opb_imp = c
            .field()
            .one_point_basis(inf.clone(), 24, ff_lim)
            .expect("opb");
        let imp_mask = opb_imp
            .semigroup()
            .improved_check_mask(opb_imp.semigroup().horizon_count(), 9, od)
            .expect("improved mask");
        // Improved AG code tilde{C}(9) has strictly fewer checks than contiguous!
        assert!(imp_mask.check_count() < opb_imp.semigroup().horizon_count());
        test_curve(
            "Hermitian GF(16) improved tilde{C}(9)",
            &c,
            inf,
            &fin,
            24,
            Some(imp_mask),
            &[3, 17, 41, 62],
            &[],
            false,
        );
    }

    // 3. Klein quartic over GF(8) (g = 3)
    {
        let c = klein_quartic::<Gf8>(ff_lim).expect("klein");
        let places = c.field().rational_places(ff_lim).expect("places");
        let inf = places
            .iter()
            .find(|p| p.as_place().is_infinite())
            .expect("inf")
            .clone();
        let fin: Vec<RationalPlace<Gf8>> = places
            .into_iter()
            .filter(|p| !p.as_place().is_infinite())
            .collect();
        test_curve(
            "Klein quartic GF(8)",
            &c,
            inf,
            &fin,
            14,
            None,
            &[0, 5, 11],
            &[5],
            false,
        );
    }

    // 4. Norm-Trace curve over GF(16)
    {
        let c = norm_trace::<Gf16>(2, ff_lim).expect("norm_trace");
        let places = c.field().rational_places(ff_lim).expect("places");
        let inf = places
            .iter()
            .find(|p| p.as_place().is_infinite())
            .expect("inf")
            .clone();
        let fin: Vec<RationalPlace<Gf16>> = places
            .into_iter()
            .filter(|p| !p.as_place().is_infinite())
            .collect();
        test_curve(
            "Norm-Trace GF(16)",
            &c,
            inf,
            &fin,
            20,
            None,
            &[1, 20, 39, 55],
            &[1, 39],
            false,
        );
    }

    // 5. Suzuki curve over GF(8) (64 affine points, g = 14, <8, 10, 12, 13>)
    {
        let c = suzuki::<Gf8>(ff_lim).expect("suzuki");
        let places = c.field().rational_places(ff_lim).expect("places");
        let inf = places
            .iter()
            .find(|p| p.as_place().is_infinite())
            .expect("inf")
            .clone();
        let fin: Vec<RationalPlace<Gf8>> = places
            .into_iter()
            .filter(|p| !p.as_place().is_infinite())
            .collect();
        assert_eq!(fin.len(), 64);
        test_curve(
            "Suzuki GF(8)",
            &c,
            inf,
            &fin,
            34,
            None,
            &[2, 19, 44],
            &[19],
            false,
        );
    }

    // 6. Garcia–Stichtenoth wild tower height 1 over GF(4) (g = 1, 8 affine points)
    {
        let c = garcia_stichtenoth_wild::<Gf4>(1, ff_lim).expect("gs96 h1");
        let places = c.field().rational_places(ff_lim).expect("places");
        let inf = places
            .iter()
            .find(|p| p.as_place().is_infinite())
            .expect("inf")
            .clone();
        let fin: Vec<RationalPlace<Gf4>> = places
            .into_iter()
            .filter(|p| !p.as_place().is_infinite())
            .collect();
        test_curve(
            "GS96 wild h=1 GF(4)",
            &c,
            inf,
            &fin,
            6,
            None,
            &[1, 5],
            &[5],
            false,
        );
    }

    // 7. Monomial vs Matrix cross-check on 2D hyperbolic code over F_7^2
    let q = AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q7");
    let mut pts = Vec::new();
    for x in 0..7u128 {
        for y in 0..7u128 {
            pts.push([
                Elem::<F7>::from_index(x).expect("x"),
                Elem::<F7>::from_index(y).expect("y"),
            ]);
        }
    }
    let eval = EvaluationTable::from_affine_points(&q, &pts, od).expect("eval");
    let tbl = OrderTable::from_quotient_with_shape(&q, 10, 10, 49, od).expect("tbl");
    let known: Vec<usize> = (0..49).filter(|&u| tbl.nu(u) < 7).collect();
    let checks = CheckMask::from_indices(49, &known).expect("hyp");
    let mon_dec =
        monomial::Decoder::new(q.clone(), checks.clone(), eval.clone(), lim).expect("mon");
    let mat_dec = matrix::Decoder::new(tbl, checks, eval, lim).expect("mat");
    let mut mon_ws = mon_dec.workspace().expect("mws");
    let mut mat_ws = mat_dec.workspace().expect("matws");

    let mut elems = vec![Elem::<F7>::ZERO; 49];
    elems[2] = Elem::<F7>::from_index(3).expect("e");
    elems[18] = Elem::<F7>::from_index(5).expect("e");
    elems[47] = Elem::<F7>::from_index(6).expect("e");
    let orig = pack_word::<F7>(&elems);
    let mut w_mon = orig.clone();
    let mut w_mat = orig;
    let o_mon = mon_dec
        .decode_into(&mut w_mon, &mut mon_ws)
        .expect("mon dec");
    let o_mat = mat_dec
        .decode_into(&mut w_mat, &mut mat_ws)
        .expect("mat dec");
    assert_eq!(o_mon.positions(), o_mat.positions());
    assert_eq!(o_mon.magnitudes(), o_mat.magnitudes());
    assert_eq!(w_mon, w_mat);
}
