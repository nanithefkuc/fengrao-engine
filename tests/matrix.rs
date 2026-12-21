//! Comprehensive unit and integration tests for `fengrao_engine::matrix`.

#![forbid(unsafe_code)]

use fgf::binary::{AES, Polynomial};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::{CheckMask, OrderKind, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;

use fengrao_engine::error::Error;
use fengrao_engine::matrix::{Completer, CompleterWorkspace, Decoder, Workspace};
use fengrao_engine::params::Limits;

type Gf4 = FiniteField<2, 2, Polynomial<7>>;
type Gf8 = FiniteField<2, 3, Polynomial<11>>;
type Gf16 = FiniteField<2, 4, Polynomial<19>>;
type Gf256 = FiniteField<2, 8, Polynomial<AES>>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;

type CellSpec<'a, F> = Option<(usize, Elem<F>, &'a [(u32, Elem<F>)])>;

fn od_limits() -> OdLimits {
    OdLimits::default()
}

fn fr_limits() -> Limits {
    Limits::default()
}

fn encode_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut buf = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut buf, elems);
    buf
}

fn decode_word<F: FieldBuffer>(buf: &[u8]) -> Vec<Elem<F>> {
    let n = buf.len() / F::BYTES;
    let mut out = vec![Elem::<F>::ZERO; n];
    ops::unpack::<F>(&mut out, buf);
    out
}

fn compute_known_syndromes<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    checks: &CheckMask,
    error: &[Elem<F>],
) -> Vec<Elem<F>> {
    let packed = encode_word(error);
    checks
        .known_indices()
        .iter()
        .map(|&idx| ops::dot_product::<F>(eval.basis_row(idx), &packed))
        .collect()
}

fn compute_all_syndromes<F: FieldBuffer>(
    eval: &EvaluationTable<F>,
    horizon: usize,
    error: &[Elem<F>],
) -> Vec<Elem<F>> {
    let packed = encode_word(error);
    (0..horizon)
        .map(|idx| ops::dot_product::<F>(eval.basis_row(idx), &packed))
        .collect()
}

fn apply_error_to_zero<F: FieldBuffer>(n: usize, errs: &[(usize, Elem<F>)]) -> Vec<Elem<F>> {
    let mut e = vec![Elem::<F>::ZERO; n];
    for &(pos, mag) in errs {
        e[pos] = e[pos].add(mag);
    }
    e
}

fn build_rs_semigroup_table<F: FieldBuffer>(
    horizon: usize,
) -> (SemigroupAlgebra<F>, OrderTable<F>) {
    let sg = NumericalSemigroup::new(&[1], horizon, od_limits()).expect("rs semigroup");
    let apery = AperyRelations::<F>::new(&sg, &[], od_limits()).expect("rs apery");
    let alg = SemigroupAlgebra::from_apery(sg, apery, od_limits()).expect("rs alg");
    let table = OrderTable::from_semigroup(&alg, od_limits()).expect("rs order table");
    (alg, table)
}

fn build_rs_eval<F: FieldBuffer>(horizon: usize, points: &[Elem<F>]) -> EvaluationTable<F> {
    let mut rows: Vec<Vec<Elem<F>>> = Vec::with_capacity(horizon);
    rows.push(vec![Elem::<F>::ONE; points.len()]);
    for deg in 1..horizon {
        let prev = &rows[deg - 1];
        let next: Vec<Elem<F>> = prev
            .iter()
            .zip(points.iter())
            .map(|(&p, &x)| p.mul(x))
            .collect();
        rows.push(next);
    }
    let refs: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
    EvaluationTable::from_rows(&refs, od_limits()).expect("rs eval")
}

#[test]
fn trait_bounds_send_sync_clone_debug() {
    fn assert_completer<T: Clone + core::fmt::Debug + Send + Sync>() {}
    fn assert_decoder<T: Clone + core::fmt::Debug + Send + Sync>() {}
    fn assert_ws<T: core::fmt::Debug + Send>() {}

    assert_completer::<Completer<Gf256>>();
    assert_completer::<Completer<F7>>();
    assert_ws::<CompleterWorkspace<Gf256>>();
    assert_ws::<CompleterWorkspace<F7>>();
    assert_decoder::<Decoder<Gf256>>();
    assert_decoder::<Decoder<F7>>();
    assert_ws::<Workspace<Gf256>>();
    assert_ws::<Workspace<F7>>();
}

/// WB incremental Schur-complement LU with out-of-order pivot intersection
/// `(2, 0)` (stage 2) + `(1, 2)` (stage 5) -> `(2, 2)` (stage 6), verified
/// through both exact unknown-stage voting and sorted footprint extraction.
#[test]
fn wb_out_of_order_pivot_intersection_completer() {
    // 5 x 5 well-behaving order table with `l(i, j) = i + 2*j` on rows 0..5, cols 0..5
    // plus extra columns so stage 6 and stage 7 have >= 5 voters (`d_FR = 5`, `t_max = 2`).
    // Wait: to get nu(u) >= 5 on unknown stages while hitting `(2, 0)` BEFORE `(1, 2)`
    // and intersecting at `(2, 2)`, use a 6 x 6 table with:
    //   l(i, j) = i + j on a 6x6 matrix, except we use a rank-2 matrix S where
    //   Row 0 = [0, 0, 0, 0, 0, 0], Row 1 = [0, 0, 1, 2, 3, 4], Row 2 = [1, 0, 2, 4, 1, 3],
    //   and use `l(i, j) = i + 2*j`? No: with `l(i, j) = i + j` on 6x6:
    //   - Stage 0: (0,0)=0
    //   - Stage 1: (0,1)=0, (1,0)=0
    //   - Stage 2: (0,2)=0, (1,1)=0, (2,0)=1 -> PIVOT 0 at (2, 0)!
    //   - Stage 3: (0,3)=0, (1,2)=1 -> PIVOT 1 at (1, 2)!
    //   - Stage 4: (2,2)=2 -> INTERSECTION of row-pivot 0 `(2,0)` and col-pivot 1 `(1,2)`!
    //   And Row 3 = Row 1 + Row 2, Row 4 = 2*Row 1 + Row 2, Row 5 = Row 1 + 3*Row 2!
    //   Wait: in `S`, each entry `S[i, j]` equals `s[i + j]` ONLY if `S` is Hankel.
    //   With non-Hankel entries in a general `OrderTable`, give each cell its OWN lower-order
    //   offset OR distinct `l(i, j)`! Even simpler: let `s[u]` be arbitrary by encoding
    //   `S[i, j] = c_lead * s[u] + lower` where for stage 4,5,6,7,8,9 we have exact `S[i, j]`!
    let one = Elem::<F5>::ONE;
    let f5 = |x: u8| Elem::<F5>::from_raw(u64::from(x % 5));

    // Construct rank-2 matrix S = u0 * v0^T + u1 * v1^T over F_5 (6 x 6):
    //   u0 = [0, 0, 1, 1, 2, 3]  (first nonzero at row 2 -> pivot (2, 0))
    //   v0 = [1, 0, 2, 3, 4, 1]  (first nonzero at col 0)
    //   u1 = [0, 1, 2, 3, 1, 4]  (first nonzero at row 1 -> pivot (1, 2))
    //   v1 = [0, 0, 1, 4, 2, 3]  (first nonzero at col 2)
    // Let's check S at stages 0, 1, 2, 3, 4:
    //   Stage 0: (0,0) = 0
    //   Stage 1: (0,1)=0, (1,0)=0
    //   Stage 2: (0,2)=0, (1,1)=0, (2,0) = 1*1 + 2*0 = 1 -> PIVOT 0 at (2, 0)!
    //   Stage 3: (0,3)=0, (1,2) = 0*2 + 1*1 = 1 -> PIVOT 1 at (1, 2)!
    //            (2,1) = 0, (3,0) = 1
    //   Stage 4: (0,4)=0, (1,3)=4, (2,2) = 1*2 + 2*1 = 4 -> OUT-OF-ORDER INTERSECTION (2, 2)!
    //            (3,1)=0, (4,0)=2
    // Notice S[2, 2] = 4 != 0, S[1, 0] = 0, S[2, 0] = 1, S[1, 2] = 1!
    // To realize this exact rank-2 matrix S in a 6x6 WB OrderTable with `l(i, j) = i + j`
    // and horizon 11 (`0..11`), set `s[0..11] = [1, 1, ..., 1]` (all 1s) and for every cell
    // `(i, j)` with `u = i + j`, encode `S[i, j] = 1 * s[u] + (S[i, j] - 1) * s[0]` when `u > 0`
    // (or `S[0, 0] = 0 = 1 * s[0]` with `s[0] = 0`, `s[1..11] = 1`, using `s[1]` as lower term
    // for `u >= 2`!).
    // Wait: for `u = 0, 1`, `S[0,0]=0, S[0,1]=0, S[1,0]=0`, so `s[0] = 0, s[1] = 0`!
    // Let `s[2] = 1` (known!), and for EVERY cell with `u >= 3`:
    //   `S[i, j] = 1 * s[u] + (S[i, j] - s_true[u]) * s[2]`!
    // Check: for `u = 2`, `(0,2)=0, (1,1)=0, (2,0)=1` -> need distinct values at `u = 2`!
    // So set `s[0] = 1` (then `S[0,0] = 0` requires `S[0,0]` nonzero? Wait: if `s[0] = 0`, we can't
    // shift `u = 2` by `s[0]`). Instead make `s[0] = 1`, `l(i, j) = i + j + 1` (orders `1..=11`,
    // horizon 12), with known `s[0] = 1`! Then EVERY cell `(i, j)` has `order = i + j + 1 >= 1 > 0`,
    // so `lower = [(0, S[i, j] - s_true[order])]` is ALWAYS strictly lower (`0 < order`)!
    let u0 = [0u8, 0, 1, 1, 2, 3];
    let v0 = [1u8, 0, 2, 3, 4, 1];
    let u1 = [0u8, 1, 2, 3, 1, 4];
    let v1 = [0u8, 0, 1, 4, 2, 3];

    let s_mat =
        |i: usize, j: usize| -> Elem<F5> { f5(u0[i]).mul(f5(v0[j])).add(f5(u1[i]).mul(f5(v1[j]))) };

    // True syndromes `s[0..12]`: `s[0] = 1`, `s[u] = (u % 4 + 1) mod 5`.
    let true_s: Vec<Elem<F5>> = (0..12)
        .map(|u| if u == 0 { one } else { f5(((u % 4) + 1) as u8) })
        .collect();

    let mut lower_storage: Vec<Vec<(u32, Elem<F5>)>> = Vec::with_capacity(36);
    for i in 0..6 {
        for j in 0..6 {
            let order = i + j + 1;
            let diff = s_mat(i, j).sub(true_s[order]);
            if diff.is_zero() {
                lower_storage.push(Vec::new());
            } else {
                lower_storage.push(vec![(0u32, diff)]);
            }
        }
    }

    let mut cells: Vec<CellSpec<'_, F5>> = Vec::with_capacity(36);
    for i in 0..6 {
        for j in 0..6 {
            let order = i + j + 1;
            cells.push(Some((order, one, &lower_storage[i * 6 + j])));
        }
    }

    let table = OrderTable::from_cells(6, 6, 12, &cells, od_limits()).expect("wb table");
    assert_eq!(table.kind(), OrderKind::WellBehaving);

    // Stage orders:
    //   order 1: nu=1; order 2: nu=2; order 3: nu=3; order 4: nu=4;
    //   order 5 (i+j=4, contains (2,2)!): nu=5!
    //   order 6 (i+j=5, row 3..5 dependent on (2,0) and (1,2)!): nu=6!
    //   order 7 (i+j=6): nu=5!
    // Mark orders {0, 1, 2, 3, 4, 8, 9, 10, 11} known -> unknown = {5, 6, 7}, min nu = 5 -> d_FR = 5, t_max = 2!
    // Notice order 5 (i+j=4) contains BOTH the out-of-order intersection `(2, 2)` AND 3 free voters,
    // and stages 6 & 7 depend directly on `alpha[2, 1]` written at `(2, 2)`!
    let checks = CheckMask::from_indices(12, &[0, 1, 2, 3, 4, 8, 9, 10, 11]).expect("checks");
    let completer = Completer::new(table, checks.clone(), fr_limits()).expect("completer");
    assert_eq!(completer.designed_distance(), 5);
    assert_eq!(completer.max_errors(), 2);

    let known: Vec<Elem<F5>> = checks
        .known_indices()
        .iter()
        .map(|&idx| true_s[idx])
        .collect();
    let mut ws = completer.workspace().expect("ws");
    let completion = completer
        .complete_syndromes_into(&known, &mut ws)
        .expect("wb out-of-order completion must succeed");

    assert_eq!(completion.syndromes(), true_s.as_slice());
    // Pivots discovered in order `(2, 0)` then `(1, 2)` MUST be returned strictly ascending: `[1, 2]`.
    assert_eq!(completion.footprint_indices(), &[1, 2]);
}

/// Astra's 4×4 WWB counterexample (`r1-astra.log` C2): column 0 is absent on rows 1..3,
/// breaking filtered-global-LU while exact local prefix-rank `(R1)+(R2)` succeeds.
#[test]
fn wwb_astra_4x4_counterexample_completer_and_decoder() {
    let one = Elem::<F5>::ONE;
    let empty: &[(u32, Elem<F5>)] = &[];
    let cells: Vec<CellSpec<'_, F5>> = vec![
        Some((0, one, empty)),
        Some((1, one, empty)),
        Some((2, one, empty)),
        Some((3, one, empty)),
        None,
        Some((2, one, empty)),
        Some((3, one, empty)),
        None,
        None,
        Some((3, one, empty)),
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let table = OrderTable::from_cells(4, 4, 4, &cells, od_limits()).expect("astra wwb table");
    assert_eq!(table.kind(), OrderKind::WeaklyWellBehaving);

    let checks = CheckMask::from_indices(4, &[0, 1, 2]).expect("checks");
    assert_eq!(table.feng_rao_distance(&checks), 3);

    // 1. Completer test: unit error at x = 1 gives s = [1, 1, 1, 1].
    let completer = Completer::new(table.clone(), checks.clone(), fr_limits()).expect("completer");
    assert_eq!(completer.designed_distance(), 3);
    assert_eq!(completer.max_errors(), 1);
    let mut cws = completer.workspace().expect("cws");
    let comp = completer
        .complete_syndromes_into(&[one, one, one], &mut cws)
        .expect("astra 4x4 wwb completion");
    assert_eq!(comp.syndromes(), &[one, one, one, one]);
    assert_eq!(comp.footprint_indices(), &[0]);

    // 2. Full Decoder test over points {0, 1, 2, 3} in F_5: every single error + 2 erasures.
    let points = [
        Elem::<F5>::from_raw(0),
        Elem::<F5>::from_raw(1),
        Elem::<F5>::from_raw(2),
        Elem::<F5>::from_raw(3),
    ];
    let eval = build_rs_eval(4, &points);
    let decoder = Decoder::new(table, checks.clone(), eval.clone(), fr_limits()).expect("decoder");
    assert_eq!(decoder.designed_distance(), 3);
    assert_eq!(decoder.max_errors(), 1);
    assert_eq!(decoder.max_erasures(), 2);

    let mut dws = decoder.workspace().expect("dws");
    for pos in 0..4 {
        for raw in 1u64..5 {
            let mag = Elem::<F5>::from_raw(raw);
            let err = apply_error_to_zero(4, &[(pos, mag)]);
            let mut word = encode_word(&err);
            let outcome = decoder
                .decode_into(&mut word, &mut dws)
                .expect("decode single error on astra 4x4 wwb");
            assert_eq!(outcome.positions(), &[pos]);
            assert_eq!(outcome.magnitudes(), &[mag]);
            assert_eq!(decode_word::<F5>(&word), vec![Elem::<F5>::ZERO; 4]);
        }
    }

    // 2 erasures (`rho = 2 = max_erasures`, pure-erasure fast path).
    let err = apply_error_to_zero(
        4,
        &[(1, Elem::<F5>::from_raw(3)), (3, Elem::<F5>::from_raw(2))],
    );
    let mut word = encode_word(&err);
    let outcome = decoder
        .decode_with_erasures_into(&mut word, &[3, 1], &mut dws)
        .expect("decode 2 erasures on astra 4x4 wwb");
    assert_eq!(outcome.positions(), &[1, 3]);
    assert_eq!(
        outcome.magnitudes(),
        &[Elem::<F5>::from_raw(3), Elem::<F5>::from_raw(2)]
    );
    assert_eq!(outcome.unflagged_errors(), 0);
    assert_eq!(outcome.erasures(), 2);
    assert_eq!(decode_word::<F5>(&word), vec![Elem::<F5>::ZERO; 4]);
}

/// Carbon's 3×3 (`r1-carbon.log` F1) and Neon's 3×3 (`r1-neon.log` C2) WWB counterexamples:
/// embeds the exact 3×3 non-column-monotone rank-2 block inside a larger WWB table (`d_FR = 5`,
/// `t_max = 2`) where the critical stage (`u = 8` for Carbon, `u = 7` for Neon) is unknown.
/// Filtered global LU casts a false vote or invents a 3rd pivot; local `(R1)+(R2)` disqualifies
/// `(2, 2)` and recovers exact syndromes with rank 2.
#[test]
fn wwb_carbon_and_neon_3x3_counterexamples() {
    let f5 = |x: u8| Elem::<F5>::from_raw(u64::from(x % 5));
    let one = Elem::<F5>::ONE;

    // --- Carbon's 3x3 block embedded in 6x6 rank-2 matrix ---
    // Top-left 3x3 orders: [[0, 2, 6], [1, 3, 7], [9, 4, 8]]
    // Top-left 3x3 S: [[1, 0, 1], [1, 1, 2], [2, 1, 3]] (Row 2 = Row 0 + Row 1, rank 2)
    // Extend to 6 rows and 6 cols (all rows combinations of Row 0, Row 1; all cols combinations
    // of Col 0, Col 1):
    //   Rows: u[r] = (a_r, b_r): (1,0), (1,1), (2,1), (3,1), (1,2), (2,3)
    //   Cols: v[c] = (p_c, q_c): (1,0), (0,1), (1,1), (2,1), (1,2), (3,2)
    // Check top-left 3x3 of u*v^T:
    //   r=0: [1, 0, 1], r=1: [1, 1, 2], r=2: [2, 1, 3] -> EXACT MATCH!
    // Assign strictly row-monotone orders (per-row distinct) where stage `u = 8` has 5 cells:
    //   (2, 2)=8 (Carbon's trap cell!), plus (3, 3)=8, (4, 4)=8, (5, 5)=8, (0, 5)=8 -> wait:
    //   make sure rows 3, 4, 5 have ALL earlier columns < 8 so they ARE valid voters!
    //   Let's check order matrix (6x6, horizon = 20, offset +1 so order 0 holds constant `s[0]=1`):
    //     col 0: [1, 2, 10, 11, 12, 13]   (strictly increasing!)
    //     col 1: [3, 4,  5,  6,  7,  8]   (strictly increasing!)
    //     col 2: [7, 8,  9, 10, 11, 12]   (strictly increasing! Carbon's cell (2,2) is order 9!)
    //     col 3: [2, 3,  4,  9, 13, 14]   (strictly increasing! wait row 0 has 1,3,7,2 -> distinct!)
    //     col 4: [4, 5,  6,  7,  9, 15]   (distinct per row? row 0: 1,3,7,2,4; row 1: 2,4,8,3,5;
    //                                      row 2: 10,5,9,4,6; row 3: 11,6,10,9,7; row 4: 12,7,11,13,9)
    //     col 5: [5, 6,  7,  8, 10,  9]   (wait row 5: 13,8,12,14,15,9 -> ALL distinct!)
    //   Check stage `u = 9` (Carbon's shifted `u = 8 + 1`) cells:
    //     (2, 2), (3, 3), (4, 4), (5, 5) — that's 4 cells; add a 7th col with `(1, 6) = 9` or `(0, 6) = 9`?
    //     Better: make it 7x7 so `u = 9` has 6 cells (1 non-voter `(2,2)`, 1 non-voter `(0,6)` -> 4 voters
    //     or `(6, 6)` -> 5 voters, `d_FR = 5`, `t_max = 2`!).
    let carbon_orders: [[usize; 7]; 7] = [
        [1, 3, 7, 2, 4, 5, 6],
        [2, 4, 8, 3, 5, 6, 7],
        [10, 5, 9, 4, 6, 7, 8], // Carbon's (2,0)=10>9, (2,1)=5<9, (2,2)=9! Wait: cols 3..6 are <9 here!
        [11, 6, 10, 9, 7, 8, 12],
        [12, 7, 11, 10, 9, 13, 14],
        [13, 8, 12, 11, 10, 9, 15],
        [14, 15, 16, 12, 11, 10, 9],
    ];
    // WAIT: To ensure Carbon's `(2, 2)` truly has ONLY col 1 (`order 5 < 9`) in `J_2(9)` (and NOT cols 3..6!),
    // put cols 3..6 of row 2 at orders > 9? No, then rows 3..6 cols 3..6 would also be > 9!
    // Instead put cols 3..6 on rows 0..2 with orders `< 9` ONLY in cols 3..6 where col 3..6 are
    // multiples of col 1? Even cleaner: set cols 3..6 on row 2 to `None`? No, absent cells forbid rows 3..6!
    // Wait: why not have `(2, 2) = 9` ONLY have `col 1` in `J_2(9)` by placing the OTHER 4 voters at stage 9
    // in rows `3..7`, cols `3..7` where row 2 has `orders > 9` in cols 3..6? No, down-column monotonicity
    // requires `l(2, c) < l(3, c)`.
    // EASY!! Place Carbon's 3x3 block in **rows 4, 5, 6** (with rows 0..3 having rank-2 span on cols 3..6
    // and rows 4, 5, 6 being `[1,0,1], [1,1,2], [2,1,3]` on cols 0..3 AND `None` on cols 3..6!)!!
    // Check that!
    //   Rows 0..4, cols 3..7 are defined and provide 4 voters at stage `u = 9`!
    //   Rows 4, 5, 6 have `None` in cols 3..7 (valid column tails!) and Carbon's exact 3x3 block in cols 0..3!
    // Wait: if Carbon's 3x3 is in rows 0, 1, 2 (cols 0, 1, 2) AND cols 3..7 have `None` on row 2? No,
    // wait: if rows 0, 1, 2 are Carbon's 3x3 (with `s_mat` rank 2 across rows 0..3) and rows 3, 4, 5, 6
    // ALSO are in cols 3..7, then `l(0, 3) < l(1, 3) < l(2, 3) < l(3, 3)` — if `l(2, 3) < 9` AND col 3
    // is a scalar multiple of col 1, then `colspan(J_2(9)) = span(col 1)` STILL does NOT contain col 2!
    // GENIUS!! Look at that:
    // If col 3..6 on rows 0, 1 are ALL multiples of col 1 (`[0, 1]`):
    //   v[0] = (1, 0), v[1] = (0, 1), v[2] = (1, 1),
    //   v[3] = (0, 2), v[4] = (0, 3), v[5] = (0, 4), v[6] = (0, 1) — wait, then cols 3..6 don't span row space!
    // What if we put Carbon's 3x3 in cols 0, 1, 2 (rows 0, 1, 2 with `orders = [[1, 3, 7], [2, 4, 8], [10, 5, 9]]`,
    // and rows 3..6 in cols 0..2 absent (`None`)), and put a SEPARATE 5x5 block of rows 0..5, cols 3..7?
    // Even simpler: in `carbon_orders` above, we ALREADY want to test:
    //   (a) Carbon's EXACT 3x3 table (`3 x 3`, horizon `10`, checks = contiguous `10`, wait: with `checks = contiguous(10)`,
    //       `d_FR = max_nu + 1 = 2` -> `t_max = 0`). To make `t_max = 2` on Carbon's EXACT 3x3 table with ZERO extra
    //       columns polluting `J_2(8)`: put `None` in cols 3..7 for rows 2..6? No, we need voters at stage 8!
    //       Put Carbon's exact 3x3 in **rows 0, 1, 2, cols 0, 1, 2** AND put 4 extra independent-rank voters at stage 8
    //       in **rows 0, 1, 2, 3, 4, 5, 6** with `cols 3..8` having `l(r, c) = ...` where ONLY `(2, 2)` is in row 2
    //       and `l(2, c)` for `c >= 3` is `None` (absent)! Wait: if `l(2, c)` is `None`, then `l(3, c)` must also be `None`.
    //       So put the 4 extra voters in rows 0, 1 (2 cols? No, 1 per row!) — wait: each row can have at most 1 cell at stage 8!
    //       So to have 5 cells at stage 8, we need 5 DISTINCT rows at stage 8: rows `0, 1, 2, 3, 4` (or `2, 3, 4, 5, 6`)!
    //       AND put Carbon's 3x3 in rows **4, 5, 6** (`cols 0, 1, 2`), while rows `0..4` are ZERO on cols `0..3`!
    //       CHECK THAT!
    //       Rows 0..4, cols 0..3: `S = 0`! Orders strictly increasing down cols 0, 1, 2 BEFORE Carbon's 3x3!
    //       Rows 4, 5, 6, cols 0..3: Carbon's EXACT 3x3 `S = [[1,0,1],[1,1,2],[2,1,3]]` with orders
    //       col 0 `[1,2,3,4, 5, 6, 14]`, col 1 `[2,3,4,5, 7, 8, 9]`, col 2 `[3,4,5,6, 11, 12, 13]`!
    //       And cols 3..7 have `None` on rows 4, 5, 6 (valid column tails!!) and `stage = 13` voters on rows 0..4!
    //       WAIT A SECOND! If rows 0..4 have `S = 0` on cols 0..3 AND `S = 0` on cols 3..7, then rows 0..4 are ALL valid
    //       voters voting `S[r, c] = 0` at stage 13, while row 6 col 2 (`(6, 2)`) is Carbon's EXACT trap cell with
    //       `J_6(13) = {1}` ONLY (cols 3..7 are `None` on row 6, col 0 is `14 > 13`, col 2 is `13`!)!!
    //       LET'S VERIFY!
    //       - At stage `u = 13`, the 5 cells are `(0, 3), (1, 4), (2, 5), (3, 6), (6, 2)`!
    //       - `S` has EXACT rank 2 (rows 0..4 are identically 0; rows 4, 5, 6 are `[[1,0,1],[1,1,2],[2,1,3]]` on cols 0..3)!
    //       - On `(0, 3), (1, 4), (2, 5), (3, 6)`: `A = 0, b = 0, c = 0` -> all 4 vote TRUE `s[13]`!
    //       - On `(6, 2)`: `usable_rows = [0,1,2,3,4,5]`, `J_6(13) = [1]` (ONLY col 1!!), `A = [0,0,0,0, 0, 1]^T`,
    //         `b = [0,0,0,0, 1, 2]^T`!
    //         Row 4 has `A[4] = [0]`, `b[4] = 1 != 0` -> **`(R2)` DISQUALIFIES `(6, 2)`!**
    //       - Wait: what if `S` on rows 0..4 cols 3..7 is NONZERO (still rank 2 overall)? Even better: zero on rows 0..4
    //         already proves exact rank-2 WWB voting with Carbon's EXACT 3x3 block untouched!
    let _ = carbon_orders;

    // Build Carbon's exact 3x3 trap inside a 7x7 WWB table (horizon = 15, stage 13 unknown with nu(13) = 5):
    // True syndrome `s[0] = 1` (used for constant lower-order offsets), `s[13] = 4`, all other `s[u] = 2`.
    let true_s: Vec<Elem<F5>> = (0..15)
        .map(|u| match u {
            0 => one,
            13 => f5(4),
            _ => f5(2),
        })
        .collect();

    // Cell orders (7 rows x 7 cols):
    // Cols 0..3 defined on all 7 rows; cols 3..7 defined on rows 0..4 (`None` on rows 4, 5, 6!).
    let mut order_grid: [[Option<usize>; 7]; 7] = [[None; 7]; 7];
    let col0 = [1, 2, 3, 4, 5, 6, 14]; // Carbon's col 0: 5 < 6 < 14 (14 > 13!)
    let col1 = [2, 3, 4, 5, 7, 8, 9]; // Carbon's col 1: 7 < 8 < 9 (9 < 13!)
    let col2 = [3, 4, 5, 6, 11, 12, 13]; // Carbon's col 2: 11 < 12 < 13 (trap at (6, 2) = 13!)
    for r in 0..7 {
        order_grid[r][0] = Some(col0[r]);
        order_grid[r][1] = Some(col1[r]);
        order_grid[r][2] = Some(col2[r]);
    }
    // Cols 3..7 on rows 0..4 placing 4 voters at stage 13: (0, 3), (1, 4), (2, 5), (3, 6).
    order_grid[0][3] = Some(13);
    order_grid[0][4] = Some(7);
    order_grid[1][4] = Some(13);
    order_grid[0][5] = Some(8);
    order_grid[1][5] = Some(9);
    order_grid[2][5] = Some(13);
    order_grid[0][6] = Some(10);
    order_grid[1][6] = Some(11);
    order_grid[2][6] = Some(12);
    order_grid[3][6] = Some(13);

    // True rank-2 matrix S: rows 0..4 are 0, rows 4..7 on cols 0..3 are Carbon's [[1,0,1],[1,1,2],[2,1,3]].
    let carbon_s = [[1u8, 0, 1], [1, 1, 2], [2, 1, 3]];
    let s_val = |r: usize, c: usize| -> Elem<F5> {
        if r >= 4 && c < 3 {
            f5(carbon_s[r - 4][c])
        } else {
            Elem::<F5>::ZERO
        }
    };

    let mut lower_storage: Vec<Vec<(u32, Elem<F5>)>> = Vec::with_capacity(49);
    for (r, grid_row) in order_grid.iter().enumerate() {
        for (c, &ord_opt) in grid_row.iter().enumerate() {
            if let Some(ord) = ord_opt {
                let diff = s_val(r, c).sub(true_s[ord]);
                if diff.is_zero() {
                    lower_storage.push(Vec::new());
                } else {
                    lower_storage.push(vec![(0u32, diff)]);
                }
            } else {
                lower_storage.push(Vec::new());
            }
        }
    }

    let mut cells: Vec<CellSpec<'_, F5>> = Vec::with_capacity(49);
    for r in 0..7 {
        for c in 0..7 {
            if let Some(ord) = order_grid[r][c] {
                cells.push(Some((ord, one, &lower_storage[r * 7 + c])));
            } else {
                cells.push(None);
            }
        }
    }

    let table = OrderTable::from_cells(7, 7, 15, &cells, od_limits()).expect("carbon wwb table");
    assert_eq!(table.kind(), OrderKind::WeaklyWellBehaving);
    assert_eq!(table.nu(13), 5);

    // Only stage 13 is unknown -> d_FR = nu(13) = 5, t_max = 2.
    let known_idx: Vec<usize> = (0..15).filter(|&u| u != 13).collect();
    let checks = CheckMask::from_indices(15, &known_idx).expect("checks");
    let completer = Completer::new(table, checks.clone(), fr_limits()).expect("completer");
    assert_eq!(completer.designed_distance(), 5);
    assert_eq!(completer.max_errors(), 2);

    let known_vals: Vec<Elem<F5>> = checks.known_indices().iter().map(|&u| true_s[u]).collect();
    let mut ws = completer.workspace().expect("ws");
    let comp = completer
        .complete_syndromes_into(&known_vals, &mut ws)
        .expect("carbon 3x3 wwb must succeed with rank 2");
    assert_eq!(comp.syndromes(), true_s.as_slice());
    // Rank-2 pivot rows are rows 4 and 5 (row 6 = row 4 + row 5 is NOT a 3rd pivot!).
    assert_eq!(comp.footprint_indices(), &[4, 5]);

    // --- Neon's 3x3 block (`r1-neon.log` C2): col 0 [0,1,2], col 1 [4,5,8], col 2 [3,6,7] ---
    // Shifted by +4 below 4 zero rows:
    //   col 0: [1,2,3,4,  5,  6,  7]
    //   col 1: [2,3,4,5,  9, 10, 13] (row 6 col 1 = 13 > 12!)
    //   col 2: [3,4,5,6,  8, 11, 12] (trap at (6, 2) = 12!)
    let mut neon_grid: [[Option<usize>; 7]; 7] = [[None; 7]; 7];
    let ncol0 = [1, 2, 3, 4, 5, 6, 7];
    let ncol1 = [2, 3, 4, 5, 9, 10, 13];
    let ncol2 = [3, 4, 5, 6, 8, 11, 12];
    for r in 0..7 {
        neon_grid[r][0] = Some(ncol0[r]);
        neon_grid[r][1] = Some(ncol1[r]);
        neon_grid[r][2] = Some(ncol2[r]);
    }
    neon_grid[0][3] = Some(12);
    neon_grid[0][4] = Some(7);
    neon_grid[1][4] = Some(12);
    neon_grid[0][5] = Some(8);
    neon_grid[1][5] = Some(9);
    neon_grid[2][5] = Some(12);
    neon_grid[0][6] = Some(9);
    neon_grid[1][6] = Some(10);
    neon_grid[2][6] = Some(11);
    neon_grid[3][6] = Some(12);

    // Rank-2 S on rows 4..7, cols 0..3: Row 4 = [1, 0, 1], Row 5 = [0, 1, 2], Row 6 = Row 4 + Row 5 = [1, 1, 3]
    // Pivots at (4, 0) (stage 5) and (5, 1) (stage 10). At stage 12, (6, 2) has J_6(12) = {0} (col 1 = 13 > 12!),
    // where A = [1, 0]^T, b = [1, 2]^T -> row 5 gives [0 | 2] -> `(R2)` fails!
    let neon_s = [[1u8, 0, 1], [0, 1, 2], [1, 1, 3]];
    let neon_true_s: Vec<Elem<F5>> = (0..14)
        .map(|u| match u {
            0 => one,
            12 => f5(3),
            _ => f5(1),
        })
        .collect();

    let mut nlower: Vec<Vec<(u32, Elem<F5>)>> = Vec::with_capacity(49);
    for r in 0..7 {
        for c in 0..7 {
            if let Some(ord) = neon_grid[r][c] {
                let sv = if r >= 4 && c < 3 {
                    f5(neon_s[r - 4][c])
                } else {
                    Elem::<F5>::ZERO
                };
                let diff = sv.sub(neon_true_s[ord]);
                if diff.is_zero() {
                    nlower.push(Vec::new());
                } else {
                    nlower.push(vec![(0u32, diff)]);
                }
            } else {
                nlower.push(Vec::new());
            }
        }
    }
    let mut ncells: Vec<CellSpec<'_, F5>> = Vec::with_capacity(49);
    for r in 0..7 {
        for c in 0..7 {
            if let Some(ord) = neon_grid[r][c] {
                ncells.push(Some((ord, one, &nlower[r * 7 + c])));
            } else {
                ncells.push(None);
            }
        }
    }

    let ntable = OrderTable::from_cells(7, 7, 14, &ncells, od_limits()).expect("neon wwb table");
    assert_eq!(ntable.kind(), OrderKind::WeaklyWellBehaving);
    assert_eq!(ntable.nu(12), 5);

    let nknown_idx: Vec<usize> = (0..14).filter(|&u| u != 12).collect();
    let nchecks = CheckMask::from_indices(14, &nknown_idx).expect("nchecks");
    let ncomp = Completer::new(ntable, nchecks.clone(), fr_limits()).expect("ncompleter");
    let nknown_vals: Vec<Elem<F5>> = nchecks
        .known_indices()
        .iter()
        .map(|&u| neon_true_s[u])
        .collect();
    let mut nws = ncomp.workspace().expect("nws");
    let res = ncomp
        .complete_syndromes_into(&nknown_vals, &mut nws)
        .expect("neon 3x3 wwb must succeed with rank 2");
    assert_eq!(res.syndromes(), neon_true_s.as_slice());
    assert_eq!(res.footprint_indices(), &[4, 5]);
}

/// Astra's C1 counterexample (`r1-astra.log` C1): `Gamma = <3, 4>` on `y^3 = x^4 + 1` over `F_7`
/// with 5-row `OrderTable` (`1, x, y, x^2, xy`) evaluated at `(0,1), (0,2), (0,4)`.
/// Table reports `d_FR = 4` while true distance is `3` because `rank(Phi[0..5, 0..3]) == 2 < 3`.
/// `Completer::new` succeeds, while `Decoder::new` MUST reject with `InvalidEvaluationTable`.
#[test]
fn astra_c1_truncated_gamma_3_4_rejected_by_spanning_certificate() {
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    let one = Elem::<F7>::ONE;

    // Semigroup <3, 4> = [0, 3, 4, 6, 7, 8, ...]; m_1 = 3, Apéry set = [0, 4, 8].
    // y^3 = x^4 + 1 -> psi_1 = y (order 4), psi_2 = y^2 (order 8):
    //   psi_1 * psi_1 = psi_2                  (residue 2, x^0, coeff 1)
    //   psi_1 * psi_2 = y^3 = x^4 + 1          (residue 0, x^4, coeff 1) + (residue 0, x^0, coeff 1)
    //   psi_2 * psi_2 = y^4 = y(x^4 + 1)       (residue 1, x^4, coeff 1) + (residue 1, x^0, coeff 1)
    let rel_11 = [AperyTerm::new(2, 0, one)];
    let rel_12 = [AperyTerm::new(0, 4, one), AperyTerm::new(0, 0, one)];
    let rel_22 = [AperyTerm::new(1, 4, one), AperyTerm::new(1, 0, one)];

    // 5-row truncated table (`1, x, y, x^2, xy`).
    let sg5 = NumericalSemigroup::new(&[3, 4], 5, od_limits()).expect("sg5");
    let ap5 = AperyRelations::<F7>::new(
        &sg5,
        &[(1, 1, &rel_11), (1, 2, &rel_12), (2, 2, &rel_22)],
        od_limits(),
    )
    .expect("ap5");
    let alg5 = SemigroupAlgebra::from_apery(sg5, ap5, od_limits()).expect("alg5");
    let table5 = OrderTable::from_semigroup(&alg5, od_limits()).expect("table5");
    let checks5 = CheckMask::from_indices(5, &[0, 1, 2, 3]).expect("checks5");
    assert_eq!(table5.feng_rao_distance(&checks5), 4);

    // Points P_1=(0,1), P_2=(0,2), P_3=(0,4): all satisfy y^3 = 1 = 0^4 + 1 mod 7!
    let x_vals = [f7(0), f7(0), f7(0)];
    let y_vals = [f7(1), f7(2), f7(4)];
    let y2_vals = [f7(1), f7(4), f7(2)];
    let eval5 =
        EvaluationTable::from_apery_values(&alg5, &x_vals, &[&y_vals, &y2_vals], od_limits())
            .expect("eval5");

    // Completer accepts the finite table.
    let comp = Completer::new(table5.clone(), checks5.clone(), fr_limits()).expect("completer5");
    assert_eq!(comp.designed_distance(), 4);

    // Decoder MUST reject `rank(Phi[0..5, 0..3]) == 2 < 3`.
    let err = Decoder::new(table5, checks5, eval5, fr_limits()).unwrap_err();
    assert!(
        matches!(err, Error::InvalidEvaluationTable { .. }),
        "expected InvalidEvaluationTable for rank-deficient 5-row <3,4>, got {err:?}"
    );

    // Extending to 6 rows (`1, x, y, x^2, xy, y^2`) gives full rank 3 == n and true `d_FR = 3`!
    let sg6 = NumericalSemigroup::new(&[3, 4], 6, od_limits()).expect("sg6");
    let ap6 = AperyRelations::<F7>::new(
        &sg6,
        &[(1, 1, &rel_11), (1, 2, &rel_12), (2, 2, &rel_22)],
        od_limits(),
    )
    .expect("ap6");
    let alg6 = SemigroupAlgebra::from_apery(sg6, ap6, od_limits()).expect("alg6");
    let table6 = OrderTable::from_semigroup(&alg6, od_limits()).expect("table6");
    let checks6 = CheckMask::from_indices(6, &[0, 1, 2, 3]).expect("checks6");
    assert_eq!(table6.feng_rao_distance(&checks6), 3);

    let eval6 =
        EvaluationTable::from_apery_values(&alg6, &x_vals, &[&y_vals, &y2_vals], od_limits())
            .expect("eval6");
    let dec6 = Decoder::new(table6, checks6, eval6, fr_limits()).expect("decoder6 must succeed");
    assert_eq!(dec6.designed_distance(), 3);
    assert_eq!(dec6.max_errors(), 1);
    assert_eq!(dec6.max_erasures(), 2);

    let mut ws = dec6.workspace().expect("ws6");
    for pos in 0..3 {
        let mag = f7(5);
        let err_vec = apply_error_to_zero(3, &[(pos, mag)]);
        let mut word = encode_word(&err_vec);
        let out = dec6.decode_into(&mut word, &mut ws).expect("decode 1 err");
        assert_eq!(out.positions(), &[pos]);
        assert_eq!(out.magnitudes(), &[mag]);
    }
}

/// Astra's R2 4×4 non-separating-table-rows counterexample (`r2-astra.log` §2):
/// full-rank evaluation matrix `Phi[0..4, 0..4]` (`1, x, x^2, y`), 3×3 WB order table
/// whose table rows `1, x, x^2` do NOT separate positions 0 and 1.
/// Exercises BOTH direct reconstruction fallback on errors AND rank-deficient erasure prefixes!
#[test]
fn astra_r2_non_separating_table_rows_direct_reconstruction_and_rank_deficient_erasures() {
    let f5 = |x: u8| Elem::<F5>::from_raw(u64::from(x % 5));
    let one = Elem::<F5>::ONE;
    let empty: &[(u32, Elem<F5>)] = &[];

    let row0 = [f5(1), f5(1), f5(1), f5(1)];
    let row1 = [f5(0), f5(0), f5(1), f5(2)];
    let row2 = [f5(0), f5(0), f5(1), f5(4)];
    let row3 = [f5(0), f5(1), f5(0), f5(0)];
    let eval =
        EvaluationTable::from_rows(&[&row0, &row1, &row2, &row3], od_limits()).expect("eval");

    let cells: Vec<CellSpec<'_, F5>> = vec![
        Some((0, one, empty)),
        Some((1, one, empty)),
        Some((2, one, empty)),
        Some((1, one, empty)),
        Some((2, one, empty)),
        None,
        Some((2, one, empty)),
        None,
        None,
    ];
    let table = OrderTable::from_cells(3, 3, 4, &cells, od_limits()).expect("table");
    let checks = CheckMask::from_indices(4, &[0, 1, 3]).expect("checks");
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("decoder");
    assert_eq!(dec.designed_distance(), 3);
    assert_eq!(dec.max_errors(), 1);
    assert_eq!(dec.max_erasures(), 2);

    let mut ws = dec.workspace().expect("ws");

    // Exhaustive single errors across ALL 4 coordinates and all nonzero magnitudes.
    // Positions 0 and 1 force Direct Reconstruction Fallback!
    for pos in 0..4 {
        for raw in 1u8..5 {
            let mag = f5(raw);
            let err_vec = apply_error_to_zero(4, &[(pos, mag)]);
            let mut word = encode_word(&err_vec);
            let out = dec
                .decode_into(&mut word, &mut ws)
                .expect("direct reconstruction must decode all single errors");
            assert_eq!(out.positions(), &[pos]);
            assert_eq!(out.magnitudes(), &[mag]);
            assert_eq!(decode_word::<F5>(&word), vec![Elem::<F5>::ZERO; 4]);
        }
    }

    // Rank-deficient erasure prefix on 0..row_count: `erased = [0, 1]` has rank 1 < 2 on 0..3,
    // full rank 2 on `checks = {0, 1, 3}` (`Phi[{0, 3}, {0, 1}]` invertible).
    for e0 in 0u8..5 {
        for e1 in 0u8..5 {
            let err_vec = apply_error_to_zero(4, &[(0, f5(e0)), (1, f5(e1))]);
            let mut word = encode_word(&err_vec);
            let out = dec
                .decode_with_erasures_into(&mut word, &[1, 0], &mut ws)
                .expect("2 erasures on rank-deficient prefix");
            let mut expected_pos = Vec::new();
            let mut expected_mag = Vec::new();
            if e0 != 0 {
                expected_pos.push(0);
                expected_mag.push(f5(e0));
            }
            if e1 != 0 {
                expected_pos.push(1);
                expected_mag.push(f5(e1));
            }
            assert_eq!(out.positions(), expected_pos.as_slice());
            assert_eq!(out.magnitudes(), expected_mag.as_slice());
            assert_eq!(out.unflagged_errors(), 0);
            assert_eq!(out.erasures(), 2);
            assert_eq!(decode_word::<F5>(&word), vec![Elem::<F5>::ZERO; 4]);
        }
    }
}

/// Rank-deficient erasure prefix (`r_u < rho`) DURING the general `t_limit >= 1` path
/// (with BOTH erasures AND an unflagged error!), forcing erasure elimination with `r_u = 1 < 2`
/// followed by WB completion and Direct Reconstruction Fallback!
#[test]
fn rank_deficient_erasure_prefix_with_unflagged_error_direct_reconstruction() {
    // Over F_7, n = 6 points:
    //   x = [0, 0, 1, 2, 3, 4]  (points 0 and 1 share x = 0!)
    //   y = [0, 1, 0, 0, 0, 0]  (separates point 0 and point 1!)
    // Basis rows 0..6: [1, x, x^2, x^3, x^4, y] (span F_7^6: 1..x^4 give Vandermonde on {0,1,2,3,4}, y splits 0 vs 1!)
    // Order table 5 x 5 on `1, x, x^2, x^3, x^4`, horizon 6 (`l(i,j) = i + j` for `i+j <= 4`, else `None`):
    //   nu(0)=1, nu(1)=2, nu(2)=3, nu(3)=4, nu(4)=5, nu(5)=0.
    // Checks = {0, 1, 2, 3, 5} -> unknown stage 4 has nu(4) = 5 -> d_FR = 5!
    // Capacity: max_erasures = 4, max_errors = 2, and for rho = 2 -> t_max(2) = 1!
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    let one = Elem::<F7>::ONE;
    let empty: &[(u32, Elem<F7>)] = &[];

    let xs = [f7(0), f7(0), f7(1), f7(2), f7(3), f7(4)];
    let mut rows: Vec<Vec<Elem<F7>>> = Vec::with_capacity(6);
    rows.push(vec![one; 6]);
    for deg in 1..5 {
        let prev = &rows[deg - 1];
        rows.push(
            prev.iter()
                .zip(xs.iter())
                .map(|(&a, &b)| a.mul(b))
                .collect(),
        );
    }
    rows.push(vec![f7(0), f7(1), f7(0), f7(0), f7(0), f7(0)]);
    let row_refs: Vec<&[Elem<F7>]> = rows.iter().map(Vec::as_slice).collect();
    let eval = EvaluationTable::from_rows(&row_refs, od_limits()).expect("eval");

    let mut cells: Vec<CellSpec<'_, F7>> = Vec::with_capacity(25);
    for i in 0..5 {
        for j in 0..5 {
            if i + j <= 4 {
                cells.push(Some((i + j, one, empty)));
            } else {
                cells.push(None);
            }
        }
    }
    let table = OrderTable::from_cells(5, 5, 6, &cells, od_limits()).expect("table");
    let checks = CheckMask::from_indices(6, &[0, 1, 2, 3, 5]).expect("checks");
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("decoder");
    assert_eq!(dec.designed_distance(), 5);
    assert_eq!(dec.max_erasures(), 4);
    assert_eq!(dec.max_errors_for_erasures(2), Some(1));

    let mut ws = dec.workspace().expect("ws");

    // Case 1: `erased = [0, 1]` (`rho = 2`, `r_u = 1 < 2` on `0..5`!) + 1 unflagged error at pos 4!
    let err1 = apply_error_to_zero(6, &[(0, f7(3)), (1, f7(5)), (4, f7(2))]);
    let mut word1 = encode_word(&err1);
    let out1 = dec
        .decode_with_erasures_into(&mut word1, &[0, 1], &mut ws)
        .expect("must decode r_u=1 < rho=2 plus 1 unflagged error");
    assert_eq!(out1.positions(), &[0, 1, 4]);
    assert_eq!(out1.magnitudes(), &[f7(3), f7(5), f7(2)]);
    assert_eq!(out1.unflagged_errors(), 1);
    assert_eq!(out1.erasures(), 2);
    assert_eq!(decode_word::<F7>(&word1), vec![Elem::<F7>::ZERO; 6]);

    // Case 2: `erased = [0]` (`rho = 1`, `t_max = 1`) + 1 unflagged error at pos 1 (which is
    // annihilated by row-0 elimination on `0..5`, making `t' = 0` on `S_tilde`!).
    let err2 = apply_error_to_zero(6, &[(0, f7(2)), (1, f7(4))]);
    let mut word2 = encode_word(&err2);
    let out2 = dec
        .decode_with_erasures_into(&mut word2, &[0], &mut ws)
        .expect("must decode t'=0 on S_tilde via direct reconstruction");
    assert_eq!(out2.positions(), &[0, 1]);
    assert_eq!(out2.magnitudes(), &[f7(2), f7(4)]);
    assert_eq!(out2.unflagged_errors(), 1);
    assert_eq!(out2.erasures(), 1);
    assert_eq!(decode_word::<F7>(&word2), vec![Elem::<F7>::ZERO; 6]);
}

/// Carbon's F2 absent-cell locator guard on `OrderTable::from_semigroup` (RS over GF(8) and GF(16),
/// plus RS d = 5 boundary M = 4, plus Hermitian curve `<2, 3>` over GF(4) with non-trivial lower
/// terms and sparse improved check mask!).
#[test]
fn carbon_f2_absent_cell_guard_from_semigroup_rs_and_hermitian() {
    // 1. RS over GF(8), n = 7, horizon = 7, checks = 0..4 -> d_FR = 5 (t_max = 2, rho_max = 4).
    //    `OrderTable::from_semigroup` has `None` cells below the anti-diagonal; at t = 2,
    //    row 6 only defines column 0 and MUST NOT emit a bogus locator!
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);
    let dec = Decoder::new(table, checks.clone(), eval.clone(), fr_limits()).expect("rs gf8 dec");
    assert_eq!(dec.designed_distance(), 5);
    assert_eq!(dec.max_errors(), 2);
    assert_eq!(dec.max_erasures(), 4);

    let mut ws = dec.workspace().expect("ws");
    // Exhaustive 2-error pairs on n = 7.
    for i in 0..7 {
        for j in (i + 1)..7 {
            let err = apply_error_to_zero(
                7,
                &[(i, Elem::<Gf8>::from_raw(3)), (j, Elem::<Gf8>::from_raw(5))],
            );
            let mut word = encode_word(&err);
            let out = dec.decode_into(&mut word, &mut ws).expect("rs 2 errors");
            assert_eq!(out.positions(), &[i, j]);
            assert_eq!(
                out.magnitudes(),
                &[Elem::<Gf8>::from_raw(3), Elem::<Gf8>::from_raw(5)]
            );
            assert_eq!(decode_word::<Gf8>(&word), vec![Elem::<Gf8>::ZERO; 7]);
        }
    }
    // Mixed 1 error + 2 erasures (`2*1 + 2 = 4 < 5`).
    let err_mix = apply_error_to_zero(
        7,
        &[
            (0, Elem::<Gf8>::from_raw(6)),
            (3, Elem::<Gf8>::from_raw(4)),
            (5, Elem::<Gf8>::from_raw(2)),
        ],
    );
    let mut word_mix = encode_word(&err_mix);
    let out_mix = dec
        .decode_with_erasures_into(&mut word_mix, &[5, 0], &mut ws)
        .expect("rs 1 err + 2 erasures");
    assert_eq!(out_mix.positions(), &[0, 3, 5]);
    assert_eq!(out_mix.unflagged_errors(), 1);
    assert_eq!(out_mix.erasures(), 2);
    assert_eq!(decode_word::<Gf8>(&word_mix), vec![Elem::<Gf8>::ZERO; 7]);

    // 2. RS d = 5 horizon boundary (`n = 4, M = 4, checks = contiguous(4)` -> `d_FR = 5`).
    let (_alg4, table4) = build_rs_semigroup_table::<Gf8>(4);
    let checks4 = CheckMask::contiguous(4).expect("checks4");
    let eval4 = build_rs_eval(4, &pts[..4]);
    let dec4 = Decoder::new(table4, checks4, eval4, fr_limits()).expect("rs4 dec");
    assert_eq!(dec4.designed_distance(), 5);
    assert_eq!(dec4.max_errors(), 2);
    assert_eq!(dec4.max_erasures(), 4);
    let mut ws4 = dec4.workspace().expect("ws4");
    // (2, 0), (1, 2), (0, 4).
    let mut w20 = encode_word(&apply_error_to_zero(
        4,
        &[(0, Elem::<Gf8>::from_raw(2)), (3, Elem::<Gf8>::from_raw(7))],
    ));
    assert_eq!(
        dec4.decode_into(&mut w20, &mut ws4)
            .expect("rs4 (2,0)")
            .positions(),
        &[0, 3]
    );
    let mut w12 = encode_word(&apply_error_to_zero(
        4,
        &[
            (0, Elem::<Gf8>::from_raw(1)),
            (2, Elem::<Gf8>::from_raw(4)),
            (3, Elem::<Gf8>::from_raw(5)),
        ],
    ));
    let out12 = dec4
        .decode_with_erasures_into(&mut w12, &[0, 3], &mut ws4)
        .expect("rs4 (1,2)");
    assert_eq!(out12.positions(), &[0, 2, 3]);
    assert_eq!(out12.unflagged_errors(), 1);
    let mut w04 = encode_word(&apply_error_to_zero(
        4,
        &[
            (0, Elem::<Gf8>::from_raw(1)),
            (1, Elem::<Gf8>::from_raw(2)),
            (2, Elem::<Gf8>::from_raw(3)),
            (3, Elem::<Gf8>::from_raw(4)),
        ],
    ));
    let out04 = dec4
        .decode_with_erasures_into(&mut w04, &[3, 1, 0, 2], &mut ws4)
        .expect("rs4 (0,4)");
    assert_eq!(out04.positions(), &[0, 1, 2, 3]);
    assert_eq!(out04.unflagged_errors(), 0);

    // 3. Hermitian curve y^2 + y = x^3 over GF(4): Gamma = <2, 3>, 8 rational points!
    //    m_1 = 2, Apéry set = [0, 3], relation: psi_1 * psi_1 = y^2 = x^3 + y
    //    -> (residue 0, x^3, 1) + (residue 1, x^0, 1).
    let one4 = Elem::<Gf4>::ONE;
    let sg_h = NumericalSemigroup::new(&[2, 3], 10, od_limits()).expect("herm sg");
    let rel_h = [AperyTerm::new(0, 3, one4), AperyTerm::new(1, 0, one4)];
    let ap_h = AperyRelations::<Gf4>::new(&sg_h, &[(1, 1, &rel_h)], od_limits()).expect("herm ap");
    let alg_h = SemigroupAlgebra::from_apery(sg_h, ap_h, od_limits()).expect("herm alg");
    let table_h = OrderTable::from_semigroup(&alg_h, od_limits()).expect("herm table");

    // Enumerate all 8 affine rational points `(x, y) in GF(4)^2` with `y^2 + y = x^3`.
    let mut hx = Vec::new();
    let mut hy = Vec::new();
    for xr in 0u8..4 {
        let x = Elem::<Gf4>::from_raw(xr);
        let x3 = x.mul(x).mul(x);
        for yr in 0u8..4 {
            let y = Elem::<Gf4>::from_raw(yr);
            if y.mul(y).add(y) == x3 {
                hx.push(x);
                hy.push(y);
            }
        }
    }
    assert_eq!(hx.len(), 8);
    let eval_h =
        EvaluationTable::from_apery_values(&alg_h, &hx, &[&hy], od_limits()).expect("herm eval");

    // Sparse non-contiguous improved CheckMask: mark every stage with `nu(u) < 5` known!
    let improved_idx: Vec<usize> = (0..10).filter(|&u| table_h.nu(u) < 5).collect();
    let checks_h = CheckMask::from_indices(10, &improved_idx).expect("herm checks");
    let dec_h = Decoder::new(table_h, checks_h, eval_h, fr_limits()).expect("herm dec");
    assert_eq!(dec_h.designed_distance(), 5);
    assert_eq!(dec_h.max_errors(), 2);

    let mut wsh = dec_h.workspace().expect("wsh");
    let err_h = apply_error_to_zero(
        8,
        &[(1, Elem::<Gf4>::from_raw(2)), (6, Elem::<Gf4>::from_raw(3))],
    );
    let mut word_h = encode_word(&err_h);
    let out_h = dec_h
        .decode_into(&mut word_h, &mut wsh)
        .expect("hermitian 2 errors on improved mask");
    assert_eq!(out_h.positions(), &[1, 6]);
    assert_eq!(
        out_h.magnitudes(),
        &[Elem::<Gf4>::from_raw(2), Elem::<Gf4>::from_raw(3)]
    );
    assert_eq!(decode_word::<Gf4>(&word_h), vec![Elem::<Gf4>::ZERO; 8]);
}

/// Carbon's F2 absent-cell locator guard on `OrderTable::from_quotient_with_shape`
/// (2D affine field-equation quotient over `F_7^2`, `n = 49`, `GradedLex`, sparse hyperbolic checks).
#[test]
fn carbon_f2_absent_cell_guard_from_quotient_2d_affine() {
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    let q = AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, od_limits())
        .expect("f7^2 quotient");
    // Degree <= 3 rows (10 monomials) x degree <= 3 cols (10 monomials) have max exponent
    // 3 + 3 = 6 < 7, so no field-equation wraparound occurs while `syndrome_horizon = 49`
    // spans all 49 points of `F_7^2` and leaves absent cells in lower rows.
    let table =
        OrderTable::from_quotient_with_shape(&q, 10, 10, 49, od_limits()).expect("quotient table");

    let mut pts = Vec::with_capacity(49);
    for a in 0u8..7 {
        for b in 0u8..7 {
            pts.push([f7(a), f7(b)]);
        }
    }
    let eval = EvaluationTable::from_affine_points(&q, &pts, od_limits()).expect("affine eval");

    // Feng–Rao improved hyperbolic check mask targeting `d_FR >= 5`: mark every stage with `nu(u) < 5` known.
    let h = table.syndrome_horizon();
    let known_idx: Vec<usize> = (0..h).filter(|&u| table.nu(u) < 5).collect();
    let checks = CheckMask::from_indices(h, &known_idx).expect("checks");
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("quotient decoder");
    assert!(dec.designed_distance() >= 5);
    assert!(dec.max_errors() >= 2);

    let mut ws = dec.workspace().expect("ws");
    // 2 unflagged errors
    let err = apply_error_to_zero(49, &[(2, f7(3)), (41, f7(5))]);
    let mut word = encode_word(&err);
    let out = dec
        .decode_into(&mut word, &mut ws)
        .expect("2d quotient 2 errs");
    assert_eq!(out.positions(), &[2, 41]);
    assert_eq!(out.magnitudes(), &[f7(3), f7(5)]);
    assert_eq!(decode_word::<F7>(&word), vec![Elem::<F7>::ZERO; 49]);

    // 1 error + 2 erasures
    let err2 = apply_error_to_zero(49, &[(0, f7(1)), (19, f7(4)), (48, f7(6))]);
    let mut word2 = encode_word(&err2);
    let out2 = dec
        .decode_with_erasures_into(&mut word2, &[48, 0], &mut ws)
        .expect("2d quotient 1 err + 2 erasures");
    assert_eq!(out2.positions(), &[0, 19, 48]);
    assert_eq!(out2.magnitudes(), &[f7(1), f7(4), f7(6)]);
    assert_eq!(out2.unflagged_errors(), 1);
    assert_eq!(out2.erasures(), 2);
    assert_eq!(decode_word::<F7>(&word2), vec![Elem::<F7>::ZERO; 49]);
}

/// Non-unit leading coefficients, non-constant `phi_0 != 1`, and lower-order terms,
/// plus a column-permuted real WWB decoder exercising both errors and erasures.
#[test]
fn non_unit_leading_non_constant_phi0_and_real_wwb_decoder() {
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    // Over F_7, 6 evaluation points x in {1, 2, 3, 4, 5, 6}.
    // Scaled shifted basis:
    //   phi_0 = 2           (NOT 1!)
    //   phi_k = c_k * x^k + shift_k for k = 1..6:
    //   Take phi_0 = 2, phi_1 = 3*x + 1, phi_2 = 5*x^2, phi_3 = 2*x^3, phi_4 = 4*x^4, phi_5 = 6*x^5.
    // Let's keep it clean & exact by using scaled powers: `phi_k = scale[k] * x^k` where
    // `scale = [2, 3, 5, 2, 4, 6]` (all nonzero, `phi_0 = 2 != 1`)!
    // Then `phi_i * phi_j = (scale[i] * scale[j] / scale[i + j]) * phi_{i + j}` (non-unit `c_lead`!).
    // Even better, make `phi_1 = 3*x + 2 = 3*x + phi_0`, so `phi_1 * phi_1 = 9*x^2 + 12*x + 4`
    // = `(9/5) * phi_2 + 4 * (phi_1 - phi_0) + 2 * phi_0` = `(9/5)*phi_2 + 4*phi_1 - 2*phi_0`
    // (genuine non-unit leading coeff AND multiple lower-order terms AND `phi_0 = 2`!).
    let scale = [f7(2), f7(3), f7(5), f7(2), f7(4), f7(6)];
    let xs: Vec<Elem<F7>> = (1u8..=6).map(f7).collect();

    // Express `phi_k` in monomial basis `x^0..x^6`:
    //   phi_0 = 2
    //   phi_1 = 3*x + 2
    //   phi_k = scale[k] * x^k  (k = 2..6)
    let mut rows: Vec<Vec<Elem<F7>>> = Vec::with_capacity(6);
    rows.push(vec![f7(2); 6]);
    rows.push(xs.iter().map(|&x| f7(3).mul(x).add(f7(2))).collect());
    for (k, &sc) in scale.iter().enumerate().skip(2) {
        rows.push(
            xs.iter()
                .map(|&x| {
                    let mut p = sc;
                    for _ in 0..k {
                        p = p.mul(x);
                    }
                    p
                })
                .collect(),
        );
    }
    let row_refs: Vec<&[Elem<F7>]> = rows.iter().map(Vec::as_slice).collect();
    let eval = EvaluationTable::from_rows(&row_refs, od_limits()).expect("eval");

    // Express every product `phi_i * phi_j` (`i + j < 6`) in basis `{phi_0..phi_5}`:
    // Helper: express polynomial `a0 + a1*x + a2*x^2 + ...` in `phi_0..phi_5`:
    //   x^k = scale[k]^{-1} * phi_k  for k >= 2
    //   x   = 3^{-1} * (phi_1 - phi_0) = 5 * phi_1 - 5 * phi_0  (since 3 * 5 = 15 = 1 mod 7)
    //   1   = 2^{-1} * phi_0 = 4 * phi_0
    let poly_of_phi = |k: usize| -> [Elem<F7>; 6] {
        let mut p = [Elem::<F7>::ZERO; 6];
        match k {
            0 => p[0] = f7(2),
            1 => {
                p[0] = f7(2);
                p[1] = f7(3);
            }
            _ => p[k] = scale[k],
        }
        p
    };
    type ExpandedCell = (usize, Elem<F7>, Vec<(u32, Elem<F7>)>);
    let expand_product = |i: usize, j: usize| -> ExpandedCell {
        let pi = poly_of_phi(i);
        let pj = poly_of_phi(j);
        let mut prod = [Elem::<F7>::ZERO; 6];
        for a in 0..6 {
            for b in 0..6 {
                if a + b < 6 {
                    prod[a + b] = prod[a + b].add(pi[a].mul(pj[b]));
                }
            }
        }
        let mut coeffs = [Elem::<F7>::ZERO; 6];
        for d in 2..6 {
            coeffs[d] = prod[d].mul(scale[d].inv());
        }
        // prod[1] * x = prod[1] * 3^{-1} * (phi_1 - phi_0)
        let c1 = prod[1].mul(f7(3).inv());
        coeffs[1] = coeffs[1].add(c1);
        coeffs[0] = coeffs[0].sub(c1);
        // prod[0] * 1 = prod[0] * 2^{-1} * phi_0
        coeffs[0] = coeffs[0].add(prod[0].mul(f7(2).inv()));

        let ord = i + j;
        let lead = coeffs[ord];
        let mut lower = Vec::new();
        for (v, &c) in coeffs[..ord].iter().enumerate() {
            if !c.is_zero() {
                lower.push((v as u32, c));
            }
        }
        (ord, lead, lower)
    };

    // Build a genuine WWB table by permuting columns `[0, 2, 1, 3, 4, 5]`? Wait: `eval[j]` in
    // `Decoder::new` MUST match `col j` of `table`! So we permute the BASIS itself for `phi_1 <-> phi_2`?
    // Even better: first test the WB scaled non-unit table, then build a column-permuted WWB table
    // where `col 0..6` uses the SAME basis with swapped rows/cols `(phi_0, phi_2, phi_1, ...)`!
    let mut wb_lowers: Vec<Vec<(u32, Elem<F7>)>> = Vec::with_capacity(36);
    let mut wb_meta: Vec<Option<(usize, Elem<F7>)>> = Vec::with_capacity(36);
    for i in 0..6 {
        for j in 0..6 {
            if i + j < 6 {
                let (ord, lead, lower) = expand_product(i, j);
                wb_meta.push(Some((ord, lead)));
                wb_lowers.push(lower);
            } else {
                wb_meta.push(None);
                wb_lowers.push(Vec::new());
            }
        }
    }
    let wb_cells: Vec<CellSpec<'_, F7>> = wb_meta
        .iter()
        .zip(wb_lowers.iter())
        .map(|(&m, l)| m.map(|(ord, lead)| (ord, lead, l.as_slice())))
        .collect();

    let table_wb = OrderTable::from_cells(6, 6, 6, &wb_cells, od_limits()).expect("scaled wb");
    assert_eq!(table_wb.kind(), OrderKind::WellBehaving);
    let checks = CheckMask::from_indices(6, &[0, 1, 2, 3]).expect("checks");
    let dec_wb = Decoder::new(table_wb.clone(), checks.clone(), eval.clone(), fr_limits())
        .expect("scaled wb dec");
    assert_eq!(dec_wb.designed_distance(), 5);
    assert_eq!(dec_wb.max_errors(), 2);

    let mut ws = dec_wb.workspace().expect("ws");
    let err = apply_error_to_zero(6, &[(0, f7(4)), (4, f7(6))]);
    let mut word = encode_word(&err);
    let out = dec_wb
        .decode_into(&mut word, &mut ws)
        .expect("decode scaled non-unit phi_0 != 1");
    assert_eq!(out.positions(), &[0, 4]);
    assert_eq!(out.magnitudes(), &[f7(4), f7(6)]);
    assert_eq!(decode_word::<F7>(&word), vec![Elem::<F7>::ZERO; 6]);

    // Tamper one evaluation entry -> MUST be rejected with `InvalidEvaluationTable`!
    let mut bad_rows = rows.clone();
    bad_rows[2][0] = bad_rows[2][0].add(Elem::<F7>::ONE);
    let bad_refs: Vec<&[Elem<F7>]> = bad_rows.iter().map(Vec::as_slice).collect();
    let bad_eval = EvaluationTable::from_rows(&bad_refs, od_limits()).expect("bad eval");
    assert!(matches!(
        Decoder::new(table_wb, checks, bad_eval, fr_limits()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Now test a REAL algebraic WWB decoder over F_7 (n = 6, `d_FR = 5`, `t_max = 2`) by
    // keeping `row i = x^i` (`0..6`), swapping ONLY `eval` basis indices `(1, 2)`? No, row `i`
    // and col `j` share the basis index `0..6` in `eval`. How do you get a real algebraic WWB
    // table when row and col share basis `0..6`?
    // EASY!! Drop `(1, 0)`? No, column 0 must be contiguous! Drop `(0, 1)` -> NO, row 0 has
    // `(0, 0)=0, (0, 1)=None, (0, 2)=2` -> that's absent before defined in row 0, making `is_col_monotone = false`
    // while every column is strictly increasing with no `None` above `Some`!!
    // Check `col 1`: ALL `None` (vacuously strictly row-monotone!), OR `col 1` has `l(0, 1) = None`, wait:
    // Better yet: swap `phi_1` and `phi_2` on a 7-basis evaluation table `[1, x^2, x, x^3, x^4, x^5, x^6]`!
    // Look at `l(i, j) = deg(phi_i * phi_j)` with basis `[1, x^2, x, x^3, x^4, x^5]` (6 rows, horizon 6):
    //   row 0 (`1`):   `[0, 2, 1, 3, 4, 5]` (row 0 has `2 > 1` -> NOT col-monotone -> WWB!)
    //   Wait: down col 0 (`1`): `[0, 2, 1, ...]` fails row-monotonicity!
    //   So instead keep `row i = x^i` (`0..6`), and simply make col 1 absent (`None`) at rows `0..6`
    //   while keeping cols `0, 2, 3, 4, 5, 6` defined on `eval = [1, y_unused, x, x^2, x^3, x^4, x^5]`!
    //   Check:
    //     - Every column `j != 1` has strictly increasing orders down the column (with `None` only at tail).
    //     - Column 1 is all `None` (absent before defined in row 0 -> `OrderKind::WeaklyWellBehaving`!).
    //     -Wait: even better, make col 1 have `eval[1] = x^5` (`l(0, 1) = 5`, `l(1.., 1) = None`)!
    //     Check row 0: `[0, 5, 1, 2, 3, 4]` -> `5 > 1` (non-monotone across row 0!), col 1 has `[5, None, ...]`
    //     (strictly row-monotone down every column!), and `eval` is `[1, x^5, x, x^2, x^3, x^4]`?
    //     Wait: row 1 is `eval[1] = x^5`, so `l(1, 0) = 5` and `l(2, 0) = 1 < 5` would violate row-monotonicity!
    //   Instead: `table` is `6 x 7` (`row_count = 6`, `col_count = 7`, `syndrome_horizon = 6`,
    //   `eval.basis_count() = 7`!):
    //     eval[0..6] = [1, x, x^2, x^3, x^4, x^5]
    //     eval[6]    = 1  (duplicate of phi_0, used ONLY in col 6, NEVER as a row!)
    //   Wait: `l(i, 6) = i` would duplicate `l(i, 0) = i` in row `i`!
    //   So set `eval[6] = x` (`l(i, 6) = i + 1`), AND set `table` col 1 to `None` everywhere!
    //   CHECK THAT `6 x 7` TABLE (`eval = [1, x, x^2, x^3, x^4, x^5, x]`):
    //     - Col 0 (`1`):   `[0, 1, 2, 3, 4, 5]`
    //     - Col 1 (`x`):   `[None, None, None, None, None, None]`
    //     - Col 2 (`x^2`): `[2, 3, 4, 5, None, None]`
    //     - Col 3 (`x^3`): `[3, 4, 5, None, None, None]`
    //     - Col 4 (`x^4`): `[4, 5, None, None, None, None]`
    //     - Col 5 (`x^5`): `[5, None, None, None, None, None]`
    //     - Col 6 (`x`):   `[1, 2, 3, 4, 5, None]`  <-- placed AFTER col 5, so orders in row 0 are `[0, -, 2, 3, 4, 5, 1]`!!
    //   CHECK EVERY AXIOM:
    //     - Down EVERY column: strictly increasing with `None` only at bottom!
    //     - Across EVERY row: all defined orders are distinct (`[0, 2, 3, 4, 5, 1]`)!
    //     - Col 6 has order `1 < 5 = l(0, 5)` -> **`OrderKind::WeaklyWellBehaving`**!
    //     - Algebraic compatibility `eval[i] * eval[j] == eval[order]`: 100% EXACT (`x^i * x == x^{i+1}`)!
    //     - `nu = [1, 2, 3, 4, 5, 6]`, `checks = {0, 1, 2, 3}` -> **`d_FR = 5`, `t_max = 2`, `max_erasures = 4`**!
    //     - `eval[0..6, 0..6]` is a full-rank `6 x 6` Vandermonde matrix!
    let mut wwb_rows: Vec<Vec<Elem<F7>>> = Vec::with_capacity(7);
    for deg in 0..6 {
        wwb_rows.push(
            xs.iter()
                .map(|&x| {
                    let mut p = Elem::<F7>::ONE;
                    for _ in 0..deg {
                        p = p.mul(x);
                    }
                    p
                })
                .collect(),
        );
    }
    wwb_rows.push(xs.clone()); // eval[6] = x
    let wwb_refs: Vec<&[Elem<F7>]> = wwb_rows.iter().map(Vec::as_slice).collect();
    let wwb_eval = EvaluationTable::from_rows(&wwb_refs, od_limits()).expect("wwb eval");

    let empty: &[(u32, Elem<F7>)] = &[];
    let one = Elem::<F7>::ONE;
    let mut wwb_cells: Vec<CellSpec<'_, F7>> = Vec::with_capacity(6 * 7);
    for i in 0..6 {
        for j in 0..7 {
            let cell = match j {
                0 => Some((i, one, empty)),
                1 => None,
                2..=5 => (i + j < 6).then_some((i + j, one, empty)),
                6 => (i + 1 < 6).then_some((i + 1, one, empty)),
                _ => unreachable!(),
            };
            wwb_cells.push(cell);
        }
    }
    let wwb_table = OrderTable::from_cells(6, 7, 6, &wwb_cells, od_limits()).expect("real wwb");
    assert_eq!(wwb_table.kind(), OrderKind::WeaklyWellBehaving);

    let wwb_checks = CheckMask::from_indices(6, &[0, 1, 2, 3]).expect("wwb checks");
    let wwb_dec = Decoder::new(wwb_table, wwb_checks.clone(), wwb_eval.clone(), fr_limits())
        .expect("wwb dec");
    assert_eq!(wwb_dec.designed_distance(), 5);
    assert_eq!(wwb_dec.max_errors(), 2);
    assert_eq!(wwb_dec.max_erasures(), 4);

    let mut wwb_ws = wwb_dec.workspace().expect("wwb ws");
    // Test all 2-error pairs on real WWB decoder!
    for i in 0..6 {
        for j in (i + 1)..6 {
            let err = apply_error_to_zero(6, &[(i, f7(2)), (j, f7(5))]);
            let mut word = encode_word(&err);
            let out = wwb_dec
                .decode_into(&mut word, &mut wwb_ws)
                .expect("wwb 2 errors");
            assert_eq!(out.positions(), &[i, j]);
            assert_eq!(out.magnitudes(), &[f7(2), f7(5)]);
            assert_eq!(decode_word::<F7>(&word), vec![Elem::<F7>::ZERO; 6]);
        }
    }
    // Test mixed 1 error + 2 erasures on real WWB decoder (including `complete_syndromes_into`!).
    let err_m = apply_error_to_zero(6, &[(1, f7(3)), (3, f7(4)), (5, f7(6))]);
    let mut word_m = encode_word(&err_m);
    let out_m = wwb_dec
        .decode_with_erasures_into(&mut word_m, &[5, 1], &mut wwb_ws)
        .expect("wwb 1 err + 2 erasures");
    assert_eq!(out_m.positions(), &[1, 3, 5]);
    assert_eq!(out_m.magnitudes(), &[f7(3), f7(4), f7(6)]);
    assert_eq!(out_m.unflagged_errors(), 1);
    assert_eq!(out_m.erasures(), 2);

    // Also verify `Decoder::complete_syndromes_into` matches true syndromes on 2 errors.
    let err2 = apply_error_to_zero(6, &[(0, f7(1)), (4, f7(3))]);
    let known2 = compute_known_syndromes(&wwb_eval, &wwb_checks, &err2);
    let all2 = compute_all_syndromes(&wwb_eval, 6, &err2);
    let comp2 = wwb_dec
        .complete_syndromes_into(&known2, &mut wwb_ws)
        .expect("wwb complete_syndromes_into");
    assert_eq!(comp2.syndromes(), all2.as_slice());
    assert_eq!(comp2.footprint_indices(), &[0, 1]);
}

/// Edge cases: `CheckMask::empty()` (`d_FR = 1`), `d_FR = 2` pure-erasure only,
/// noncanonical prime-field erased zero-correction canonicalization, beyond-radius
/// transactionality (`word` untouched on `Err`), and all `E4` error variants.
#[test]
fn edge_cases_empty_mask_d2_canonicalization_and_e4_errors() {
    let f5 = |x: u8| Elem::<F5>::from_raw(u64::from(x % 5));
    let pts: Vec<Elem<F5>> = (0u8..4).map(f5).collect();
    let (_alg, table) = build_rs_semigroup_table::<F5>(4);
    let eval = build_rs_eval(4, &pts);

    // 1. `CheckMask::empty()` -> explicit zero-radius semantics (`d_FR = 1`).
    let empty_mask = CheckMask::empty();
    let comp_empty =
        Completer::new(table.clone(), empty_mask.clone(), fr_limits()).expect("comp empty");
    assert_eq!(comp_empty.designed_distance(), 1);
    assert_eq!(comp_empty.max_errors(), 0);
    let mut cws = comp_empty.workspace().expect("cws");
    let c = comp_empty
        .complete_syndromes_into(&[], &mut cws)
        .expect("empty comp");
    assert_eq!(c.syndromes(), &[Elem::<F5>::ZERO; 4]);
    assert!(c.footprint_indices().is_empty());

    let dec_empty =
        Decoder::new(table.clone(), empty_mask, eval.clone(), fr_limits()).expect("dec empty");
    assert_eq!(dec_empty.designed_distance(), 1);
    assert_eq!(dec_empty.max_errors(), 0);
    assert_eq!(dec_empty.max_erasures(), 0);
    assert_eq!(dec_empty.max_errors_for_erasures(0), Some(0));
    assert_eq!(dec_empty.max_errors_for_erasures(1), None);
    let mut dws = dec_empty.workspace().expect("dws");
    let mut word = encode_word(&[f5(1), f5(2), f5(3), f5(4)]);
    let orig = word.clone();
    let out = dec_empty
        .decode_into(&mut word, &mut dws)
        .expect("empty dec ok");
    assert_eq!(out.error_count(), 0);
    assert_eq!(word, orig);
    assert_eq!(
        dec_empty.decode_with_erasures_into(&mut word, &[0], &mut dws),
        Err(Error::TooManyErasures {
            count: 1,
            max_erasures: 0,
        })
    );

    // 2. `d_FR = 2` (`checks = {0}`, `max_errors = 0`, `max_erasures = 1`).
    let checks_d2 = CheckMask::from_indices(4, &[0]).expect("d2");
    let dec_d2 =
        Decoder::new(table.clone(), checks_d2.clone(), eval.clone(), fr_limits()).expect("dec d2");
    assert_eq!(dec_d2.designed_distance(), 2);
    assert_eq!(dec_d2.max_errors(), 0);
    assert_eq!(dec_d2.max_erasures(), 1);
    let mut ws_d2 = dec_d2.workspace().expect("ws d2");

    // Nonzero syndrome with 0 erasures -> DecodingFailed, word untouched.
    let mut bad_w = encode_word(&[f5(3), f5(0), f5(0), f5(0)]);
    let bad_orig = bad_w.clone();
    assert_eq!(
        dec_d2.decode_into(&mut bad_w, &mut ws_d2),
        Err(Error::DecodingFailed)
    );
    assert_eq!(bad_w, bad_orig);

    // 1 erasure -> recovered!
    let out_er = dec_d2
        .decode_with_erasures_into(&mut bad_w, &[0], &mut ws_d2)
        .expect("d2 1 erasure");
    assert_eq!(out_er.positions(), &[0]);
    assert_eq!(out_er.magnitudes(), &[f5(3)]);
    assert_eq!(decode_word::<F5>(&bad_w), vec![Elem::<F5>::ZERO; 4]);

    // Noncanonical prime-field erased zero-correction lane:
    // For F_5 (`Residue`), raw byte `5` decodes to `0` (`5 mod 5 == 0`), so word `[5, 0, 0, 0]`
    // is already the zero codeword (`e_0 == 0`), yet lane 0 is noncanonical (`5 != 0`).
    // Decoding with `erased = &[0]` MUST canonicalize byte 0 to `0` and omit position 0 from `positions()`!
    let mut noncanon = vec![5u8, 0u8, 0u8, 0u8];
    let out_nc = dec_d2
        .decode_with_erasures_into(&mut noncanon, &[0], &mut ws_d2)
        .expect("noncanonical zero-correction erasure");
    assert!(out_nc.positions().is_empty());
    assert_eq!(out_nc.error_count(), 0);
    assert_eq!(out_nc.erasures(), 1);
    assert_eq!(noncanon, vec![0u8, 0u8, 0u8, 0u8]);

    // Same noncanonical word with `TooManyErasures` MUST stay byte-for-byte untouched!
    let mut noncanon_err = vec![5u8, 0u8, 0u8, 0u8];
    assert_eq!(
        dec_d2.decode_with_erasures_into(&mut noncanon_err, &[0, 1], &mut ws_d2),
        Err(Error::TooManyErasures {
            count: 2,
            max_erasures: 1,
        })
    );
    assert_eq!(noncanon_err, vec![5u8, 0u8, 0u8, 0u8]);

    // 3. `InvalidCheckMask`: mismatched horizon and unknown stage with `nu(u) == 0`.
    let bad_horizon_mask = CheckMask::from_indices(3, &[0]).expect("bad horizon mask");
    assert!(matches!(
        Completer::new(table.clone(), bad_horizon_mask, fr_limits()),
        Err(Error::InvalidCheckMask { .. })
    ));

    let empty_terms: &[(u32, Elem<F5>)] = &[];
    let one = Elem::<F5>::ONE;
    let gap_table = OrderTable::from_cells(
        2,
        2,
        4,
        &[
            Some((0, one, empty_terms)),
            Some((1, one, empty_terms)),
            Some((1, one, empty_terms)),
            Some((2, one, empty_terms)),
        ],
        od_limits(),
    )
    .expect("gap table"); // stage 3 has nu(3) == 0!
    let gap_mask = CheckMask::from_indices(4, &[0, 1, 2]).expect("gap mask"); // stage 3 unknown!
    assert!(matches!(
        Completer::new(gap_table, gap_mask, fr_limits()),
        Err(Error::InvalidCheckMask { .. })
    ));

    // 4. `InsufficientHorizon`: `syndrome_horizon < point_count`, `row_count > syndrome_horizon`,
    //    `eval.basis_count() < required`.
    let eval5 = build_rs_eval(5, &[f5(0), f5(1), f5(2), f5(3), f5(4)]);
    assert!(matches!(
        Decoder::new(table.clone(), checks_d2.clone(), eval5, fr_limits()),
        Err(Error::InsufficientHorizon {
            required: 5,
            available: 4,
        })
    ));

    let eval_short = build_rs_eval(3, &pts[..3]);
    assert!(matches!(
        Decoder::new(table.clone(), checks_d2.clone(), eval_short, fr_limits()),
        Err(Error::InsufficientHorizon {
            required: 4,
            available: 3,
        })
    ));

    let tall_table = OrderTable::from_cells(
        3,
        1,
        2,
        &[
            Some((0, one, empty_terms)),
            Some((1, one, empty_terms)),
            None,
        ],
        od_limits(),
    )
    .expect("tall table");
    let tall_checks = CheckMask::contiguous(2).expect("tall checks");
    let eval_tall = build_rs_eval(3, &pts[..2]);
    assert!(matches!(
        Decoder::new(tall_table, tall_checks, eval_tall, fr_limits()),
        Err(Error::InsufficientHorizon {
            required: 3,
            available: 2,
        })
    ));

    // 5. `ResourceLimit`: tiny horizon and tiny workspace bytes.
    let tiny_h = Limits::new(2, 1024 * 1024);
    assert!(matches!(
        Completer::new(table.clone(), checks_d2.clone(), tiny_h),
        Err(Error::ResourceLimit { .. })
    ));
    let tiny_mem = Limits::new(64, 8);
    assert!(matches!(
        Decoder::new(table.clone(), checks_d2.clone(), eval.clone(), tiny_mem),
        Err(Error::ResourceLimit { .. })
    ));
    let comp_tiny = Completer::new(table, checks_d2, tiny_mem).expect("comp tiny ok");
    assert!(matches!(
        comp_tiny.workspace(),
        Err(Error::ResourceLimit { .. })
    ));
}

/// Batch sequential & parallel decoding (with and without erasures), mixing clean frames,
/// in-radius errors, mixed error+erasures, `TooManyErasures`, and out-of-radius `DecodingFailed`,
/// plus verifying clone workspace token sharing.
#[test]
fn batch_sequential_and_parallel_with_and_without_erasures() {
    let (_alg, table) = build_rs_semigroup_table::<Gf16>(15);
    let checks = CheckMask::from_indices(15, &[0, 1, 2, 3, 4, 5]).expect("checks"); // d_FR = 7, t_max = 3, er_max = 6
    let pts: Vec<Elem<Gf16>> = (1u8..=15).map(Elem::<Gf16>::from_raw).collect();
    let eval = build_rs_eval(15, &pts);

    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("rs15 dec");
    assert_eq!(dec.designed_distance(), 7);
    assert_eq!(dec.max_errors(), 3);
    assert_eq!(dec.max_erasures(), 6);

    // Cloned decoder shares workspace token!
    let dec_clone = dec.clone();
    let mut shared_ws = dec.workspace().expect("ws");
    let mut w_zero = vec![0u8; 15];
    assert_eq!(
        dec_clone
            .decode_into(&mut w_zero, &mut shared_ws)
            .expect("clone ws")
            .error_count(),
        0
    );

    // Frame 0: clean codeword
    let f0 = vec![0u8; 15];
    // Frame 1: 3 errors (within radius)
    let f1 = encode_word(&apply_error_to_zero(
        15,
        &[
            (1, Elem::<Gf16>::from_raw(5)),
            (7, Elem::<Gf16>::from_raw(11)),
            (14, Elem::<Gf16>::from_raw(3)),
        ],
    ));
    // Frame 2: 2 errors + 2 erasures (`2*2 + 2 = 6 < 7`)
    let f2 = encode_word(&apply_error_to_zero(
        15,
        &[
            (0, Elem::<Gf16>::from_raw(9)),
            (4, Elem::<Gf16>::from_raw(2)),
            (9, Elem::<Gf16>::from_raw(13)),
            (12, Elem::<Gf16>::from_raw(7)),
        ],
    ));

    // Verify C8 beyond-radius contract across 200 distinct weight-4 vectors on RS(15, 9, d=7):
    // every `Ok(rep)` MUST satisfy `rep.error_count() <= 3` and produce a valid weight-7 codeword,
    // and the vast majority (~90%) MUST return `Err(Error::DecodingFailed)` with `word` untouched!
    let mut decoded_nearby = 0usize;
    let mut rejected_deep_hole = 0usize;
    let mut deep_hole_word = None;
    for seed in 1u8..=200 {
        let p0 = (seed as usize) % 15;
        let p1 = (seed as usize * 3 + 1) % 15;
        let p2 = (seed as usize * 7 + 2) % 15;
        let p3 = (seed as usize * 11 + 5) % 15;
        if p0 == p1 || p0 == p2 || p0 == p3 || p1 == p2 || p1 == p3 || p2 == p3 {
            continue;
        }
        let m0 = Elem::<Gf16>::from_raw((seed % 15) + 1);
        let m1 = Elem::<Gf16>::from_raw(((seed.wrapping_mul(5)) % 15) + 1);
        let m2 = Elem::<Gf16>::from_raw(((seed.wrapping_mul(9)) % 15) + 1);
        let m3 = Elem::<Gf16>::from_raw(((seed.wrapping_mul(13)) % 15) + 1);
        let orig_w = encode_word(&apply_error_to_zero(
            15,
            &[(p0, m0), (p1, m1), (p2, m2), (p3, m3)],
        ));
        let mut w = orig_w.clone();
        match dec.decode_into(&mut w, &mut shared_ws) {
            Err(Error::DecodingFailed) => {
                assert_eq!(w, orig_w);
                rejected_deep_hole += 1;
                if deep_hole_word.is_none() {
                    deep_hole_word = Some(orig_w);
                }
            }
            Ok(out) => {
                assert!(out.error_count() <= 3);
                let fixed = decode_word::<Gf16>(&w);
                let syn = compute_known_syndromes(dec.evaluation_table(), dec.check_mask(), &fixed);
                assert!(
                    syn.iter().all(|s| s.is_zero()),
                    "recovered word must be a valid codeword"
                );
                let cw_weight = fixed.iter().filter(|e| !e.is_zero()).count();
                assert_eq!(
                    cw_weight, 7,
                    "weight-4 error + weight-3 correction must yield a weight-7 codeword"
                );
                decoded_nearby += 1;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(
        rejected_deep_hole > 50,
        "expected many deep-hole weight-4 rejections, got {rejected_deep_hole} (nearby={decoded_nearby})"
    );
    let f3 = deep_hole_word.expect("found deep-hole weight-4 word");

    // Sequential `decode_batch_into`
    {
        let mut b0 = f0.clone();
        let mut b1 = f1.clone();
        let mut b2 = f2.clone();
        let mut b3 = f3.clone();
        let mut words: [&mut [u8]; 4] = [&mut b0, &mut b1, &mut b2, &mut b3];
        let mut wss: Vec<Workspace<Gf16>> = (0..4).map(|_| dec.workspace().expect("ws")).collect();
        let mut results = vec![Err(Error::DecodingFailed); 4];
        dec.decode_batch_into(&mut words, &mut wss, &mut results);

        assert_eq!(results[0].as_ref().expect("f0").error_count(), 0);
        assert_eq!(results[1].as_ref().expect("f1").error_count(), 3);
        match &results[2] {
            Err(Error::DecodingFailed) => assert_eq!(b2, f2),
            Ok(rep) => {
                assert!(rep.error_count() <= 3);
                let syn = compute_known_syndromes(
                    dec.evaluation_table(),
                    dec.check_mask(),
                    &decode_word::<Gf16>(&b2),
                );
                assert!(syn.iter().all(|s| s.is_zero()));
            }
            Err(other) => panic!("unexpected error on beyond-radius frame 2: {other:?}"),
        }
        assert_eq!(results[3], Err(Error::DecodingFailed));
        assert_eq!(b1, vec![0u8; 15]);
        assert_eq!(b3, f3); // untouched on error!
    }

    // Sequential `decode_batch_with_erasures_into`
    {
        let mut b0 = f0.clone();
        let mut b1 = f1.clone();
        let mut b2 = f2.clone();
        let mut b3 = f3.clone();
        let mut words: [&mut [u8]; 4] = [&mut b0, &mut b1, &mut b2, &mut b3];
        let erasures: [&[usize]; 4] = [&[], &[14], &[12, 0], &[0, 1, 2, 3, 4, 5, 6]]; // frame 3: 7 > 6!
        let mut wss: Vec<Workspace<Gf16>> = (0..4).map(|_| dec.workspace().expect("ws")).collect();
        let mut results = vec![Err(Error::DecodingFailed); 4];
        dec.decode_batch_with_erasures_into(&mut words, &erasures, &mut wss, &mut results);

        assert_eq!(results[0].as_ref().expect("f0").error_count(), 0);
        assert_eq!(results[1].as_ref().expect("f1").unflagged_errors(), 2);
        assert_eq!(results[1].as_ref().expect("f1").erasures(), 1);
        assert_eq!(results[2].as_ref().expect("f2").error_count(), 4);
        assert_eq!(results[2].as_ref().expect("f2").unflagged_errors(), 2);
        assert_eq!(results[2].as_ref().expect("f2").erasures(), 2);
        assert_eq!(
            results[3],
            Err(Error::TooManyErasures {
                count: 7,
                max_erasures: 6,
            })
        );
        assert_eq!(b1, vec![0u8; 15]);
        assert_eq!(b2, vec![0u8; 15]);
        assert_eq!(b3, f3);
    }

    // Parallel batch variants under `parallel` feature
    #[cfg(feature = "parallel")]
    {
        let mut b0 = f0.clone();
        let mut b1 = f1.clone();
        let mut b2 = f2.clone();
        let mut b3 = f3.clone();
        let mut words: [&mut [u8]; 4] = [&mut b0, &mut b1, &mut b2, &mut b3];
        let mut wss: Vec<Workspace<Gf16>> = (0..4).map(|_| dec.workspace().expect("ws")).collect();
        let mut results = vec![Err(Error::DecodingFailed); 4];
        dec.decode_batch_par_into(&mut words, &mut wss, &mut results);
        assert_eq!(results[0].as_ref().expect("f0").error_count(), 0);
        assert_eq!(results[1].as_ref().expect("f1").error_count(), 3);
        assert_eq!(b1, vec![0u8; 15]);
        assert_eq!(b3, f3);

        let mut e0 = f0;
        let mut e1 = f1;
        let mut e2 = f2;
        let mut e3 = f3.clone();
        let mut ewords: [&mut [u8]; 4] = [&mut e0, &mut e1, &mut e2, &mut e3];
        let erasures: [&[usize]; 4] = [&[], &[14], &[12, 0], &[0, 1, 2, 3, 4, 5, 6]];
        let mut results2 = vec![Err(Error::DecodingFailed); 4];
        dec.decode_batch_with_erasures_par_into(&mut ewords, &erasures, &mut wss, &mut results2);
        assert_eq!(results2[2].as_ref().expect("f2").error_count(), 4);
        assert_eq!(
            results2[3],
            Err(Error::TooManyErasures {
                count: 7,
                max_erasures: 6,
            })
        );
        assert_eq!(e2, vec![0u8; 15]);
        assert_eq!(e3, f3);
    }
}

/// `E3` contract panics: mismatched workspace token, bad syndrome/word length,
/// duplicate/out-of-range erasures, and upfront batch preflight transactionality.
#[test]
#[should_panic(expected = "workspace does not belong to this engine instance")]
fn e3_mismatched_workspace_token_panics() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);

    let dec1 = Decoder::new(table.clone(), checks.clone(), eval.clone(), fr_limits()).expect("d1");
    let dec2 = Decoder::new(table, checks, eval, fr_limits()).expect("d2");
    let mut ws2 = dec2.workspace().expect("ws2");
    let mut word = vec![0u8; 7];
    let _ = dec1.decode_into(&mut word, &mut ws2);
}

#[test]
#[should_panic(expected = "duplicate erasure coordinate")]
fn e3_duplicate_erasure_panics_before_too_many_erasures() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1]).expect("checks"); // max_erasures = 2
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let mut word = vec![0u8; 7];
    // 5 erasures (> max_erasures = 2) WITH a duplicate: E3 MUST panic before E4 TooManyErasures!
    let _ = dec.decode_with_erasures_into(&mut word, &[0, 1, 2, 3, 1], &mut ws);
}

#[test]
fn e3_batch_preflight_leaves_earlier_frames_untouched_on_late_panic() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("dec");

    let orig0 = encode_word(&apply_error_to_zero(7, &[(0, Elem::<Gf8>::from_raw(3))]));
    let mut w0 = orig0.clone();
    let mut w1 = vec![0u8; 7];
    let ws0 = dec.workspace().expect("ws0");
    let ws1 = dec.workspace().expect("ws1");
    let mut res = vec![Err(Error::DecodingFailed); 2];

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut words: [&mut [u8]; 2] = [&mut w0, &mut w1];
        let mut wss = [ws0, ws1];
        let erasures: [&[usize]; 2] = [&[], &[7]]; // 7 out of bounds on frame 1!
        dec.decode_batch_with_erasures_into(&mut words, &erasures, &mut wss, &mut res);
    }));
    assert!(
        panicked.is_err(),
        "expected E3 panic on out-of-bounds erasure"
    );
    assert_eq!(
        w0, orig0,
        "frame 0 MUST remain untouched when frame 1 fails E3 preflight"
    );
}

/// GF(256) larger RS code test (`n = 32`, `d_FR = 9`, `t_max = 4`, `rho_max = 8`)
/// exercising multi-bucket `SolveLadder` (buckets 4 and 8) across alternating support sizes.
#[test]
fn gf256_rs32_alternating_solver_buckets_errors_and_erasures() {
    let (_alg, table) = build_rs_semigroup_table::<Gf256>(32);
    let checks = CheckMask::from_indices(32, &[0, 1, 2, 3, 4, 5, 6, 7]).expect("checks");
    let pts: Vec<Elem<Gf256>> = (1u8..=32).map(Elem::<Gf256>::from_raw).collect();
    let eval = build_rs_eval(32, &pts);
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("rs32 dec");
    assert_eq!(dec.designed_distance(), 9);
    assert_eq!(dec.max_errors(), 4);
    assert_eq!(dec.max_erasures(), 8);

    let mut ws = dec.workspace().expect("ws");

    // Alternate support sizes: 1, 4, 8 (pure erasures), 5 (1 err + 4 erasures), 4, 6 (2 err + 4 erasures), 2.
    type ErCase = (Vec<(usize, u8)>, Vec<usize>);
    let cases: &[ErCase] = &[
        (vec![(5, 0x3A)], vec![]),
        (vec![(0, 1), (9, 2), (18, 3), (31, 4)], vec![]),
        (
            vec![
                (0, 10),
                (4, 20),
                (8, 30),
                (12, 40),
                (16, 50),
                (20, 60),
                (24, 70),
                (28, 80),
            ],
            vec![28, 0, 20, 4, 12, 24, 8, 16],
        ),
        (
            vec![(2, 0x11), (6, 0x22), (10, 0x33), (14, 0x44), (25, 0x55)],
            vec![2, 6, 10, 14],
        ),
        (
            vec![
                (1, 0xA1),
                (3, 0xB2),
                (7, 0xC3),
                (11, 0xD4),
                (19, 0xE5),
                (30, 0xF6),
            ],
            vec![1, 7, 19, 30],
        ),
        (vec![(13, 0x77), (27, 0x88)], vec![]),
    ];

    for (errs, erased) in cases {
        let err_elems: Vec<(usize, Elem<Gf256>)> = errs
            .iter()
            .map(|&(p, v)| (p, Elem::<Gf256>::from_raw(v)))
            .collect();
        let err_vec = apply_error_to_zero(32, &err_elems);
        let mut word = encode_word(&err_vec);
        let out = dec
            .decode_with_erasures_into(&mut word, erased, &mut ws)
            .expect("rs32 decode");
        let expected_pos: Vec<usize> = errs.iter().map(|&(p, _)| p).collect();
        let expected_mag: Vec<Elem<Gf256>> = errs
            .iter()
            .map(|&(_, v)| Elem::<Gf256>::from_raw(v))
            .collect();
        assert_eq!(out.positions(), expected_pos.as_slice());
        assert_eq!(out.magnitudes(), expected_mag.as_slice());
        assert_eq!(decode_word::<Gf256>(&word), vec![Elem::<Gf256>::ZERO; 32]);
    }
}

/// Direct `decode_syndromes_into`, `decode_syndromes_with_erasures_into`, getter coverage,
/// `Debug` formatting on all 4 public types, and `Completer`/`Decoder` agreement.
#[test]
fn syndrome_apis_getters_debug_and_completer_decoder_parity() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);
    let limits = Limits::default();

    let comp = Completer::new(table.clone(), checks.clone(), limits).expect("comp");
    assert_eq!(comp.order_table(), &table);
    assert_eq!(comp.check_mask(), &checks);
    assert_eq!(comp.designed_distance(), 5);
    assert_eq!(comp.max_errors(), 2);
    assert_eq!(comp.limits(), limits);
    let mut cws = comp.workspace().expect("cws");

    let dec = Decoder::new(table.clone(), checks.clone(), eval.clone(), limits).expect("dec");
    assert_eq!(dec.order_table(), &table);
    assert_eq!(dec.evaluation_table(), &eval);
    assert_eq!(dec.check_mask(), &checks);
    assert_eq!(dec.designed_distance(), 5);
    assert_eq!(dec.point_count(), 7);
    assert_eq!(dec.max_errors(), 2);
    assert_eq!(dec.max_erasures(), 4);
    assert_eq!(dec.max_errors_for_erasures(0), Some(2));
    assert_eq!(dec.max_errors_for_erasures(2), Some(1));
    assert_eq!(dec.max_errors_for_erasures(4), Some(0));
    assert_eq!(dec.max_errors_for_erasures(5), None);
    assert_eq!(dec.limits(), limits);
    let mut dws = dec.workspace().expect("dws");

    // Ensure Debug formatting works cleanly on all 4 public types.
    assert!(!format!("{comp:?}").is_empty());
    assert!(!format!("{cws:?}").is_empty());
    assert!(!format!("{dec:?}").is_empty());
    assert!(!format!("{dws:?}").is_empty());

    let err = apply_error_to_zero(
        7,
        &[(2, Elem::<Gf8>::from_raw(4)), (6, Elem::<Gf8>::from_raw(7))],
    );
    let known = compute_known_syndromes(&eval, &checks, &err);
    let all_syn = compute_all_syndromes(&eval, 7, &err);

    let c_out = comp
        .complete_syndromes_into(&known, &mut cws)
        .expect("comp complete");
    let d_out = dec
        .complete_syndromes_into(&known, &mut dws)
        .expect("dec complete");
    assert_eq!(c_out.syndromes(), all_syn.as_slice());
    assert_eq!(d_out.syndromes(), all_syn.as_slice());
    assert_eq!(c_out.footprint_indices(), d_out.footprint_indices());

    let dec_syn = dec
        .decode_syndromes_into(&known, &mut dws)
        .expect("decode_syndromes_into");
    assert_eq!(dec_syn.positions(), &[2, 6]);
    assert_eq!(
        dec_syn.magnitudes(),
        &[Elem::<Gf8>::from_raw(4), Elem::<Gf8>::from_raw(7)]
    );

    let err_er = apply_error_to_zero(
        7,
        &[
            (0, Elem::<Gf8>::from_raw(1)),
            (3, Elem::<Gf8>::from_raw(5)),
            (5, Elem::<Gf8>::from_raw(2)),
        ],
    );
    let known_er = compute_known_syndromes(&eval, &checks, &err_er);
    let dec_er = dec
        .decode_syndromes_with_erasures_into(&known_er, &[5, 0], &mut dws)
        .expect("decode_syndromes_with_erasures_into");
    assert_eq!(dec_er.positions(), &[0, 3, 5]);
    assert_eq!(dec_er.unflagged_errors(), 1);
    assert_eq!(dec_er.erasures(), 2);

    assert_eq!(
        dec.decode_syndromes_with_erasures_into(&known_er, &[0, 1, 2, 3, 4], &mut dws),
        Err(Error::TooManyErasures {
            count: 5,
            max_erasures: 4,
        })
    );
}

#[test]
#[should_panic(expected = "workspace does not belong to this engine instance")]
fn e3_completer_mismatched_workspace_panics() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let c1 = Completer::new(table.clone(), checks.clone(), fr_limits()).expect("c1");
    let c2 = Completer::new(table, checks, fr_limits()).expect("c2");
    let mut ws2 = c2.workspace().expect("ws2");
    let _ = c1.complete_syndromes_into(&[Elem::<Gf8>::ZERO; 4], &mut ws2);
}

#[test]
#[should_panic(expected = "expected 4 known syndromes")]
fn e3_completer_wrong_syndrome_len_panics() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let c = Completer::new(table, checks, fr_limits()).expect("c");
    let mut ws = c.workspace().expect("ws");
    let _ = c.complete_syndromes_into(&[Elem::<Gf8>::ZERO; 3], &mut ws);
}

#[test]
#[should_panic(expected = "expected word byte length")]
fn e3_decoder_wrong_word_len_panics() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let mut short_word = vec![0u8; 6];
    let _ = dec.decode_into(&mut short_word, &mut ws);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn e3_decoder_out_of_bounds_erasure_panics() {
    let (_alg, table) = build_rs_semigroup_table::<Gf8>(7);
    let checks = CheckMask::from_indices(7, &[0, 1, 2, 3]).expect("checks");
    let pts: Vec<Elem<Gf8>> = (1u8..=7).map(Elem::<Gf8>::from_raw).collect();
    let eval = build_rs_eval(7, &pts);
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let _ = dec.decode_syndromes_with_erasures_into(&[Elem::<Gf8>::ZERO; 4], &[7], &mut ws);
}

/// Non-unit leading coefficients (`lead != 1`) and lower-order terms in a genuine WWB decoder
/// over `F_7` (`n = 6`, `d_FR = 5`, `t_max = 2`, `rho_max = 4`), exercising both errors and erasures.
#[test]
fn wwb_non_unit_leading_and_lower_terms_with_erasures() {
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    let xs: Vec<Elem<F7>> = (1u8..=6).map(f7).collect();
    // Scaled basis on rows 0..6: phi_0 = 2, phi_1 = 3x + 2, phi_k = scale[k] * x^k (k = 2..6),
    // and extra col 6 = phi_1 (placed after col 5 while col 1 is all-None -> WWB!).
    let scale = [f7(2), f7(3), f7(5), f7(2), f7(4), f7(6)];
    let mut rows: Vec<Vec<Elem<F7>>> = Vec::with_capacity(7);
    rows.push(vec![f7(2); 6]);
    rows.push(xs.iter().map(|&x| f7(3).mul(x).add(f7(2))).collect());
    for (k, &sc) in scale.iter().enumerate().skip(2) {
        rows.push(
            xs.iter()
                .map(|&x| {
                    let mut p = sc;
                    for _ in 0..k {
                        p = p.mul(x);
                    }
                    p
                })
                .collect(),
        );
    }
    let col6_row = rows[1].clone();
    rows.push(col6_row);
    let refs: Vec<&[Elem<F7>]> = rows.iter().map(Vec::as_slice).collect();
    let eval = EvaluationTable::from_rows(&refs, od_limits()).expect("wwb scaled eval");

    let poly_of = |k: usize| -> [Elem<F7>; 6] {
        let mut p = [Elem::<F7>::ZERO; 6];
        match k {
            0 => p[0] = f7(2),
            1 => {
                p[0] = f7(2);
                p[1] = f7(3);
            }
            _ => p[k] = scale[k],
        }
        p
    };
    type Expanded = (usize, Elem<F7>, Vec<(u32, Elem<F7>)>);
    let expand = |i: usize, j_basis: usize| -> Expanded {
        let pi = poly_of(i);
        let pj = poly_of(j_basis);
        let mut prod = [Elem::<F7>::ZERO; 6];
        for a in 0..6 {
            for b in 0..6 {
                if a + b < 6 {
                    prod[a + b] = prod[a + b].add(pi[a].mul(pj[b]));
                }
            }
        }
        let mut coeffs = [Elem::<F7>::ZERO; 6];
        for d in 2..6 {
            coeffs[d] = prod[d].mul(scale[d].inv());
        }
        let c1 = prod[1].mul(f7(3).inv());
        coeffs[1] = coeffs[1].add(c1);
        coeffs[0] = coeffs[0].sub(c1);
        coeffs[0] = coeffs[0].add(prod[0].mul(f7(2).inv()));
        let ord = i + j_basis;
        let lead = coeffs[ord];
        let mut lower = Vec::new();
        for (v, &c) in coeffs[..ord].iter().enumerate() {
            if !c.is_zero() {
                lower.push((v as u32, c));
            }
        }
        (ord, lead, lower)
    };

    let mut lowers: Vec<Vec<(u32, Elem<F7>)>> = Vec::with_capacity(42);
    let mut meta: Vec<Option<(usize, Elem<F7>)>> = Vec::with_capacity(42);
    for i in 0..6 {
        for j in 0..7 {
            let jb = match j {
                0 => Some(0),
                1 => None,
                2..=5 if i + j < 6 => Some(j),
                6 if i + 1 < 6 => Some(1),
                _ => None,
            };
            if let Some(j_basis) = jb {
                let (ord, lead, lower) = expand(i, j_basis);
                meta.push(Some((ord, lead)));
                lowers.push(lower);
            } else {
                meta.push(None);
                lowers.push(Vec::new());
            }
        }
    }
    let cells: Vec<CellSpec<'_, F7>> = meta
        .iter()
        .zip(lowers.iter())
        .map(|(&m, l)| m.map(|(ord, lead)| (ord, lead, l.as_slice())))
        .collect();
    let table = OrderTable::from_cells(6, 7, 6, &cells, od_limits()).expect("wwb scaled table");
    assert_eq!(table.kind(), OrderKind::WeaklyWellBehaving);

    let checks = CheckMask::from_indices(6, &[0, 1, 2, 3]).expect("checks");
    let dec = Decoder::new(table, checks, eval, fr_limits()).expect("wwb scaled dec");
    assert_eq!(dec.designed_distance(), 5);
    assert_eq!(dec.max_errors(), 2);

    let mut ws = dec.workspace().expect("ws");
    // 2 unflagged errors
    let err1 = apply_error_to_zero(6, &[(1, f7(5)), (4, f7(3))]);
    let mut w1 = encode_word(&err1);
    let o1 = dec.decode_into(&mut w1, &mut ws).expect("wwb scaled 2 err");
    assert_eq!(o1.positions(), &[1, 4]);
    assert_eq!(o1.magnitudes(), &[f7(5), f7(3)]);
    assert_eq!(decode_word::<F7>(&w1), vec![Elem::<F7>::ZERO; 6]);

    // 1 unflagged error + 2 erasures
    let err2 = apply_error_to_zero(6, &[(0, f7(6)), (2, f7(4)), (5, f7(1))]);
    let mut w2 = encode_word(&err2);
    let o2 = dec
        .decode_with_erasures_into(&mut w2, &[5, 0], &mut ws)
        .expect("wwb scaled 1 err + 2 erasures");
    assert_eq!(o2.positions(), &[0, 2, 5]);
    assert_eq!(o2.magnitudes(), &[f7(6), f7(4), f7(1)]);
    assert_eq!(o2.unflagged_errors(), 1);
    assert_eq!(o2.erasures(), 2);
    assert_eq!(decode_word::<F7>(&w2), vec![Elem::<F7>::ZERO; 6]);
}

#[test]
fn matrix_decoder_erasure_guards_merge_tail_and_parallel_preflight() {
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    let pts: Vec<Elem<F7>> = (1..=6).map(f7).collect();
    let sg = NumericalSemigroup::new(&[1], 6, od_limits()).expect("sg");
    let ap = AperyRelations::<F7>::new(&sg, &[], od_limits()).expect("ap");
    let alg = SemigroupAlgebra::from_apery(sg, ap, od_limits()).expect("alg");
    let table = OrderTable::from_semigroup(&alg, od_limits()).expect("table");
    let eval = EvaluationTable::from_apery_values(&alg, &pts, &[], od_limits()).expect("eval");
    let checks = CheckMask::from_indices(table.syndrome_horizon(), &[0, 1, 2, 3]).expect("c4"); // d_FR = 5, max_erasures = 4, max_errors = 2
    let dec = Decoder::new(table.clone(), checks.clone(), eval.clone(), fr_limits()).expect("dec");
    let mut ws = dec.workspace().expect("ws");

    // 1. TooManyErasures on decode_with_erasures_into and decode_syndromes_with_erasures_into.
    let mut w = encode_word(&[Elem::<F7>::ZERO; 6]);
    assert!(matches!(
        dec.decode_with_erasures_into(&mut w, &[0, 1, 2, 3, 4], &mut ws),
        Err(Error::TooManyErasures {
            count: 5,
            max_erasures: 4
        })
    ));
    assert!(matches!(
        dec.decode_syndromes_with_erasures_into(&[Elem::<F7>::ZERO; 4], &[0, 1, 2, 3, 4], &mut ws),
        Err(Error::TooManyErasures {
            count: 5,
            max_erasures: 4
        })
    ));

    // 2. Unflagged error at index 5 with erasure at index 0 (exercises merge_sorted_disjoint tail).
    let err = apply_error_to_zero(6, &[(0, f7(2)), (5, f7(4))]);
    let mut w_tail = encode_word(&err);
    let out_tail = dec
        .decode_with_erasures_into(&mut w_tail, &[0], &mut ws)
        .expect("tail merge");
    assert_eq!(out_tail.positions(), &[0, 5]);
    assert_eq!(out_tail.magnitudes(), &[f7(2), f7(4)]);

    // 3. Unflagged error at index 0 with erasure at index 5 (opposite tail).
    let err2 = apply_error_to_zero(6, &[(0, f7(3)), (5, f7(6))]);
    let mut w_tail2 = encode_word(&err2);
    let out_tail2 = dec
        .decode_with_erasures_into(&mut w_tail2, &[5], &mut ws)
        .expect("opposite tail merge");
    assert_eq!(out_tail2.positions(), &[0, 5]);
    assert_eq!(out_tail2.magnitudes(), &[f7(3), f7(6)]);

    // 4. Parallel batch preflight checks (foreign workspace & length mismatches under feature = "parallel").
    #[cfg(feature = "parallel")]
    {
        let dec2 = Decoder::new(table, checks, eval, fr_limits()).expect("dec2");
        let mut ws_foreign = [dec2.workspace().expect("ws2")];
        let mut w_b = encode_word(&[Elem::<F7>::ZERO; 6]);
        let mut res = [Err(Error::DecodingFailed)];
        let p1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut words: [&mut [u8]; 1] = [&mut w_b];
            dec.decode_batch_par_into(&mut words, &mut ws_foreign, &mut res);
        }));
        assert!(p1.is_err());

        let mut ws_foreign2 = [dec2.workspace().expect("ws2b")];
        let mut w_b2 = encode_word(&[Elem::<F7>::ZERO; 6]);
        let mut res2 = [Err(Error::DecodingFailed)];
        let er: [&[usize]; 1] = [&[0]];
        let p2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut words: [&mut [u8]; 1] = [&mut w_b2];
            dec.decode_batch_with_erasures_par_into(&mut words, &er, &mut ws_foreign2, &mut res2);
        }));
        assert!(p2.is_err());
    }
}

#[test]
fn matrix_validation_errors_and_large_solver_ladder() {
    let f7 = |x: u8| Elem::<F7>::from_raw(u64::from(x % 7));
    let one = Elem::<F7>::ONE;

    // 1. OrderTable with an unknown stage having nu(u) == 0 -> InvalidCheckMask.
    let cells_hole: [CellSpec<'_, F7>; 4] = [
        Some((0, one, &[])),
        Some((1, one, &[])),
        Some((1, one, &[])),
        Some((2, one, &[])),
    ];
    let table_hole = OrderTable::from_cells(2, 2, 4, &cells_hole, od_limits()).expect("hole");
    assert_eq!(table_hole.nu(3), 0);
    let checks_hole = CheckMask::from_indices(4, &[0, 1, 2]).expect("c012");
    assert!(matches!(
        Completer::new(table_hole.clone(), checks_hole, fr_limits()),
        Err(Error::InvalidCheckMask { .. })
    ));
    let checks_wrong_h = CheckMask::from_indices(3, &[0, 1]).expect("c_wrong");
    assert!(matches!(
        Completer::new(table_hole, checks_wrong_h, fr_limits()),
        Err(Error::InvalidCheckMask { .. })
    ));

    // 2. Evaluation validation errors: horizon < point_count, basis_count < required,
    //    product-expansion violation, and non-spanning duplicate points.
    let sg = NumericalSemigroup::new(&[1], 4, od_limits()).expect("sg4");
    let ap = AperyRelations::<F7>::new(&sg, &[], od_limits()).expect("ap4");
    let alg = SemigroupAlgebra::from_apery(sg, ap, od_limits()).expect("alg4");
    let table4 = OrderTable::from_semigroup(&alg, od_limits()).expect("table4");
    let checks4 = CheckMask::from_indices(table4.syndrome_horizon(), &[0, 1]).expect("c4");
    let h4 = table4.syndrome_horizon();

    // horizon < point_count
    let too_many_pts: Vec<Elem<F7>> = (0..=h4).map(|i| f7((i % 7) as u8)).collect();
    let eval_wide =
        EvaluationTable::from_apery_values(&alg, &too_many_pts, &[], od_limits()).expect("wide");
    assert!(matches!(
        Decoder::new(table4.clone(), checks4.clone(), eval_wide, fr_limits()),
        Err(Error::InsufficientHorizon { .. })
    ));

    // basis_count < required
    let row0 = [one; 4];
    let row1 = [f7(1), f7(2), f7(3), f7(4)];
    let eval_short = EvaluationTable::from_rows(&[&row0, &row1], od_limits()).expect("short");
    assert!(matches!(
        Decoder::new(table4.clone(), checks4.clone(), eval_short, fr_limits()),
        Err(Error::InsufficientHorizon { .. })
    ));

    // Product-expansion mismatch (corrupt basis row 2)
    let pts4 = [f7(1), f7(2), f7(3), f7(4)];
    let eval_ok = EvaluationTable::from_apery_values(&alg, &pts4, &[], od_limits()).expect("ok");
    let mut bad_rows: Vec<Vec<Elem<F7>>> = (0..eval_ok.basis_count())
        .map(|r| (0..4).map(|p| eval_ok.eval_at(r, p)).collect())
        .collect();
    bad_rows[2][0] = bad_rows[2][0].add(one);
    let bad_slices: Vec<&[Elem<F7>]> = bad_rows.iter().map(Vec::as_slice).collect();
    let eval_bad = EvaluationTable::from_rows(&bad_slices, od_limits()).expect("bad");
    assert!(matches!(
        Decoder::new(table4.clone(), checks4.clone(), eval_bad, fr_limits()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Duplicate evaluation points: satisfies algebraic expansion, fails rank == n spanning check!
    let dup_pts = [f7(1), f7(1), f7(2), f7(3)];
    let eval_dup = EvaluationTable::from_apery_values(&alg, &dup_pts, &[], od_limits()).expect("d");
    assert!(matches!(
        Decoder::new(table4, checks4, eval_dup, fr_limits()),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 3. Large solver ladder (max_erasures = 10 -> SolveLadder buckets 4, 8, 10) over F_13!
    type F13 = FiniteField<13, 1, Residue>;
    let f13 = |x: u8| Elem::<F13>::from_raw(u64::from(x % 13));
    let sg12 = NumericalSemigroup::new(&[1], 12, od_limits()).expect("sg12");
    let ap12 = AperyRelations::<F13>::new(&sg12, &[], od_limits()).expect("ap12");
    let alg12 = SemigroupAlgebra::from_apery(sg12, ap12, od_limits()).expect("alg12");
    let table12 = OrderTable::from_semigroup(&alg12, od_limits()).expect("table12");
    let pts12: Vec<Elem<F13>> = (1..=12).map(f13).collect();
    let eval12 = EvaluationTable::from_apery_values(&alg12, &pts12, &[], od_limits()).expect("e12");
    let known10: Vec<usize> = (0..10).collect();
    let checks10 = CheckMask::from_indices(table12.syndrome_horizon(), &known10).expect("checks10");
    let dec12 = Decoder::new(table12, checks10, eval12, fr_limits()).expect("dec12");
    assert_eq!(dec12.max_errors(), 5);
    assert_eq!(dec12.max_erasures(), 10);
    let mut ws12 = dec12.workspace().expect("ws12");

    // 5 unflagged errors (exercises bucket 8)
    let err5 = apply_error_to_zero(
        12,
        &[
            (0, f13(2)),
            (2, f13(5)),
            (5, f13(7)),
            (8, f13(11)),
            (11, f13(3)),
        ],
    );
    let mut w5 = encode_word(&err5);
    let out5 = dec12.decode_into(&mut w5, &mut ws12).expect("5 errors");
    assert_eq!(out5.positions(), &[0, 2, 5, 8, 11]);
    assert_eq!(decode_word::<F13>(&w5), vec![Elem::<F13>::ZERO; 12]);

    // 9 pure erasures (exercises bucket 10)
    let er9: Vec<(usize, Elem<F13>)> = (0..9).map(|i| (i, f13((i as u8) + 1))).collect();
    let err9 = apply_error_to_zero(12, &er9);
    let mut w9 = encode_word(&err9);
    let er_pos: Vec<usize> = (0..9).collect();
    let out9 = dec12
        .decode_with_erasures_into(&mut w9, &er_pos, &mut ws12)
        .expect("9 erasures");
    assert_eq!(out9.positions(), er_pos.as_slice());
    assert_eq!(out9.unflagged_errors(), 0);
    assert_eq!(decode_word::<F13>(&w9), vec![Elem::<F13>::ZERO; 12]);

    // 4. Fast Path A (t_prime == 0 && rho > 0) + merge_sorted_disjoint `else` branch
    //    (elliptic `<2, 3>` conjugate erasures give pivot rows [0, 2] while unflagged
    //    error gives footprint [1], interleaving b[ib] < a[ia]!)
    let sg_e = NumericalSemigroup::new(&[2, 3], 18, od_limits()).expect("sg_e");
    let ap_e =
        AperyRelations::<F7>::new(&sg_e, &[(1, 1, &[AperyTerm::new(0, 3, one)])], od_limits())
            .expect("ap_e");
    let alg_e = SemigroupAlgebra::from_apery(sg_e, ap_e, od_limits()).expect("alg_e");
    let tab_e = OrderTable::from_semigroup(&alg_e, od_limits()).expect("tab_e");
    // Points (t^2, t^3) for t = 0..6 over GF(7): t=1 => (1, 1), t=6 => (1, 6) share x = 1!
    let ex: Vec<Elem<F7>> = (0..7u8).map(|t| f7((t * t) % 7)).collect();
    let ey: Vec<Elem<F7>> = (0..7u8).map(|t| f7((t * t * t) % 7)).collect();
    let eval_e = EvaluationTable::from_apery_values(&alg_e, &ex, &[&ey], od_limits()).expect("ee");
    let checks_e =
        CheckMask::from_indices(tab_e.syndrome_horizon(), &[0, 1, 2, 3, 4, 5, 6, 7]).expect("ce");
    let dec_e = Decoder::new(tab_e.clone(), checks_e.clone(), eval_e, fr_limits()).expect("dec_e");
    let mut ws_e = dec_e.workspace().expect("ws_e");

    // Fast Path A: 1 erasure, 0 unflagged errors (t_limit >= 1, t_prime == 0)
    let mut w_a = encode_word(&apply_error_to_zero(7, &[(2, f7(4))]));
    let out_a = dec_e
        .decode_with_erasures_into(&mut w_a, &[2], &mut ws_e)
        .expect("fast path A");
    assert_eq!(out_a.positions(), &[2]);
    assert_eq!(out_a.unflagged_errors(), 0);
    assert_eq!(decode_word::<F7>(&w_a), vec![Elem::<F7>::ZERO; 7]);

    // Conjugate erasures at t=1 and t=6 (both have x=1 => erasure pivots [0, 2]) + 1 unflagged error at t=3!
    let mut w_m = encode_word(&apply_error_to_zero(
        7,
        &[(1, f7(2)), (3, f7(5)), (6, f7(3))],
    ));
    let out_m = dec_e
        .decode_with_erasures_into(&mut w_m, &[1, 6], &mut ws_e)
        .expect("conjugate merge_sorted_disjoint");
    assert_eq!(out_m.positions(), &[1, 3, 6]);
    assert_eq!(out_m.magnitudes(), &[f7(2), f7(5), f7(3)]);
    assert_eq!(decode_word::<F7>(&w_m), vec![Elem::<F7>::ZERO; 7]);

    // 5. Out-of-radius corrupted syndrome sweep on WB and WWB completers (exercises
    //    Boyer-Moore vote disagreement `balance -= 1`, tie/fail `DecodingFailed`).
    let comp_wb = Completer::new(tab_e, checks_e.clone(), fr_limits()).expect("comp_wb");
    let mut ws_wb = comp_wb.workspace().expect("ws_wb");
    let k_wb = checks_e.known_indices().len();
    for seed in 1u64..80 {
        let mut s = seed;
        let syn: Vec<Elem<F7>> = (0..k_wb)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                f7((s % 7) as u8)
            })
            .collect();
        let _ = comp_wb.complete_syndromes_into(&syn, &mut ws_wb);
    }

    // Small WWB table (3x3 non-WB order table over F_5 with horizon 10) out-of-radius sweep:
    let f5 = |x: u8| Elem::<F5>::from_raw(u64::from(x % 5));
    let one5 = Elem::<F5>::ONE;
    let wwb_grid: [[Option<usize>; 4]; 4] = [
        [Some(0), Some(1), Some(2), Some(3)],
        [Some(1), Some(2), Some(4), Some(5)],
        [Some(2), Some(3), Some(5), Some(6)],
        [Some(3), Some(4), Some(6), Some(7)],
    ];
    let mut wwb_cells: Vec<CellSpec<'_, F5>> = Vec::with_capacity(16);
    for row in &wwb_grid {
        for &cell in row {
            wwb_cells.push(cell.map(|ord| (ord, one5, &[][..])));
        }
    }
    if let Ok(tab_wwb) = OrderTable::from_cells(4, 4, 8, &wwb_cells, od_limits())
        && tab_wwb.kind() == OrderKind::WeaklyWellBehaving
    {
        let c_wwb = CheckMask::from_indices(8, &[0, 1, 2, 3, 4]).expect("c_wwb");
        if let Ok(comp_wwb) = Completer::new(tab_wwb, c_wwb, fr_limits()) {
            let mut ws_wwb = comp_wwb.workspace().expect("ws_wwb");
            for seed in 1u64..80 {
                let mut s = seed;
                let syn: Vec<Elem<F5>> = (0..5)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        f5((s % 5) as u8)
                    })
                    .collect();
                let _ = comp_wwb.complete_syndromes_into(&syn, &mut ws_wwb);
            }
        }
    }
}

/// Regression test for cached global pivot extraction in `wwb.rs` when `C_def(i)`
/// shrinks so an earlier pivot row drops out (`rank < wwb.pivots.len()`), a new
/// pivot row is discovered on the shrunken prefix, and the next row shares that
/// exact `C_def(i)` (`same_cols == true`) and is dependent on the new pivot.
#[test]
fn wwb_pivot_cache_after_column_shrinkage_preserves_rank() {
    let f5 = |x: u8| Elem::<F5>::from_raw(u64::from(x % 5));
    let one = Elem::<F5>::ONE;

    // 6 rows x 7 cols, horizon 12 (stage 0 holds constant `s[0] = 1`, stage 10 unknown with nu = 5):
    //   row 0: C_def = {0..=6}, col 6 has order 11 (> 10) and S[0, 6] = 1 (pivot 0).
    //   row 1: C_def = {0..=4}, S[1, 0] = 1 (pivot 1; row 0 vanishes on {0..=4}, so rank 0 < 1).
    //   row 2: C_def = {0..=4} (same_cols == true!), S[2, 0] = 2 (= 2 * row 1, must NOT become pivot 2!).
    //   rows 3..=5: shrinking tails, S[r, 0] = r (= r * row 1).
    let mut order_grid: [[Option<usize>; 7]; 6] = [[None; 7]; 6];
    order_grid[0] = [
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(5),
        Some(10),
        Some(11),
    ];
    order_grid[1] = [Some(2), Some(3), Some(4), Some(5), Some(10), None, None];
    order_grid[2] = [Some(3), Some(7), Some(5), Some(6), Some(11), None, None];
    order_grid[3] = [Some(4), Some(8), Some(6), Some(10), None, None, None];
    order_grid[4] = [Some(5), Some(9), Some(10), None, None, None, None];
    order_grid[5] = [Some(6), Some(10), None, None, None, None, None];

    let s_val = |r: usize, c: usize| -> Elem<F5> {
        if r == 0 && c == 6 {
            one
        } else if r >= 1 && c == 0 {
            f5(r as u8)
        } else {
            Elem::<F5>::ZERO
        }
    };

    let true_s: Vec<Elem<F5>> = (0..12).map(|u| if u == 0 { one } else { f5(2) }).collect();

    let mut lower_storage: Vec<Vec<(u32, Elem<F5>)>> = Vec::with_capacity(42);
    for (r, row) in order_grid.iter().enumerate() {
        for (c, &ord_opt) in row.iter().enumerate() {
            if let Some(ord) = ord_opt {
                let diff = s_val(r, c).sub(true_s[ord]);
                if diff.is_zero() {
                    lower_storage.push(Vec::new());
                } else {
                    lower_storage.push(vec![(0u32, diff)]);
                }
            } else {
                lower_storage.push(Vec::new());
            }
        }
    }
    let mut cells: Vec<CellSpec<'_, F5>> = Vec::with_capacity(42);
    for (r, row) in order_grid.iter().enumerate() {
        for (c, &ord_opt) in row.iter().enumerate() {
            cells.push(ord_opt.map(|ord| (ord, one, lower_storage[r * 7 + c].as_slice())));
        }
    }

    let table = OrderTable::from_cells(6, 7, 12, &cells, od_limits()).expect("wwb shrink table");
    assert_eq!(table.kind(), OrderKind::WeaklyWellBehaving);
    assert_eq!(table.nu(10), 5);

    let known_idx: Vec<usize> = (0..12).filter(|&u| u != 10).collect();
    let checks = CheckMask::from_indices(12, &known_idx).expect("checks");
    let completer = Completer::new(table, checks.clone(), fr_limits()).expect("completer");
    assert_eq!(completer.designed_distance(), 5);
    assert_eq!(completer.max_errors(), 2);

    let known_vals: Vec<Elem<F5>> = checks.known_indices().iter().map(|&u| true_s[u]).collect();
    let mut ws = completer.workspace().expect("ws");
    let comp = completer
        .complete_syndromes_into(&known_vals, &mut ws)
        .expect("wwb pivot cache must keep exact rank 2 after column shrinkage");
    assert_eq!(comp.syndromes(), true_s.as_slice());
    assert_eq!(comp.footprint_indices(), &[0, 1]);
}
