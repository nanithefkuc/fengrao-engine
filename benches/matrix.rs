#![forbid(unsafe_code)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fengrao_engine::matrix;
use fengrao_engine::params::Limits;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;

type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;
type F7 = FiniteField<7, 1, Residue>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

fn bench_matrix(c: &mut Criterion) {
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. WB HLP on RS(32, 24) over GF(256) (t = 4)
    {
        let n = 32;
        let sg = NumericalSemigroup::new(&[1], n, od).expect("sg");
        let rels = AperyRelations::<Gf256>::new(&sg, &[], od).expect("rels");
        let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");
        let xs: Vec<Elem<Gf256>> = (1..=n as u128)
            .map(|i| Elem::<Gf256>::from_index(i).expect("x"))
            .collect();
        let eval = EvaluationTable::from_apery_values(&alg, &xs, &[], od).expect("eval");
        let tbl = OrderTable::from_semigroup(&alg, od).expect("tbl");
        let checks = CheckMask::from_indices(n, &[0, 1, 2, 3, 4, 5, 6, 7]).expect("ch");
        let dec = matrix::Decoder::new(tbl, checks, eval, lim).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<Gf256>::ZERO; n];
        for (i, pos) in [2usize, 9, 17, 29].iter().enumerate() {
            elems[*pos] = Elem::<Gf256>::from_index((i as u128) + 1).expect("e");
        }
        let template = pack_word::<Gf256>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("matrix/wb_rs_gf256_n32_t4");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("hlp_wb_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }

    // 2. WB HLP on 2D Hyperbolic F_7^2 (n = 49, 10x10 table, d_FR = 7, t = 3)
    {
        let q = AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q");
        let mut pts = Vec::with_capacity(49);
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
        let dec = matrix::Decoder::new(tbl, checks, eval, lim).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<F7>::ZERO; 49];
        for (i, pos) in [1usize, 13, 27].iter().enumerate() {
            elems[*pos] = Elem::<F7>::from_index((i as u128) + 1).expect("e");
        }
        let template = pack_word::<F7>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("matrix/wb_hyperbolic_f7_n49_t3");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("hlp_wb_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }
}

criterion_group!(benches, bench_matrix);
criterion_main!(benches);
