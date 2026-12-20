#![forbid(unsafe_code)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fengrao_engine::monomial;
use fengrao_engine::params::Limits;
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use poly_ring::poly::MonomialOrder;

type F2 = FiniteField<2, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

fn bench_monomial(c: &mut Criterion) {
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. RM_2(1, 4) (n = 16, d_FR = 8, t = 3)
    {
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
        let checks = q.grid().reed_muller_check_mask(2).expect("rm");
        let dec = monomial::Decoder::new(q, checks, eval, lim).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<F2>::ZERO; 16];
        elems[0] = Elem::<F2>::ONE;
        elems[5] = Elem::<F2>::ONE;
        elems[14] = Elem::<F2>::ONE;
        let template = pack_word::<F2>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("monomial/rm2_1_4_n16_t3");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("sakata_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }

    // 2. 2D Hyperbolic code over F_7^2 (n = 49, d_FR = 9, t = 4)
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
        let checks = q.grid().hyperbolic_check_mask(9).expect("hyp");
        let dec = monomial::Decoder::new(q, checks, eval, lim).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<F7>::ZERO; 49];
        for (i, pos) in [1usize, 13, 27, 45].iter().enumerate() {
            elems[*pos] = Elem::<F7>::from_index((i as u128) + 1).expect("e");
        }
        let template = pack_word::<F7>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("monomial/hyperbolic_f7_n49_t4");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("sakata_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }
}

criterion_group!(benches, bench_monomial);
criterion_main!(benches);
