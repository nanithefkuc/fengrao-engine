#![forbid(unsafe_code)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf64 = FiniteField<2, 6, BinaryPoly<0x43>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

fn hermitian_apery<F: FieldBuffer>(
    q0: usize,
    horizon: usize,
) -> (SemigroupAlgebra<F>, EvaluationTable<F>) {
    let od = OdLimits::default().with_max_horizon(horizon.max(4096));
    let sg = NumericalSemigroup::new(&[q0, q0 + 1], horizon, od).expect("sg");
    let one = Elem::<F>::ONE;
    let mut rels_storage: Vec<(usize, usize, Vec<AperyTerm<F>>)> = Vec::new();
    for r1 in 1..q0 {
        for r2 in r1..q0 {
            let s = r1 + r2;
            if s < q0 {
                rels_storage.push((r1, r2, vec![AperyTerm::new(s, 0, one)]));
            } else {
                // y^{q0} + y = x^{q0 + 1} => y^s = x^{q0+1} y^{s-q0} + y^{s-q0+1}
                let k_hi = q0 + 1;
                let r_hi = s - q0;
                let r_lo = s - q0 + 1;
                let mut terms = vec![AperyTerm::new(r_hi, k_hi, one)];
                if r_lo < q0 {
                    terms.push(AperyTerm::new(r_lo, 0, one));
                } else {
                    // r_lo == q0 => y^{q0} = x^{q0+1} + y
                    terms.push(AperyTerm::new(0, q0 + 1, one));
                    terms.push(AperyTerm::new(1, 0, one));
                }
                rels_storage.push((r1, r2, terms));
            }
        }
    }
    let rel_slices: Vec<(usize, usize, &[AperyTerm<F>])> = rels_storage
        .iter()
        .map(|(a, b, v)| (*a, *b, v.as_slice()))
        .collect();
    let rels = AperyRelations::<F>::new(&sg, &rel_slices, od).expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");

    // Collect all q0^3 affine rational points (x, y) with y^{q0} + y = x^{q0 + 1}.
    let q = q0 * q0;
    let mut xs = Vec::with_capacity(q0 * q);
    let mut ys = Vec::with_capacity(q0 * q);
    for xi in 0..q as u128 {
        let x = Elem::<F>::from_index(xi).expect("x");
        let mut x_q0p1 = Elem::<F>::ONE;
        for _ in 0..=q0 {
            x_q0p1 = x_q0p1.mul(x);
        }
        for yi in 0..q as u128 {
            let y = Elem::<F>::from_index(yi).expect("y");
            let mut y_q0 = Elem::<F>::ONE;
            for _ in 0..q0 {
                y_q0 = y_q0.mul(y);
            }
            if y_q0.add(y) == x_q0p1 {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    assert_eq!(xs.len(), q0 * q);
    let mut psi_rows: Vec<Vec<Elem<F>>> = Vec::with_capacity(q0 - 1);
    psi_rows.push(ys.clone());
    for r in 2..q0 {
        let prev = &psi_rows[r - 2];
        let cur: Vec<Elem<F>> = prev.iter().zip(ys.iter()).map(|(a, b)| a.mul(*b)).collect();
        psi_rows.push(cur);
    }
    let psi_slices: Vec<&[Elem<F>]> = psi_rows.iter().map(Vec::as_slice).collect();
    let eval = EvaluationTable::from_apery_values(&alg, &xs, &psi_slices, od).expect("eval");
    (alg, eval)
}

fn bench_semigroup(c: &mut Criterion) {
    let lim = Limits::default();

    // 1. Hermitian GF(16) (n = 64, g = 6, m = 24 => d_FR = 14, t = 6)
    {
        let (alg, eval) = hermitian_apery::<Gf16>(4, 24);
        let checks = CheckMask::contiguous(alg.horizon_count()).expect("ch");
        let dec = semigroup::Decoder::new(alg, checks, eval, lim).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<Gf16>::ZERO; 64];
        for (i, pos) in [3usize, 11, 22, 35, 48, 61].iter().enumerate() {
            elems[*pos] = Elem::<Gf16>::from_index((i as u128) + 1).expect("e");
        }
        let template = pack_word::<Gf16>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("semigroup/hermitian_gf16_n64_t6");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("apery_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }

    // 2. Hermitian GF(64) (n = 512, g = 28, m = 120 => d_FR ~ 66, t = 20)
    {
        let (alg, eval) = hermitian_apery::<Gf64>(8, 96);
        let checks = CheckMask::contiguous(alg.horizon_count()).expect("ch");
        let dec = semigroup::Decoder::new(alg, checks, eval, lim).expect("dec");
        let t_test = dec.max_errors().min(16);
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<Gf64>::ZERO; 512];
        for i in 0..t_test {
            elems[(i * 29 + 5) % 512] = Elem::<Gf64>::from_index((i as u128 % 60) + 1).expect("e");
        }
        let template = pack_word::<Gf64>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("semigroup/hermitian_gf64_n512_t16");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("apery_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }

    // 3. RS(255, 223) over GF(256) (t = 16)
    {
        let od = OdLimits::default();
        let n = 255;
        let m = 32;
        let sg = NumericalSemigroup::new(&[1], m, od).expect("sg");
        let rels = AperyRelations::<Gf256>::new(&sg, &[], od).expect("rels");
        let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");
        let checks = CheckMask::contiguous(m).expect("ch");
        let xs: Vec<Elem<Gf256>> = (1..=n as u128)
            .map(|i| Elem::<Gf256>::from_index(i).expect("x"))
            .collect();
        let eval = EvaluationTable::from_apery_values(&alg, &xs, &[], od).expect("eval");
        let dec = semigroup::Decoder::new(alg, checks, eval, lim).expect("dec");
        let mut ws = dec.workspace().expect("ws");
        let mut elems = vec![Elem::<Gf256>::ZERO; n];
        for i in 0..16usize {
            elems[i * 15 + 3] = Elem::<Gf256>::from_index((i as u128) + 1).expect("e");
        }
        let template = pack_word::<Gf256>(&elems);
        let mut word = template.clone();

        let mut group = c.benchmark_group("semigroup/rs_gf256_n255_t16");
        group.throughput(Throughput::Bytes(template.len() as u64));
        group.bench_function("apery_decode", |b| {
            b.iter(|| {
                word.copy_from_slice(&template);
                let out = dec.decode_into(&mut word, &mut ws).expect("ok");
                std::hint::black_box(out.error_count())
            });
        });
        group.finish();
    }
}

criterion_group!(benches, bench_semigroup);
criterion_main!(benches);
