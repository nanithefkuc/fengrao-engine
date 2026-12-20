#![forbid(unsafe_code)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fengrao_engine::error::Error;
use fengrao_engine::outcome::DecodeReport;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::Polynomial as BinaryPoly;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::CheckMask;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

fn bench_batch(c: &mut Criterion) {
    let od = OdLimits::default();
    let lim = Limits::default();
    let one = Elem::<Gf16>::ONE;
    let q0 = 4usize;
    let sg = NumericalSemigroup::new(&[4, 5], 24, od).expect("sg");
    let mut rels_storage: Vec<(usize, usize, Vec<AperyTerm<Gf16>>)> = Vec::new();
    for r1 in 1..q0 {
        for r2 in r1..q0 {
            let s = r1 + r2;
            if s < q0 {
                rels_storage.push((r1, r2, vec![AperyTerm::new(s, 0, one)]));
            } else {
                let mut terms = vec![AperyTerm::new(s - q0, q0 + 1, one)];
                if s - q0 + 1 < q0 {
                    terms.push(AperyTerm::new(s - q0 + 1, 0, one));
                } else {
                    terms.push(AperyTerm::new(0, q0 + 1, one));
                    terms.push(AperyTerm::new(1, 0, one));
                }
                rels_storage.push((r1, r2, terms));
            }
        }
    }
    let rel_slices: Vec<(usize, usize, &[AperyTerm<Gf16>])> = rels_storage
        .iter()
        .map(|(a, b, v)| (*a, *b, v.as_slice()))
        .collect();
    let rels = AperyRelations::<Gf16>::new(&sg, &rel_slices, od).expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");

    let mut xs = Vec::with_capacity(64);
    let mut ys = Vec::with_capacity(64);
    for xi in 0..16u128 {
        let x = Elem::<Gf16>::from_index(xi).expect("x");
        let x5 = x.mul(x).mul(x).mul(x).mul(x);
        for yi in 0..16u128 {
            let y = Elem::<Gf16>::from_index(yi).expect("y");
            let y4 = y.mul(y).mul(y).mul(y);
            if y4.add(y) == x5 {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    let y2: Vec<Elem<Gf16>> = ys.iter().map(|y| y.mul(*y)).collect();
    let y3: Vec<Elem<Gf16>> = y2.iter().zip(ys.iter()).map(|(a, b)| a.mul(*b)).collect();
    let eval = EvaluationTable::from_apery_values(&alg, &xs, &[&ys, &y2, &y3], od).expect("eval");
    let checks = CheckMask::contiguous(alg.horizon_count()).expect("ch");
    let dec = semigroup::Decoder::new(alg, checks, eval, lim).expect("dec");

    const BATCH: usize = 32;
    let templates: Vec<Vec<u8>> = (0..BATCH)
        .map(|frame| {
            let mut elems = vec![Elem::<Gf16>::ZERO; 64];
            for k in 0..6usize {
                let pos = (frame * 7 + k * 11) % 64;
                elems[pos] = Elem::<Gf16>::from_index(((frame + k) as u128 % 15) + 1).expect("e");
            }
            pack_word::<Gf16>(&elems)
        })
        .collect();
    let mut words_storage = templates.clone();
    let mut workspaces: Vec<_> = (0..BATCH).map(|_| dec.workspace().expect("ws")).collect();
    let mut results: Vec<Result<DecodeReport, Error>> = vec![Err(Error::DecodingFailed); BATCH];

    let mut group = c.benchmark_group("batch/hermitian_gf16_n64_t6_x32");
    group.throughput(Throughput::Bytes((BATCH * 64) as u64));
    group.bench_function("seq_32", |b| {
        b.iter(|| {
            for (dst, src) in words_storage.iter_mut().zip(templates.iter()) {
                dst.copy_from_slice(src);
            }
            let mut slices: Vec<&mut [u8]> =
                words_storage.iter_mut().map(Vec::as_mut_slice).collect();
            dec.decode_batch_into(&mut slices, &mut workspaces, &mut results);
            std::hint::black_box(&results);
        });
    });

    #[cfg(feature = "parallel")]
    group.bench_function("par_32", |b| {
        b.iter(|| {
            for (dst, src) in words_storage.iter_mut().zip(templates.iter()) {
                dst.copy_from_slice(src);
            }
            let mut slices: Vec<&mut [u8]> =
                words_storage.iter_mut().map(Vec::as_mut_slice).collect();
            dec.decode_batch_par_into(&mut slices, &mut workspaces, &mut results);
            std::hint::black_box(&results);
        });
    });

    group.finish();
}

criterion_group!(benches, bench_batch);
criterion_main!(benches);
