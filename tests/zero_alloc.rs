//! Zero steady-state heap allocation verification across all three engines (`A4`).
//!
//! Uses a global atomic counting allocator (serialized via `TEST_GUARD`) so
//! allocations on BOTH the calling thread and Rayon worker threads (under
//! `--features parallel`) are accounted for (`C11`, Astra R2 §7).

#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use fengrao_engine::error::Error;
use fengrao_engine::matrix;
use fengrao_engine::monomial;
use fengrao_engine::params::Limits;
use fengrao_engine::semigroup;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits as OdLimits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;

type Gf8 = FiniteField<2, 8, BinaryPoly<AES>>;
type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;
type CellSpec<'a, F> = Option<(usize, Elem<F>, &'a [(u32, Elem<F>)])>;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_GUARD: Mutex<()> = Mutex::new(());

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::alloc` guarantees `layout` has nonzero size and valid
        // power-of-two alignment, and callers treat a null return as allocation failure.
        // THUS: Forwarding `layout` unchanged to `std::alloc::System::alloc` is sound.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::dealloc` requires `ptr` to have been allocated by
        // `Self::alloc` (which delegates directly to `System.alloc`) with `layout`.
        // THUS: Forwarding `(ptr, layout)` unchanged to `std::alloc::System::dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_global_allocs(_guard: &MutexGuard<'_, ()>, mut f: impl FnMut()) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

fn warm_field<F: FieldBuffer>() {
    let _ = std::hint::black_box(fgf::backend_for::<F>());
    let mut dst = [0u8; 32];
    let a = [0u8; 32];
    let b = [0u8; 32];
    let c = [Elem::<F>::ONE];
    let offs = [0u32];
    let rows: [&[u8]; 1] = [&a[..F::BYTES]];
    let mut elems = [Elem::<F>::ZERO];
    let _ = std::hint::black_box(ops::dot_product::<F>(&a[..F::BYTES], &b[..F::BYTES]));
    ops::mul_into_gather::<F>(&mut dst[..F::BYTES], &c, &rows);
    ops::mul_add_gather::<F>(&mut dst[..F::BYTES], &c, &rows);
    ops::mul_into_gather_offsets::<F>(&mut dst[..F::BYTES], &c, &offs, &a[..F::BYTES]);
    ops::mul_add_gather_offsets::<F>(&mut dst[..F::BYTES], &c, &offs, &a[..F::BYTES]);
    ops::mul_elementwise_into::<F>(&mut dst[..F::BYTES], &a[..F::BYTES], &b[..F::BYTES]);
    ops::mul_add::<F>(&mut dst[..F::BYTES], Elem::<F>::ONE, &a[..F::BYTES]);
    ops::mul_assign::<F>(&mut dst[..F::BYTES], Elem::<F>::ONE);
    ops::pack::<F>(&mut dst[..F::BYTES], &elems);
    ops::unpack::<F>(&mut elems, &a[..F::BYTES]);
    let _ = std::hint::black_box(ops::is_equal::<F>(&a[..F::BYTES], &b[..F::BYTES]));
}

#[cfg(feature = "parallel")]
fn warm_rayon() {
    rayon::broadcast(|_| {
        std::hint::black_box(());
    });
}

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut out, elems);
    out
}

fn rs_eval<F: FieldBuffer>(n: usize, horizon: usize) -> EvaluationTable<F> {
    let pts: Vec<Elem<F>> = (0..n)
        .map(|i| Elem::<F>::from_index(i as u128).expect("pt"))
        .collect();
    let mut rows: Vec<Vec<Elem<F>>> = Vec::with_capacity(horizon);
    for deg in 0..horizon {
        let mut row = Vec::with_capacity(n);
        for &p in &pts {
            let mut v = Elem::<F>::ONE;
            for _ in 0..deg {
                v = v.mul(p);
            }
            row.push(v);
        }
        rows.push(row);
    }
    let slices: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
    EvaluationTable::from_rows(&slices, OdLimits::default()).expect("rs eval")
}

#[test]
fn semigroup_apery_and_csr_steady_state_zero_alloc_and_alternating_buckets() {
    let guard = TEST_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    warm_field::<Gf8>();
    let od = OdLimits::default();
    let lim = Limits::default();

    // 1. Alternating solver ladder buckets: 4, 32, 64, 65, 100, 127, 128, 129
    // Use RS(n = 200, d_FR = 131 => max_erasures = 130, covering up to 129!)
    let n = 200;
    let m = 130;
    let sg = NumericalSemigroup::new(&[1], m, od).expect("sg");
    let rels = AperyRelations::<Gf8>::new(&sg, &[], od).expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, od).expect("alg");
    let checks = CheckMask::contiguous(m).expect("checks");
    let eval = rs_eval::<Gf8>(n, m);

    let dec = semigroup::Decoder::new(alg.clone(), checks.clone(), eval.clone(), lim).expect("dec");
    let mut ws = dec.workspace().expect("ws");
    let comp = semigroup::Completer::new(alg.clone(), checks.clone(), lim).expect("comp");
    let mut cws = comp.workspace().expect("cws");

    // Pre-build test words & erased slices OUTSIDE the tracked window.
    let bucket_sizes = [4usize, 32, 64, 65, 100, 127, 128, 129];
    let erased_sets: Vec<Vec<usize>> = bucket_sizes.iter().map(|&k| (0..k).collect()).collect();
    let mut words: Vec<Vec<u8>> = bucket_sizes
        .iter()
        .map(|&k| {
            let mut elems = vec![Elem::<Gf8>::ZERO; n];
            for (idx, slot) in elems.iter_mut().take(k).enumerate() {
                *slot = Elem::<Gf8>::from_index((idx as u128 % 250) + 1).expect("e");
            }
            pack_word::<Gf8>(&elems)
        })
        .collect();
    // Mixed error+erasure word (t = 3, rho = 4) and out-of-radius failure word (t = 80).
    let mut mixed_elems = vec![Elem::<Gf8>::ZERO; n];
    for p in [0usize, 1, 2, 3, 50, 99, 150] {
        mixed_elems[p] = Elem::<Gf8>::from_index((p as u128 % 200) + 1).expect("e");
    }
    let mut mixed_word = pack_word::<Gf8>(&mixed_elems);
    let mixed_erased = [0usize, 1, 2, 3];

    let mut fail_elems = vec![Elem::<Gf8>::ZERO; n];
    for (p, slot) in fail_elems.iter_mut().enumerate().take(80) {
        *slot = Elem::<Gf8>::from_index((p as u128) + 1).expect("e");
    }
    let mut fail_word = pack_word::<Gf8>(&fail_elems);
    let mut syn_buf = vec![Elem::<Gf8>::ZERO; m];
    for (i, slot) in syn_buf.iter_mut().enumerate() {
        *slot = ops::dot_product::<Gf8>(eval.basis_row(i), &mixed_word);
    }

    // Batch pre-allocated slices (2 frames).
    let mut b0 = mixed_word.clone();
    let mut b1 = mixed_word.clone();
    let mut bws = [dec.workspace().expect("ws0"), dec.workspace().expect("ws1")];
    let mut bres = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];

    #[cfg(feature = "parallel")]
    {
        warm_rayon();
        // Warm Rayon global thread pool once before measuring steady-state allocations.
        let mut warm_b0 = mixed_word.clone();
        let mut warm_b1 = mixed_word.clone();
        let mut warm_words: [&mut [u8]; 2] = [&mut warm_b0, &mut warm_b1];
        let mut warm_res = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];
        dec.decode_batch_par_into(&mut warm_words, &mut bws, &mut warm_res);
    }

    let allocs = count_global_allocs(&guard, || {
        // Completer completion & synthesis
        let _ = comp
            .complete_syndromes_into(&syn_buf, &mut cws)
            .expect("comp");
        let _ = comp.synthesize_into(&syn_buf, &mut cws).expect("synth");
        let _ = dec
            .complete_syndromes_into(&syn_buf, &mut ws)
            .expect("dcomp");
        let _ = dec.synthesize_into(&syn_buf, &mut ws).expect("dsynth");

        // Alternating bucket sizes without intermediate warmup!
        for (word, erased) in words.iter_mut().zip(erased_sets.iter()) {
            let out = dec
                .decode_with_erasures_into(word, erased, &mut ws)
                .expect("bucket decode");
            assert_eq!(out.erasures(), erased.len());
        }

        // Mixed error+erasure, syndrome-only, failure + reuse!
        let _ = dec
            .decode_syndromes_with_erasures_into(&syn_buf, &mixed_erased, &mut ws)
            .expect("syn decode");
        assert!(matches!(
            dec.decode_into(&mut fail_word, &mut ws),
            Err(Error::DecodingFailed)
        ));
        let out = dec
            .decode_with_erasures_into(&mut mixed_word, &mixed_erased, &mut ws)
            .expect("reuse after failure");
        assert_eq!(out.unflagged_errors(), 3);

        // Sequential batch + batch with erasures
        {
            let mut bw: [&mut [u8]; 2] = [&mut b0, &mut b1];
            dec.decode_batch_into(&mut bw, &mut bws, &mut bres);
            assert!(bres[0].is_ok() && bres[1].is_ok());
        }
        {
            let er: [&[usize]; 2] = [&mixed_erased, &mixed_erased];
            let mut bw: [&mut [u8]; 2] = [&mut b0, &mut b1];
            dec.decode_batch_with_erasures_into(&mut bw, &er, &mut bws, &mut bres);
            assert!(bres[0].is_ok() && bres[1].is_ok());
        }

        #[cfg(feature = "parallel")]
        {
            let mut bw: [&mut [u8]; 2] = [&mut b0, &mut b1];
            dec.decode_batch_par_into(&mut bw, &mut bws, &mut bres);
            assert!(bres[0].is_ok() && bres[1].is_ok());

            let er: [&[usize]; 2] = [&mixed_erased, &mixed_erased];
            let mut bw2: [&mut [u8]; 2] = [&mut b0, &mut b1];
            dec.decode_batch_with_erasures_par_into(&mut bw2, &er, &mut bws, &mut bres);
            assert!(bres[0].is_ok() && bres[1].is_ok());
        }
    });
    assert_eq!(
        allocs, 0,
        "semigroup Apéry steady-state performed {allocs} heap allocations"
    );

    // 2. General CSR semigroup mode (Hermitian <2, 3> over GF(4))
    warm_field::<Gf4>();
    let one = Elem::<Gf4>::ONE;
    let sg_h = NumericalSemigroup::new(&[2, 3], 12, od).expect("sg h");
    let rels_h = AperyRelations::<Gf4>::new(
        &sg_h,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 3, one), AperyTerm::new(1, 0, one)],
        )],
        od,
    )
    .expect("rels h");
    let alg_h = SemigroupAlgebra::from_apery(sg_h, rels_h, od)
        .expect("alg h")
        .to_general_algebra(od)
        .expect("csr");
    let checks_h = CheckMask::from_indices(12, &[0, 1, 2, 3, 4, 5, 6]).expect("ch");
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for x_i in 0..4u128 {
        let x = Elem::<Gf4>::from_index(x_i).expect("x");
        let x3 = x.mul(x).mul(x);
        for y_i in 0..4u128 {
            let y = Elem::<Gf4>::from_index(y_i).expect("y");
            if y.mul(y).add(y) == x3 {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    let alg_ap = SemigroupAlgebra::from_apery(
        NumericalSemigroup::new(&[2, 3], 12, od).expect("sg"),
        AperyRelations::<Gf4>::new(
            &NumericalSemigroup::new(&[2, 3], 12, od).expect("sg2"),
            &[(
                1,
                1,
                &[AperyTerm::new(0, 3, one), AperyTerm::new(1, 0, one)],
            )],
            od,
        )
        .expect("rels"),
        od,
    )
    .expect("ap");
    let eval_h = EvaluationTable::from_apery_values(&alg_ap, &xs, &[&ys], od).expect("eval h");
    let dec_csr = semigroup::Decoder::new(alg_h, checks_h, eval_h, lim).expect("csr dec");
    let mut ws_csr = dec_csr.workspace().expect("csr ws");
    let mut w_csr = pack_word::<Gf4>(&[
        Elem::<Gf4>::ZERO,
        one,
        Elem::<Gf4>::ZERO,
        Elem::<Gf4>::from_index(2).expect("e"),
        Elem::<Gf4>::ZERO,
        Elem::<Gf4>::ZERO,
        Elem::<Gf4>::ZERO,
        Elem::<Gf4>::ZERO,
    ]);
    let allocs_csr = count_global_allocs(&guard, || {
        let out = dec_csr
            .decode_with_erasures_into(&mut w_csr, &[1], &mut ws_csr)
            .expect("csr decode");
        assert_eq!(out.positions(), &[1, 3]);
    });
    assert_eq!(
        allocs_csr, 0,
        "semigroup CSR steady-state performed {allocs_csr} heap allocations"
    );
}

#[test]
fn monomial_and_matrix_steady_state_zero_alloc() {
    let guard = TEST_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    warm_field::<F5>();
    warm_field::<F7>();
    let od = OdLimits::default();
    let lim = Limits::default();

    // Monomial + Matrix WB over F_7^2 (10x10 prefix, genuine unknown stages with d_FR >= 7)
    let q = AffineQuotient::<F7, 2>::field_equations(MonomialOrder::GradedLex, od).expect("q");
    let mut pts = Vec::new();
    for x in 0..7u128 {
        for y in 0..7u128 {
            pts.push([
                Elem::<F7>::from_index(x).expect("x"),
                Elem::<F7>::from_index(y).expect("y"),
            ]);
        }
    }
    let eval_m = EvaluationTable::from_affine_points(&q, &pts, od).expect("eval m");
    let tbl_wb = OrderTable::from_quotient_with_shape(&q, 10, 10, 49, od).expect("tbl wb");
    let known_m: Vec<usize> = (0..49).filter(|&u| tbl_wb.nu(u) < 7).collect();
    let checks_m = CheckMask::from_indices(49, &known_m).expect("hyp");
    assert!(checks_m.check_count() < checks_m.horizon());
    let mon_comp = monomial::Completer::new(q.clone(), checks_m.clone(), lim).expect("mon comp");
    let mut mon_cws = mon_comp.workspace().expect("mon cws");
    let mon_dec =
        monomial::Decoder::new(q.clone(), checks_m.clone(), eval_m.clone(), lim).expect("mon dec");
    let mut mon_ws = mon_dec.workspace().expect("mon ws");

    let mut m_elems = vec![Elem::<F7>::ZERO; 49];
    m_elems[1] = Elem::<F7>::from_index(2).expect("e");
    m_elems[11] = Elem::<F7>::from_index(3).expect("e");
    m_elems[22] = Elem::<F7>::from_index(4).expect("e");
    let mut m_word = pack_word::<F7>(&m_elems);
    let m_syn: Vec<Elem<F7>> = checks_m
        .known_indices()
        .iter()
        .map(|&idx| ops::dot_product::<F7>(eval_m.basis_row(idx), &m_word))
        .collect();
    let mut m_b0 = m_word.clone();
    let mut m_b1 = m_word.clone();
    let mut m_bws = [
        mon_dec.workspace().expect("m0"),
        mon_dec.workspace().expect("m1"),
    ];
    let mut m_bres = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];

    // Matrix WB (from quotient) + WWB + direct reconstruction fallback (Astra R2 4x4)
    let mat_comp = matrix::Completer::new(tbl_wb.clone(), checks_m.clone(), lim).expect("mat comp");
    let mut mat_cws = mat_comp.workspace().expect("mat cws");
    let mat_wb = matrix::Decoder::new(tbl_wb, checks_m, eval_m, lim).expect("mat wb");
    let mut mat_wb_ws = mat_wb.workspace().expect("mat wb ws");
    let mut w_wb = m_word.clone();

    // Astra R2 4x4 non-separating table rows (exercises direct `recon_ple` fallback!)
    let one = Elem::<F5>::ONE;
    let two = Elem::<F5>::from_index(2).expect("2");
    let four = Elem::<F5>::from_index(4).expect("4");
    let z = Elem::<F5>::ZERO;
    let cells: Vec<CellSpec<'_, F5>> = vec![
        Some((0, one, &[])),
        Some((1, one, &[])),
        Some((2, one, &[])),
        Some((1, one, &[])),
        Some((2, one, &[])),
        None,
        Some((2, one, &[])),
        None,
        None,
    ];
    let tbl_fb = OrderTable::from_cells(3, 3, 4, &cells, od).expect("tbl fb");
    let eval_fb = EvaluationTable::from_rows(
        &[
            &[one, one, one, one],
            &[z, z, one, two],
            &[z, z, one, four],
            &[z, one, z, z],
        ],
        od,
    )
    .expect("eval fb");
    let ch_fb = CheckMask::from_indices(4, &[0, 1, 3]).expect("ch fb");
    let mat_fb = matrix::Decoder::new(tbl_fb, ch_fb, eval_fb, lim).expect("mat fb");
    let mut mat_fb_ws = mat_fb.workspace().expect("mat fb ws");
    let mut w_fb = pack_word::<F5>(&[z, two, z, z]);

    // WWB 4x4 (Astra C2)
    let wwb_cells: Vec<CellSpec<'_, F5>> = vec![
        Some((0, one, &[])),
        Some((1, one, &[])),
        Some((2, one, &[])),
        Some((3, one, &[])),
        None,
        Some((2, one, &[])),
        Some((3, one, &[])),
        None,
        None,
        Some((3, one, &[])),
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let tbl_wwb = OrderTable::from_cells(4, 4, 4, &wwb_cells, od).expect("wwb");
    let eval_wwb = rs_eval::<F5>(4, 4);
    let ch_wwb = CheckMask::from_indices(4, &[0, 1, 2]).expect("ch wwb");
    let mat_wwb = matrix::Decoder::new(tbl_wwb, ch_wwb, eval_wwb, lim).expect("mat wwb");
    let mut mat_wwb_ws = mat_wwb.workspace().expect("mat wwb ws");
    let mut w_wwb = pack_word::<F5>(&[z, one, z, z]);

    #[cfg(feature = "parallel")]
    {
        warm_rayon();
        let mut wb0 = m_word.clone();
        let mut wb1 = m_word.clone();
        let mut ww: [&mut [u8]; 2] = [&mut wb0, &mut wb1];
        let mut wr = [Err(Error::DecodingFailed), Err(Error::DecodingFailed)];
        mon_dec.decode_batch_par_into(&mut ww, &mut m_bws, &mut wr);
    }

    assert_eq!(
        count_global_allocs(&guard, || {
            let _ = mon_comp
                .complete_syndromes_into(&m_syn, &mut mon_cws)
                .expect("mc_c");
            let _ = mon_comp
                .synthesize_into(&m_syn, &mut mon_cws)
                .expect("ms_c");
        }),
        0,
        "monomial::Completer allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            let _ = mon_dec
                .complete_syndromes_into(&m_syn, &mut mon_ws)
                .expect("mc");
            let _ = mon_dec.synthesize_into(&m_syn, &mut mon_ws).expect("ms");
            let out_m = mon_dec
                .decode_with_erasures_into(&mut m_word, &[1], &mut mon_ws)
                .expect("mon dec");
            assert_eq!(out_m.positions(), &[1, 11, 22]);
        }),
        0,
        "monomial::Decoder allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            let mut bw: [&mut [u8]; 2] = [&mut m_b0, &mut m_b1];
            mon_dec.decode_batch_into(&mut bw, &mut m_bws, &mut m_bres);
            assert!(m_bres[0].is_ok() && m_bres[1].is_ok());
        }),
        0,
        "monomial::Decoder sequential batch allocated"
    );
    #[cfg(feature = "parallel")]
    assert_eq!(
        count_global_allocs(&guard, || {
            let mut bw: [&mut [u8]; 2] = [&mut m_b0, &mut m_b1];
            mon_dec.decode_batch_par_into(&mut bw, &mut m_bws, &mut m_bres);
            assert!(m_bres[0].is_ok() && m_bres[1].is_ok());
        }),
        0,
        "monomial::Decoder parallel batch allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            let _ = mat_comp
                .complete_syndromes_into(&m_syn, &mut mat_cws)
                .expect("mat comp");
        }),
        0,
        "matrix::Completer allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            let out_wb = mat_wb
                .decode_with_erasures_into(&mut w_wb, &[1], &mut mat_wb_ws)
                .expect("mat wb dec");
            assert_eq!(out_wb.positions(), &[1, 11, 22]);
        }),
        0,
        "matrix::Decoder WB allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            let out_fb = mat_fb
                .decode_into(&mut w_fb, &mut mat_fb_ws)
                .expect("fb dec");
            assert_eq!(out_fb.positions(), &[1]);
        }),
        0,
        "matrix::Decoder direct recon fallback allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            let out_wwb = mat_wwb
                .decode_into(&mut w_wwb, &mut mat_wwb_ws)
                .expect("wwb dec");
            assert_eq!(out_wwb.positions(), &[1]);
        }),
        0,
        "matrix::Decoder WWB allocated"
    );
}
