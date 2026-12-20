# Unsafe Residue Ledger — `fengrao-engine`

`fengrao-engine` enforces `#![forbid(unsafe_code)]` across the entire library
(`src/`), benchmark suite (`benches/`), and every integration test except
`tests/zero_alloc.rs`. All finite-field SIMD kernels live in `fgf` (`X2`),
dense linear algebra (`Ple`) in `gfm`, polynomial arithmetic in `poly-ring`,
and order-domain structures in `order-domain`.

## Test-Only Residue

| File | Item | Purpose & Safety Proof |
| --- | --- | --- |
| `tests/zero_alloc.rs` | `CountingAllocator` (`#[allow(unsafe_code)]`) | Global `GlobalAlloc` wrapper forwarding `alloc`/`dealloc` directly to `std::alloc::System` with unchanged `(ptr, layout)` while incrementing a global atomic counter for steady-state zero-allocation verification across single-threaded and Rayon parallel hot paths (`A4`). |
