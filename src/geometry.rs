//! Checked sizing, fallible allocation helpers, and shared `E3` preflight guards.

use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer};

use crate::error::Error;
use crate::params::Limits;

#[inline]
pub(crate) fn checked_add(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

#[inline]
pub(crate) fn checked_mul(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::GeometryOverflow { resource })
}

/// Estimate byte size `count * size_of::<T>()` with overflow checking.
#[inline]
pub(crate) fn vec_bytes<T>(count: usize, resource: &'static str) -> Result<usize, Error> {
    checked_mul(count, size_of::<T>(), resource)
}

/// Fallibly allocate an empty `Vec<T>` with exact capacity `cap`.
pub(crate) fn try_reserve_vec<T>(cap: usize, resource: &'static str) -> Result<Vec<T>, Error> {
    let bytes = vec_bytes::<T>(cap, resource)?;
    let mut v = Vec::new();
    if cap > 0 {
        v.try_reserve_exact(cap)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(v)
}

/// Fallibly allocate a `Vec<T>` initialized with `len` copies of `elem`.
pub(crate) fn try_vec_with_elem<T: Clone>(
    elem: T,
    len: usize,
    resource: &'static str,
) -> Result<Vec<T>, Error> {
    let mut v = try_reserve_vec(len, resource)?;
    v.resize(len, elem);
    Ok(v)
}

/// Accumulate workspace byte budget against `limits.max_workspace_bytes()`.
#[inline]
pub(crate) fn charge_bytes(
    total: &mut usize,
    add: usize,
    resource: &'static str,
    limits: Limits,
) -> Result<(), Error> {
    let next = checked_add(*total, add, resource)?;
    limits.check_workspace_bytes(resource, next)?;
    *total = next;
    Ok(())
}

/// Physical erasure capacity `min(point_count, designed_distance - 1)`.
#[inline]
#[must_use]
pub(crate) const fn max_erasures_cap(point_count: usize, designed_distance: usize) -> usize {
    let cap = designed_distance.saturating_sub(1);
    if cap < point_count { cap } else { point_count }
}

/// Maximum decodable unflagged errors given `erasures` erased coordinates,
/// or `None` when `erasures > max_erasures_cap(point_count, designed_distance)`.
#[inline]
#[must_use]
pub(crate) const fn max_errors_for_erasures_cap(
    point_count: usize,
    designed_distance: usize,
    erasures: usize,
) -> Option<usize> {
    let max_er = max_erasures_cap(point_count, designed_distance);
    if erasures > max_er {
        return None;
    }
    let half = designed_distance.saturating_sub(1).saturating_sub(erasures) / 2;
    let rem = point_count - erasures;
    Some(if half < rem { half } else { rem })
}

/// Validate `known_syndromes.len() == expected` (`E3` panic).
#[inline]
#[track_caller]
pub(crate) fn assert_known_len<F: FieldBuffer>(op: &str, known: &[Elem<F>], expected: usize) {
    assert_eq!(
        known.len(),
        expected,
        "{op}: expected {expected} known syndromes, got {}",
        known.len()
    );
}

/// Validate `word.len() == point_count * F::BYTES` (`E3` panic).
#[inline]
#[track_caller]
pub(crate) fn assert_word_len<F: FieldBuffer>(op: &str, word: &[u8], point_count: usize) {
    let expected = point_count * F::BYTES;
    assert_eq!(
        word.len(),
        expected,
        "{op}: expected word byte length {expected} ({point_count} symbols * {} bytes), got {}",
        F::BYTES,
        word.len()
    );
}

/// Validate all erasure positions are `< point_count` and pairwise distinct (`E3` panic),
/// using caller-owned `seen_bits` (`ceil(point_count / 64)` words) with zero allocation.
///
/// Clears every touched bit before returning so `seen_bits` stays all-zero even on error
/// paths (when called without panicking).
#[track_caller]
pub(crate) fn validate_erasures_e3(
    op: &str,
    erased: &[usize],
    point_count: usize,
    seen_bits: &mut [u64],
) {
    for (idx, &pos) in erased.iter().enumerate() {
        if pos >= point_count {
            for &prev in &erased[..idx] {
                seen_bits[prev >> 6] &= !(1u64 << (prev & 63));
            }
            panic!(
                "{op}: erasure coordinate {pos} at index {idx} out of bounds for point_count {point_count}"
            );
        }
        let word = pos >> 6;
        let mask = 1u64 << (pos & 63);
        if (seen_bits[word] & mask) != 0 {
            for &prev in &erased[..idx] {
                seen_bits[prev >> 6] &= !(1u64 << (prev & 63));
            }
            panic!("{op}: duplicate erasure coordinate {pos} at index {idx}");
        }
        seen_bits[word] |= mask;
    }
    for &pos in erased {
        seen_bits[pos >> 6] &= !(1u64 << (pos & 63));
    }
}

/// Validate `erased` without needing a preallocated bitset (used for upfront batch
/// `E3` preflight across arbitrary batch sizes where `words[i]` must remain untouched
/// if frame `j > i` has invalid erasures). Uses `workspaces[i]`'s own `seen_bits`!
#[inline]
pub(crate) const fn bitset_words(bits: usize) -> usize {
    bits.div_ceil(64)
}
