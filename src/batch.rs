//! Shared transactional batch and optional Rayon-parallel batch dispatch (`C9.3`).

use fgf::FieldBuffer;

use crate::error::Error;
use crate::geometry::{assert_word_len, validate_erasures_e3};
use crate::identity::{EngineToken, assert_same_token};
use crate::outcome::DecodeReport;

/// Upfront `E3` preflight for `decode_batch[_par]_into` before mutating any frame.
#[track_caller]
pub(crate) fn preflight_batch<F: FieldBuffer, W>(
    op: &str,
    expected_token: &EngineToken,
    point_count: usize,
    words: &[&mut [u8]],
    workspaces: &[W],
    results: &[Result<DecodeReport, Error>],
    token_of: impl Fn(&W) -> &EngineToken,
) {
    assert_eq!(
        words.len(),
        workspaces.len(),
        "{op}: words length {} differs from workspaces length {}",
        words.len(),
        workspaces.len()
    );
    assert_eq!(
        words.len(),
        results.len(),
        "{op}: words length {} differs from results length {}",
        words.len(),
        results.len()
    );
    for (idx, (word, ws)) in words.iter().zip(workspaces.iter()).enumerate() {
        assert_word_len::<F>(op, word, point_count);
        assert!(
            expected_token.same(token_of(ws)),
            "{op}: workspace at batch index {idx} does not belong to this decoder instance"
        );
    }
    let _ = assert_same_token;
}

/// Upfront `E3` preflight for `decode_batch_with_erasures[_par]_into` before mutating any frame.
#[track_caller]
pub(crate) fn preflight_batch_with_erasures<F: FieldBuffer, W>(
    op: &str,
    expected_token: &EngineToken,
    point_count: usize,
    words: &[&mut [u8]],
    erasures: &[&[usize]],
    workspaces: &mut [W],
    results: &[Result<DecodeReport, Error>],
    token_of: impl Fn(&W) -> &EngineToken,
    seen_bits_of: impl Fn(&mut W) -> &mut [u64],
) {
    assert_eq!(
        words.len(),
        erasures.len(),
        "{op}: words length {} differs from erasures length {}",
        words.len(),
        erasures.len()
    );
    assert_eq!(
        words.len(),
        workspaces.len(),
        "{op}: words length {} differs from workspaces length {}",
        words.len(),
        workspaces.len()
    );
    assert_eq!(
        words.len(),
        results.len(),
        "{op}: words length {} differs from results length {}",
        words.len(),
        results.len()
    );
    for (idx, ((word, erased), ws)) in words
        .iter()
        .zip(erasures.iter())
        .zip(workspaces.iter_mut())
        .enumerate()
    {
        assert_word_len::<F>(op, word, point_count);
        assert!(
            expected_token.same(token_of(ws)),
            "{op}: workspace at batch index {idx} does not belong to this decoder instance"
        );
        validate_erasures_e3(op, erased, point_count, seen_bits_of(ws));
    }
}

/// Execute sequential batch decoding after upfront preflight.
pub(crate) fn execute_batch_seq<W>(
    words: &mut [&mut [u8]],
    workspaces: &mut [W],
    results: &mut [Result<DecodeReport, Error>],
    decode_one: impl Fn(&mut [u8], &mut W) -> Result<DecodeReport, Error>,
) {
    for ((word, ws), res) in words
        .iter_mut()
        .zip(workspaces.iter_mut())
        .zip(results.iter_mut())
    {
        *res = decode_one(word, ws);
    }
}

/// Execute sequential batch erasure+error decoding after upfront preflight.
pub(crate) fn execute_batch_with_erasures_seq<W>(
    words: &mut [&mut [u8]],
    erasures: &[&[usize]],
    workspaces: &mut [W],
    results: &mut [Result<DecodeReport, Error>],
    decode_one: impl Fn(&mut [u8], &[usize], &mut W) -> Result<DecodeReport, Error>,
) {
    for (((word, erased), ws), res) in words
        .iter_mut()
        .zip(erasures.iter())
        .zip(workspaces.iter_mut())
        .zip(results.iter_mut())
    {
        *res = decode_one(word, erased, ws);
    }
}

/// Execute Rayon-parallel batch decoding after upfront preflight.
#[cfg(feature = "parallel")]
pub(crate) fn execute_batch_par<W: Send>(
    words: &mut [&mut [u8]],
    workspaces: &mut [W],
    results: &mut [Result<DecodeReport, Error>],
    decode_one: impl Fn(&mut [u8], &mut W) -> Result<DecodeReport, Error> + Sync,
) {
    use rayon::prelude::*;
    words
        .par_iter_mut()
        .zip(workspaces.par_iter_mut())
        .zip(results.par_iter_mut())
        .for_each(|((word, ws), res)| {
            *res = decode_one(word, ws);
        });
}

/// Execute Rayon-parallel batch erasure+error decoding after upfront preflight.
#[cfg(feature = "parallel")]
pub(crate) fn execute_batch_with_erasures_par<W: Send>(
    words: &mut [&mut [u8]],
    erasures: &[&[usize]],
    workspaces: &mut [W],
    results: &mut [Result<DecodeReport, Error>],
    decode_one: impl Fn(&mut [u8], &[usize], &mut W) -> Result<DecodeReport, Error> + Sync,
) {
    use rayon::prelude::*;
    words
        .par_iter_mut()
        .zip(erasures.par_iter())
        .zip(workspaces.par_iter_mut())
        .zip(results.par_iter_mut())
        .for_each(|(((word, erased), ws), res)| {
            *res = decode_one(word, erased, ws);
        });
}
