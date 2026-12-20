//! Shared syndrome-completion and bounded-distance decoding outcome types.

use core::fmt;

use fgf::{Elem, FieldBuffer};

/// Borrowed result of syndrome completion over an order domain.
///
/// Completion is conditional on the low-rank / radius hypothesis: without
/// evaluation points, a completer cannot certify that a sparse error word
/// realizes the completed syndrome sequence.
pub struct Completion<'a, F: FieldBuffer> {
    syndromes: &'a [Elem<F>],
    footprint_indices: &'a [usize],
}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: FieldBuffer> Clone for Completion<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer> Copy for Completion<'_, F> {}

impl<F: FieldBuffer> PartialEq for Completion<'_, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.syndromes == other.syndromes && self.footprint_indices == other.footprint_indices
    }
}

impl<F: FieldBuffer> Eq for Completion<'_, F> {}

impl<F: FieldBuffer> fmt::Debug for Completion<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Completion")
            .field("syndromes_len", &self.syndromes.len())
            .field("footprint_indices", &self.footprint_indices)
            .finish()
    }
}

impl<'a, F: FieldBuffer> Completion<'a, F> {
    #[inline]
    pub(crate) const fn new(syndromes: &'a [Elem<F>], footprint_indices: &'a [usize]) -> Self {
        Self {
            syndromes,
            footprint_indices,
        }
    }

    /// Completed syndrome sequence in canonical basis order (`0..completion_len`).
    #[inline]
    #[must_use]
    pub const fn syndromes(&self) -> &'a [Elem<F>] {
        self.syndromes
    }

    /// Number of completed syndromes in [`Self::syndromes`].
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.syndromes.len()
    }

    /// Returns `true` when [`Self::syndromes`] is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.syndromes.is_empty()
    }

    /// Strictly ascending basis indices (semigroup nongap indices, monomial grid
    /// indices, or matrix pivot rows) of the synthesized error footprint.
    #[inline]
    #[must_use]
    pub const fn footprint_indices(&self) -> &'a [usize] {
        self.footprint_indices
    }
}

/// Owned summary counts returned by single-frame and batch decoding APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeReport {
    error_count: usize,
    unflagged_errors: usize,
    erasures: usize,
}

impl DecodeReport {
    #[inline]
    pub(crate) const fn new(error_count: usize, unflagged_errors: usize, erasures: usize) -> Self {
        Self {
            error_count,
            unflagged_errors,
            erasures,
        }
    }

    /// Total number of nonzero coordinate corrections `|supp(e)|`.
    #[inline]
    #[must_use]
    pub const fn error_count(&self) -> usize {
        self.error_count
    }

    /// Number of nonzero corrections outside the erased coordinate set `|supp(e) \ U|`.
    #[inline]
    #[must_use]
    pub const fn unflagged_errors(&self) -> usize {
        self.unflagged_errors
    }

    /// Number of supplied erased coordinates `|U|`.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }
}

/// Borrowed sparse correction vector and summary counts produced by a decoder.
///
/// Only strictly nonzero corrections (`e_k = word_before[k] - c[k] != 0`) are
/// emitted in [`Self::positions`] and [`Self::magnitudes`]. An erased coordinate
/// whose recovered error magnitude happens to be zero is still canonicalized in
/// the corrected word, counted in [`Self::erasures`], and omitted from
/// [`Self::positions`].
pub struct DecodeOutcome<'a, F: FieldBuffer> {
    positions: &'a [usize],
    magnitudes: &'a [Elem<F>],
    report: DecodeReport,
}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: FieldBuffer> Clone for DecodeOutcome<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer> Copy for DecodeOutcome<'_, F> {}

impl<F: FieldBuffer> PartialEq for DecodeOutcome<'_, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.positions == other.positions
            && self.magnitudes == other.magnitudes
            && self.report == other.report
    }
}

impl<F: FieldBuffer> Eq for DecodeOutcome<'_, F> {}

impl<F: FieldBuffer> fmt::Debug for DecodeOutcome<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeOutcome")
            .field("positions", &self.positions)
            .field("magnitudes_len", &self.magnitudes.len())
            .field("report", &self.report)
            .finish()
    }
}

impl<'a, F: FieldBuffer> DecodeOutcome<'a, F> {
    #[inline]
    pub(crate) const fn new(
        positions: &'a [usize],
        magnitudes: &'a [Elem<F>],
        report: DecodeReport,
    ) -> Self {
        Self {
            positions,
            magnitudes,
            report,
        }
    }

    /// Strictly ascending coordinate indices with nonzero correction `e_k != 0`.
    #[inline]
    #[must_use]
    pub const fn positions(&self) -> &'a [usize] {
        self.positions
    }

    /// Nonzero error magnitudes `e_k = word_before[k] - c[k]` parallel to [`Self::positions`].
    #[inline]
    #[must_use]
    pub const fn magnitudes(&self) -> &'a [Elem<F>] {
        self.magnitudes
    }

    /// Total number of nonzero coordinate corrections (`self.positions().len()`).
    #[inline]
    #[must_use]
    pub const fn error_count(&self) -> usize {
        self.report.error_count
    }

    /// Number of nonzero corrections outside the erased coordinate set.
    #[inline]
    #[must_use]
    pub const fn unflagged_errors(&self) -> usize {
        self.report.unflagged_errors
    }

    /// Number of supplied erased coordinates `|U|`.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.report.erasures
    }

    /// Owned summary counts for batch reporting.
    #[inline]
    #[must_use]
    pub const fn report(&self) -> DecodeReport {
        self.report
    }
}
