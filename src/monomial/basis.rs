//! Borrowed quotient-relative minimal locator ideal basis for [`crate::monomial`].

use core::fmt;

use fgf::FieldBuffer;
use poly_ring::poly::{MultiIndex, Term};

/// Borrowed quotient-relative minimal locator ideal basis
/// $\min_{\le}(\Delta(I) \setminus \Delta^{\mathrm{tot}})$ synthesized by
/// [`crate::monomial::Completer::synthesize_into`] or
/// [`crate::monomial::Decoder::synthesize_into`].
///
/// Generators are ordered strictly ascending by leading monomial under the
/// underlying [`order_domain::quotient::MonomialGrid::order`]. Each generator's
/// terms are stored strictly ascending under the same monomial order, with all
/// coefficients nonzero and a monic leading term last.
pub struct MonomialBasis<'a, F: FieldBuffer, const R: usize> {
    leading_monomials: &'a [MultiIndex<R>],
    term_offsets: &'a [usize],
    terms: &'a [Term<F, R>],
}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: FieldBuffer, const R: usize> Clone for MonomialBasis<'_, F, R> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer, const R: usize> Copy for MonomialBasis<'_, F, R> {}

impl<F: FieldBuffer, const R: usize> PartialEq for MonomialBasis<'_, F, R> {
    fn eq(&self, other: &Self) -> bool {
        if self.leading_monomials != other.leading_monomials
            || self.term_offsets != other.term_offsets
            || self.terms.len() != other.terms.len()
        {
            return false;
        }
        self.terms
            .iter()
            .zip(other.terms.iter())
            .all(|(a, b)| a.exponents == b.exponents && a.coefficient == b.coefficient)
    }
}

impl<F: FieldBuffer, const R: usize> Eq for MonomialBasis<'_, F, R> {}

impl<F: FieldBuffer, const R: usize> fmt::Debug for MonomialBasis<'_, F, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MonomialBasis")
            .field("len", &self.leading_monomials.len())
            .field("leading_monomials", &self.leading_monomials)
            .field("total_terms", &self.terms.len())
            .finish()
    }
}

impl<'a, F: FieldBuffer, const R: usize> MonomialBasis<'a, F, R> {
    #[inline]
    pub(crate) const fn new(
        leading_monomials: &'a [MultiIndex<R>],
        term_offsets: &'a [usize],
        terms: &'a [Term<F, R>],
    ) -> Self {
        Self {
            leading_monomials,
            term_offsets,
            terms,
        }
    }

    /// Number of minimal interior locator generators in the basis.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.leading_monomials.len()
    }

    /// Returns `true` when the basis contains zero interior generators.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.leading_monomials.is_empty()
    }

    /// Leading monomial of the `index`-th generator in ascending monomial order.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn leading_monomial(&self, index: usize) -> &'a MultiIndex<R> {
        assert!(
            index < self.leading_monomials.len(),
            "MonomialBasis::leading_monomial: index {index} out of bounds for basis of length {}",
            self.leading_monomials.len()
        );
        &self.leading_monomials[index]
    }

    /// Sparse terms of the `index`-th generator, sorted strictly ascending under
    /// `grid.order()`, with all coefficients nonzero and monic leading term last.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn terms(&self, index: usize) -> &'a [Term<F, R>] {
        assert!(
            index < self.leading_monomials.len(),
            "MonomialBasis::terms: index {index} out of bounds for basis of length {}",
            self.leading_monomials.len()
        );
        let start = self.term_offsets[index];
        let end = self.term_offsets[index + 1];
        &self.terms[start..end]
    }
}
