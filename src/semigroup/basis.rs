//! Minimal locator-ideal basis representation for the numerical-semigroup engine.

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};

use crate::error::Error;
use crate::geometry::{charge_bytes, checked_add, checked_mul, try_reserve_vec, vec_bytes};
use crate::params::Limits;

/// Borrowed view of the synthesized $\preceq_\Gamma$-minimal monic error-locator
/// basis and full Apéry boundary thresholds produced by [`super::Completer`] or
/// [`super::Decoder`].
///
/// Generators are ordered by strictly ascending leading pole order in $\Gamma$,
/// and each generator's [`Self::terms`] slice is ordered by strictly ascending
/// canonical nongap index with its monic leading term `(idx, 1)` last.
pub struct LocatorBasis<'a, F: FieldBuffer> {
    leading_orders: &'a [usize],
    term_offsets: &'a [usize],
    terms: &'a [(usize, Elem<F>)],
    apery_thresholds: &'a [usize],
}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: FieldBuffer> Clone for LocatorBasis<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer> Copy for LocatorBasis<'_, F> {}

impl<F: FieldBuffer> PartialEq for LocatorBasis<'_, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.leading_orders == other.leading_orders
            && self.term_offsets == other.term_offsets
            && self.terms == other.terms
            && self.apery_thresholds == other.apery_thresholds
    }
}

impl<F: FieldBuffer> Eq for LocatorBasis<'_, F> {}

impl<F: FieldBuffer> fmt::Debug for LocatorBasis<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocatorBasis")
            .field("len", &self.leading_orders.len())
            .field("leading_orders", &self.leading_orders)
            .field("apery_thresholds", &self.apery_thresholds)
            .finish()
    }
}

impl<'a, F: FieldBuffer> LocatorBasis<'a, F> {
    #[inline]
    pub(crate) const fn new(
        leading_orders: &'a [usize],
        term_offsets: &'a [usize],
        terms: &'a [(usize, Elem<F>)],
        apery_thresholds: &'a [usize],
    ) -> Self {
        Self {
            leading_orders,
            term_offsets,
            terms,
            apery_thresholds,
        }
    }

    /// Number of $\preceq_\Gamma$-minimal monic locator generators (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.leading_orders.len()
    }

    /// Returns `true` when the basis contains no generators (always `false` for
    /// synthesized semigroup locator ideals).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.leading_orders.is_empty()
    }

    /// Strictly ascending leading pole orders in $\Gamma$ of the minimal
    /// locator generators.
    #[inline]
    #[must_use]
    pub const fn leading_orders(&self) -> &'a [usize] {
        self.leading_orders
    }

    /// Nonzero `(nongap_idx, coeff)` terms of generator `index` in strictly
    /// ascending nongap-index order, ending with the monic leading term.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn terms(&self, index: usize) -> &'a [(usize, Elem<F>)] {
        assert!(
            index < self.leading_orders.len(),
            "LocatorBasis::terms: generator index {index} out of bounds for {} generators",
            self.leading_orders.len()
        );
        let start = self.term_offsets[index];
        let end = self.term_offsets[index + 1];
        &self.terms[start..end]
    }

    /// Full Apéry boundary thresholds `[sigma_0, ..., sigma_{m1 - 1}]` for
    /// all `m1` residue classes modulo the semigroup multiplicity.
    #[inline]
    #[must_use]
    pub const fn apery_thresholds(&self) -> &'a [usize] {
        self.apery_thresholds
    }
}

/// Pre-allocated flat CSR storage for materializing [`LocatorBasis`] with zero
/// steady-state allocations.
pub(crate) struct LocatorStorage<F: FieldBuffer> {
    leading_orders: Vec<usize>,
    term_offsets: Vec<usize>,
    terms: Vec<(usize, Elem<F>)>,
    apery_thresholds: Vec<usize>,
}

impl<F: FieldBuffer> fmt::Debug for LocatorStorage<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocatorStorage")
            .field("len", &self.leading_orders.len())
            .field("terms_cap", &self.terms.capacity())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> LocatorStorage<F> {
    /// Pre-allocate storage for up to `multiplicity` minimal generators of up to
    /// `max_terms_per_gen` nonzero terms each.
    pub(crate) fn new(
        multiplicity: usize,
        max_terms_per_gen: usize,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let max_total_terms = checked_mul(multiplicity, max_terms_per_gen, "locator basis terms")?;
        let ord_bytes = vec_bytes::<usize>(multiplicity, "locator leading orders")?;
        let off_len = checked_add(multiplicity, 1, "locator term offsets")?;
        let off_bytes = vec_bytes::<usize>(off_len, "locator term offsets")?;
        let term_bytes = vec_bytes::<(usize, Elem<F>)>(max_total_terms, "locator basis terms")?;
        let thresh_bytes = vec_bytes::<usize>(multiplicity, "locator apery thresholds")?;

        charge_bytes(budget, ord_bytes, "locator leading orders", limits)?;
        charge_bytes(budget, off_bytes, "locator term offsets", limits)?;
        charge_bytes(budget, term_bytes, "locator basis terms", limits)?;
        charge_bytes(budget, thresh_bytes, "locator apery thresholds", limits)?;

        Ok(Self {
            leading_orders: try_reserve_vec(multiplicity, "locator leading orders")?,
            term_offsets: try_reserve_vec(off_len, "locator term offsets")?,
            terms: try_reserve_vec(max_total_terms, "locator basis terms")?,
            apery_thresholds: try_reserve_vec(multiplicity, "locator apery thresholds")?,
        })
    }

    /// Clear all materialized generators and thresholds while retaining capacity.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.leading_orders.clear();
        self.term_offsets.clear();
        self.term_offsets.push(0);
        self.terms.clear();
        self.apery_thresholds.clear();
    }

    /// Set the full Apéry threshold vector `[\sigma_0, ..., \sigma_{m_1 - 1}]`.
    #[inline]
    pub(crate) fn set_apery_thresholds(&mut self, thresholds: &[usize]) {
        self.apery_thresholds.clear();
        self.apery_thresholds.extend_from_slice(thresholds);
    }

    /// Append one term `(nongap_idx, coeff)` to the generator currently being built.
    #[inline]
    pub(crate) fn push_term(&mut self, nongap_idx: usize, coeff: Elem<F>) {
        debug_assert!(self.terms.len() < self.terms.capacity());
        self.terms.push((nongap_idx, coeff));
    }

    /// Finalize the generator currently being built with its leading pole order.
    #[inline]
    pub(crate) fn finish_generator(&mut self, leading_order: usize) {
        debug_assert!(self.leading_orders.len() < self.leading_orders.capacity());
        self.leading_orders.push(leading_order);
        self.term_offsets.push(self.terms.len());
    }

    /// Populate the trivial constant basis `{ 1 = \phi_0 }` for zero-error words.
    pub(crate) fn set_trivial(&mut self, apery_set: &[usize]) {
        self.clear();
        self.set_apery_thresholds(apery_set);
        self.push_term(0, Elem::<F>::ONE);
        self.finish_generator(0);
    }

    /// Borrow the materialized [`LocatorBasis`].
    #[inline]
    pub(crate) fn as_basis(&self) -> LocatorBasis<'_, F> {
        LocatorBasis::new(
            &self.leading_orders,
            &self.term_offsets,
            &self.terms,
            &self.apery_thresholds,
        )
    }
}
