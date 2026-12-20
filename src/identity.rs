//! Opaque reference-counted engine identity tokens for `E3` workspace provenance checks.

use alloc::sync::Arc;

/// Unique opaque identity token shared by an immutable engine instance and
/// every workspace allocated from it (`Clone`-preserving, `Arc::ptr_eq`-checked).
#[derive(Clone, Debug)]
pub(crate) struct EngineToken(Arc<()>);

impl EngineToken {
    /// Allocate a fresh unique identity token.
    #[inline]
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }

    /// Check whether `self` and `other` originate from the same engine instance.
    #[inline]
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Panic with context if a workspace does not belong to `expected` (`E3`).
#[inline]
#[track_caller]
pub(crate) fn assert_same_token(op: &str, expected: &EngineToken, got: &EngineToken) {
    assert!(
        expected.same(got),
        "{op}: workspace does not belong to this engine instance"
    );
}
