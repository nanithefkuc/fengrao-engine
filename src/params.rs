//! Resource limits governing horizon sizes and workspace memory (`A4`).

use crate::error::Error;

/// Default maximum stopping or syndrome horizon accepted by [`Limits::default`].
pub const DEFAULT_MAX_HORIZON: usize = 65_536;

/// Default maximum workspace memory budget in bytes accepted by [`Limits::default`] (64 MiB).
pub const DEFAULT_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

/// Caller-configurable ceilings bounding horizon sizes and workspace allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    max_horizon: usize,
    max_workspace_bytes: usize,
}

impl Default for Limits {
    #[inline]
    fn default() -> Self {
        Self::new(DEFAULT_MAX_HORIZON, DEFAULT_MAX_WORKSPACE_BYTES)
    }
}

impl Limits {
    /// Construct resource limits with explicit horizon and workspace-byte ceilings.
    #[inline]
    #[must_use]
    pub const fn new(max_horizon: usize, max_workspace_bytes: usize) -> Self {
        Self {
            max_horizon,
            max_workspace_bytes,
        }
    }

    /// Maximum permitted mathematical horizon or stage count.
    #[inline]
    #[must_use]
    pub const fn max_horizon(&self) -> usize {
        self.max_horizon
    }

    /// Maximum permitted workspace memory allocation in bytes.
    #[inline]
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> usize {
        self.max_workspace_bytes
    }

    /// Return a copy of `self` with an updated `max_horizon` ceiling.
    #[inline]
    #[must_use]
    pub const fn with_max_horizon(mut self, max_horizon: usize) -> Self {
        self.max_horizon = max_horizon;
        self
    }

    /// Return a copy of `self` with an updated `max_workspace_bytes` ceiling.
    #[inline]
    #[must_use]
    pub const fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    /// Verify `required <= self.max_horizon`.
    #[inline]
    pub(crate) const fn check_horizon(
        &self,
        resource: &'static str,
        required: usize,
    ) -> Result<(), Error> {
        if required > self.max_horizon {
            return Err(Error::ResourceLimit {
                resource,
                required,
                limit: self.max_horizon,
            });
        }
        Ok(())
    }

    /// Verify `required <= self.max_workspace_bytes`.
    #[inline]
    pub(crate) const fn check_workspace_bytes(
        &self,
        resource: &'static str,
        required: usize,
    ) -> Result<(), Error> {
        if required > self.max_workspace_bytes {
            return Err(Error::ResourceLimit {
                resource,
                required,
                limit: self.max_workspace_bytes,
            });
        }
        Ok(())
    }
}
