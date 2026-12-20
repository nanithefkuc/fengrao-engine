//! Typed error classification for `fengrao-engine` (`A3`).

use core::fmt;

/// Typed fallible error returned by `fengrao-engine` constructors, workspace
/// allocations, and syndrome-completion / decoding operations (`E4`).
///
/// Programming contract violations (`E3` — wrong slice/word lengths,
/// out-of-range or duplicate erasure positions, mismatched workspace tokens,
/// mismatched batch slice lengths, or incompatible nonempty check-mask
/// horizons) panic with context before mutating caller output.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Byte size, index, count, or layout arithmetic overflowed `usize` / `u32` / `isize`.
    GeometryOverflow {
        /// Human-readable description of the overflowing resource.
        resource: &'static str,
    },
    /// Fallible heap reservation (`try_reserve*`) failed.
    ///
    /// Note that `gfm` dense matrix allocations are infallible once checked
    /// against [`crate::params::Limits::max_workspace_bytes`]; this variant
    /// covers all engine-owned `try_reserve*` allocations.
    ReserveFailed {
        /// Approximate byte size of the failed reservation.
        bytes: usize,
    },
    /// Required horizon or workspace memory exceeded the caller-configured [`crate::params::Limits`].
    ResourceLimit {
        /// Name of the exceeded resource ceiling.
        resource: &'static str,
        /// Amount demanded by the requested configuration.
        required: usize,
        /// Configured ceiling from [`crate::params::Limits`].
        limit: usize,
    },
    /// Supplied algebra, quotient, order table, or evaluation table lacks the
    /// mathematical horizon required for the requested check mask or decoding bound.
    InsufficientHorizon {
        /// Minimum required horizon or row count.
        required: usize,
        /// Available horizon or row count provided by the caller.
        available: usize,
    },
    /// Check mask is structurally invalid for the supplied algebra, quotient, or order table.
    InvalidCheckMask {
        /// Description of the violated check-mask invariant.
        reason: &'static str,
    },
    /// Evaluation table fails algebraic compatibility, relation, or spanning checks.
    InvalidEvaluationTable {
        /// Description of the violated evaluation-table invariant.
        reason: &'static str,
    },
    /// Number of supplied erasure positions exceeds the decoder's erasure capacity.
    TooManyErasures {
        /// Number of supplied erasure coordinates.
        count: usize,
        /// Maximum decodable erasure count `min(point_count, designed_distance - 1)`.
        max_erasures: usize,
    },
    /// Syndrome completion or bounded-distance decoding could not recover a
    /// verified in-radius error pattern.
    ///
    /// Caller outputs (`word`) are always left untouched when this variant is returned.
    DecodingFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GeometryOverflow { resource } => {
                write!(f, "geometry overflow while sizing {resource}")
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes of workspace memory")
            }
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => write!(
                f,
                "resource limit exceeded for {resource}: required {required}, limit {limit}"
            ),
            Self::InsufficientHorizon {
                required,
                available,
            } => write!(
                f,
                "insufficient horizon: required {required}, available {available}"
            ),
            Self::InvalidCheckMask { reason } => write!(f, "invalid check mask: {reason}"),
            Self::InvalidEvaluationTable { reason } => {
                write!(f, "invalid evaluation table: {reason}")
            }
            Self::TooManyErasures {
                count,
                max_erasures,
            } => write!(
                f,
                "too many erasures: got {count}, maximum supported is {max_erasures}"
            ),
            Self::DecodingFailed => {
                write!(
                    f,
                    "decoding failed to recover a verified in-radius error pattern"
                )
            }
        }
    }
}

impl core::error::Error for Error {}
