//! Høholdt–van Lint–Pellikaan (HLP) well-behaving incremental Schur-complement LU
//! and weakly well-behaving local prefix-rank majority voting engines.
//!
//! This module exports four public types:
//! - [`Completer`] and [`CompleterWorkspace`]: evaluation-free syndrome completion
//!   over any validated [`order_domain::bounds::OrderTable`].
//! - [`Decoder`] and [`Workspace`]: full bounded-distance error-and-erasure decoding
//!   over an [`order_domain::bounds::OrderTable`] and spanning
//!   [`order_domain::eval::EvaluationTable`], combining erasure row elimination,
//!   fast locator root-finding, and guaranteed full-rank direct reconstruction.

mod completer;
mod decoder;
mod validate;
mod wb;
mod workspace;
mod wwb;

pub use completer::Completer;
pub use decoder::Decoder;
pub use workspace::{CompleterWorkspace, Workspace};
