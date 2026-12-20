//! Error types for `RustML`.
//!
//! All library functions return [`Result<T, MlError>`] rather than panicking,
//! matching the project rule that library code never calls `unwrap`,
//! `expect`, or `panic!`.
//!
//! Math note: errors describe invalid numeric input — shape mismatches,
//! empty datasets, unfitted models, or bad hyperparameters.
//!
//! # Examples
//!
//! ```
//! use rustml::MlError;
//!
//! let err = MlError::NotFitted;
//! assert_eq!(format!("{err}"), "model is not fitted yet");
//! ```
use thiserror::Error;

/// All errors produced by the `RustML` library.
///
/// Every variant carries enough context to report what went wrong without
/// exposing internals. Deriving `PartialEq`/`Eq` lets tests compare errors
/// directly, and `Debug` gives a readable form for logs.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum MlError {
    /// The shapes of two inputs do not match (e.g. `X` rows vs `y` length).
    #[error("shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: usize, got: usize },

    /// An input matrix or vector was empty.
    #[error("empty input")]
    EmptyInput,

    /// `predict` or `transform` was called before `fit`.
    #[error("model is not fitted yet")]
    NotFitted,

    /// A hyperparameter or other user-supplied value was invalid.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
}
