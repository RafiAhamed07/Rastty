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
    /// Each field is a `(rows, cols)` pair so `2×3` vs `3×2` stays distinct
    /// even though both hold 6 elements.
    #[error("shape mismatch: expected ({expected:?}), got ({got:?})")]
    ShapeMismatch {
        expected: (usize, usize),
        got: (usize, usize),
    },

    /// An input matrix or vector was empty.
    #[error("empty input")]
    EmptyInput,

    /// `predict` or `transform` was called before `fit`.
    #[error("model is not fitted yet")]
    NotFitted,

    /// A hyperparameter or other user-supplied value was invalid.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Reading a CSV file failed (e.g. file not found or not readable).
    /// The OS message is embedded as a `String` because `String` does not
    /// implement `std::error::Error`, so `#[source]` cannot be used while
    /// keeping `#[derive(PartialEq, Eq)]` on `MlError`.
    #[error("csv io error: {0}")]
    CsvIo(String),

    /// A single CSV line could not be parsed. `line` is the 1-based line
    /// number in the original text; `message` describes the problem
    /// (ragged row, non-numeric field, NaN/inf, quote char, …).
    #[error("csv parse error at line {line}: {message}")]
    CsvParse { line: usize, message: String },

    /// The CSV input (after BOM/blank-line/header stripping) contains no
    /// data rows at all.
    #[error("csv input is empty: no data rows")]
    CsvEmpty,

    /// A square linear system is singular, or numerically singular
    /// under the pivot tolerance. No finite solution exists (or none
    /// can be trusted), so the solver returns an error instead of
    /// returning NaN/garbage.
    #[error("matrix is singular: no unique solution")]
    SingularMatrix,
}
