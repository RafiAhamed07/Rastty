//! Evaluation metrics for `RustML`.
//!
//! Math note: every metric compares true targets `y_true` against predicted
//! targets `y_pred`, both `&[f64]`, and returns a single summary score (or a
//! confusion matrix). Inputs are validated to be non-empty, equal-length, and
//! finite before anything is computed; a zero denominator yields `0.0` rather
//! than `NaN` (documented on each function).
//!
//! Ownership note: all functions borrow their inputs; nothing is cloned.

pub mod classification;
pub mod regression;

pub use classification::{
    accuracy, f1, f1_macro, precision, precision_macro, recall, recall_macro, ConfusionMatrix,
};
pub use regression::{mean_squared_error, r2_score};
