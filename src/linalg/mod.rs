//! Linear algebra: a row-major `Matrix` of `f64` values.
//!
//! Math note: an `m×n` matrix stores `m*n` values in row-major order; element
//! `(r, c)` lives at `data[r * n + c]`.

pub mod matrix;
pub use matrix::Matrix;
