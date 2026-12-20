//! Core traits shared by every `RustML` model.
//!
//! Math note: a model is a function `f(X)` learned from data.
//! `Estimator` learns `f` from `(X, y)`; `Predictor` applies `f` to new `X`;
//! `Transformer` does both and is what preprocessors (scalers, encoders) use.
//!
//! All models implement these traits, take hyperparameters through a builder
//! (`Model::new().learning_rate(0.01)`), keep fitted state in `Option<...>`,
//! and return `MlError::NotFitted` when `predict`/`transform` runs before
//! `fit`.
//!
//! Ownership note: every method borrows its inputs so callers keep their data;
//! implementors clone only when they truly need to own a copy.
//!
//! # Examples
//!
//! See the doctest on each trait for a tiny runnable implementation.

use crate::linalg::Matrix;
use crate::MlError;

/// Learns a function from supervised data: given `(X, y)`, produce fitted
/// parameters. Implemented by supervised models (regression, classification,
/// clustering).
///
/// Math note: `fit` solves `theta = argmin_theta L(f_theta(X), y)` for some
/// loss `L`; the result is stored as `Option<...>` on the implementor.
///
/// `y` is `&[f64]` (one target per row of `X`) — no generic numerics until
/// Phase 7.
///
/// # Examples
///
/// ```
/// use rustml::{Estimator, MlError};
/// use rustml::linalg::Matrix;
///
/// /// A toy estimator that memorises the mean of its targets.
/// struct MeanModel {
///     mean: Option<f64>,
/// }
///
/// impl Estimator for MeanModel {
///     fn fit(&mut self, _X: &Matrix, y: &[f64]) -> Result<(), MlError> {
///         if y.is_empty() {
///             return Err(MlError::EmptyInput);
///         }
///         self.mean = Some(y.iter().sum::<f64>() / y.len() as f64);
///         Ok(())
///     }
/// }
///
/// let mut model = MeanModel { mean: None };
/// assert!(model.mean.is_none());
/// let x = Matrix::new(1, 3).unwrap();
/// model.fit(&x, &vec![2.0, 4.0, 6.0])?;
/// assert_eq!(model.mean, Some(4.0));
/// # Ok::<(), MlError>(())
/// ```
pub trait Estimator {
    /// Fit `self` to `(X, y)`, storing learned state in `Option<...>`.
    ///
    /// Borrows `X` and `y`; the implementor keeps only what it needs to own.
    ///
    /// # Errors
    ///
    /// Returns `MlError::EmptyInput` if `X` or `y` has no rows, and
    /// `MlError::ShapeMismatch` if their lengths disagree.
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<(), MlError>;
}

/// Applies a fitted function to new data: `predict(X) = f(X)`.
///
/// Math note: once `fit` has stored parameters `theta`, `predict` evaluates
/// `f_theta(X)` row by row. Calling this before `fit` returns
/// `MlError::NotFitted` (enforced by the implementor).
///
/// Returns a `Vec<f64>` of predictions — one per row of `X`.
///
/// # Examples
///
/// ```
/// use rustml::{MlError, Predictor};
/// use rustml::linalg::Matrix;
///
/// /// A toy predictor that echoes row sums back.
/// struct RowSumModel;
///
/// impl Predictor for RowSumModel {
///     fn predict(&self, X: &Matrix) -> Result<Vec<f64>, MlError> {
///         if X.rows() == 0 {
///             return Err(MlError::EmptyInput);
///         }
///         let out: Vec<f64> = (0..X.rows())
///             .map(|r| (0..X.cols()).map(|c| *X.get((r, c)).unwrap()).sum::<f64>())
///             .collect();
///         Ok(out)
///     }
/// }
///
/// let model = RowSumModel;
/// let x = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// assert_eq!(model.predict(&x)?, vec![3.0, 7.0]);
/// # Ok::<(), MlError>(())
/// ```
pub trait Predictor {
    /// Predict targets for `X`, returning `f(X)`.
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet.
    ///
    /// # Errors
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet, and
    /// `MlError::EmptyInput` if `X` has no rows.
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>, MlError>;
}

/// Fit and transform data in one step: preprocessors such as scalers and
/// encoders.
///
/// Math note: `transform(X) = g_fit(X)` where `g` is learned by `fit`;
/// for a scaler, `g(X) = (X - mean) / std`.
///
/// `Transformer` is a standalone trait — it does not require `Estimator` or
/// `Predictor`. Supervised models implement `Estimator` + `Predictor`;
/// preprocessors implement `Transformer`.
///
/// # Examples
///
/// ```
/// use rustml::{MlError, Transformer};
/// use rustml::linalg::Matrix;
///
/// /// A toy scaler that multiplies by a fitted factor.
/// struct ScaleModel {
///     scale: Option<f64>,
/// }
///
/// impl Transformer for ScaleModel {
///     fn fit(&mut self, _X: &Matrix) -> Result<(), MlError> {
///         self.scale = Some(2.0);
///         Ok(())
///     }
///     fn transform(&self, X: &Matrix) -> Result<Matrix, MlError> {
///         let s = self.scale.ok_or(MlError::NotFitted)?;
///         let mut data = Vec::with_capacity(X.rows() * X.cols());
///         for r in 0..X.rows() {
///             for c in 0..X.cols() {
///                 data.push(*X.get((r, c))? * s);
///             }
///         }
///         Matrix::from_vec(X.rows(), X.cols(), data)
///     }
/// }
///
/// let mut model = ScaleModel { scale: None };
/// let x = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
/// assert!(model.transform(&x).is_err());
/// model.fit(&x)?;
/// assert_eq!(*model.transform(&x)?.get((0, 0)).unwrap(), 2.0);
/// assert_eq!(*model.transform(&x)?.get((1, 0)).unwrap(), 4.0);
/// let ft = model.fit_transform(&x)?;
/// assert_eq!(*ft.get((0, 0)).unwrap(), 2.0);
/// assert_eq!(*ft.get((1, 0)).unwrap(), 4.0);
/// # Ok::<(), MlError>(())
/// ```
pub trait Transformer {
    /// Fit `self` to `X`, storing learned state in `Option<...>`.
    ///
    /// Borrows `X`; the implementor keeps only what it needs to own.
    ///
    /// # Errors
    ///
    /// Returns `MlError::EmptyInput` if `X` has no rows.
    fn fit(&mut self, x: &Matrix) -> Result<(), MlError>;

    /// Transform `X` using the fitted parameters.
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet.
    ///
    /// # Errors
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet, and
    /// `MlError::EmptyInput` if `X` has no rows.
    fn transform(&self, x: &Matrix) -> Result<Matrix, MlError>;

    /// Fit and transform in one step. Default implementation calls `fit`
    /// then `transform`.
    ///
    /// # Errors
    ///
    /// Propagates errors from `fit` and `transform`.
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix, MlError> {
        self.fit(x)?;
        self.transform(x)
    }
}
