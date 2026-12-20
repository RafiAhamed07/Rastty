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

use crate::MlError;

/// Learns a function from data: given `(X, y)`, produce fitted parameters.
///
/// Math note: `fit` solves `theta = argmin_theta L(f_theta(X), y)` for some
/// loss `L`; the result is stored as `Option<...>` on the implementor.
///
/// `Input` is the feature container and `Output` is the target container
/// (both `f64`-based in Phase 1: `Matrix`/`Vector`).
///
/// # Examples
///
/// ```
/// use rustml::{Estimator, MlError};
///
/// /// A toy estimator that memorises the mean of its targets.
/// struct MeanModel {
///     mean: Option<f64>,
/// }
///
/// impl Estimator for MeanModel {
///     type Input = Vec<Vec<f64>>;
///     type Output = Vec<f64>;
///
///     fn fit(&mut self, _X: &Self::Input, y: &Self::Output) -> Result<(), MlError> {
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
/// model.fit(&vec![vec![1.0]], &vec![2.0, 4.0, 6.0])?;
/// assert_eq!(model.mean, Some(4.0));
/// # Ok::<(), MlError>(())
/// ```
pub trait Estimator {
    /// Feature container type (e.g. `Matrix` in Phase 1).
    type Input;
    /// Target container type (e.g. `Vector` in Phase 1).
    type Output;

    /// Fit `self` to `(X, y)`, storing learned state in `Option<...>`.
    ///
    /// Borrows `X` and `y`; the implementor keeps only what it needs to own.
    /// `X` is capital because feature matrices are conventionally uppercase in ML.
    ///
    /// # Errors
    ///
    /// Returns `MlError::EmptyInput` if `X` or `y` has no rows, and
    /// `MlError::ShapeMismatch` if their lengths disagree.
    #[allow(non_snake_case)]
    fn fit(&mut self, X: &Self::Input, y: &Self::Output) -> Result<(), MlError>;
}

/// Applies a fitted function to new data: `predict(X) = f(X)`.
///
/// Math note: once `fit` has stored parameters `theta`, `predict` evaluates
/// `f_theta(X)` row by row. Calling this before `fit` returns
/// `MlError::NotFitted` (enforced by the implementor).
///
/// # Examples
///
/// ```
/// use rustml::{MlError, Predictor};
///
/// /// A toy predictor that echoes its input back.
/// struct EchoModel;
///
/// impl Predictor for EchoModel {
///     type Input = Vec<f64>;
///     type Output = Vec<f64>;
///
///     fn predict(&self, X: &Self::Input) -> Result<Self::Output, MlError> {
///         if X.is_empty() {
///             return Err(MlError::EmptyInput);
///         }
///         Ok(X.clone())
///     }
/// }
///
/// let model = EchoModel;
/// assert_eq!(model.predict(&vec![1.0, 2.0])?, vec![1.0, 2.0]);
/// # Ok::<(), MlError>(())
/// ```
pub trait Predictor {
    /// Feature container type (e.g. `Matrix` in Phase 1).
    type Input;
    /// Target container type (e.g. `Vector` in Phase 1).
    type Output;

    /// Predict targets for `X`, returning `f(X)`.
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet.
    /// `X` is capital because feature matrices are conventionally uppercase in ML.
    ///
    /// # Errors
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet, and
    /// `MlError::EmptyInput` if `X` has no rows.
    #[allow(non_snake_case)]
    fn predict(&self, X: &Self::Input) -> Result<Self::Output, MlError>;
}

/// Fit and transform data in one step: preprocessors such as scalers.
///
/// Math note: `transform(X) = g_fit(X)` where `g` is learned by `fit`;
/// for a scaler, `g(X) = (X - mean) / std`.
///
/// `Transformer` is `Estimator + Predictor`; `transform` defaults to
/// `predict` on the fitted transformation.
///
/// # Examples
///
/// ```
/// use rustml::{MlError, Estimator, Predictor, Transformer};
///
/// /// A toy scaler that multiplies by a fitted factor.
/// struct ScaleModel {
///     scale: Option<f64>,
/// }
///
/// impl Estimator for ScaleModel {
///     type Input = Vec<f64>;
///     type Output = Vec<f64>;
///     fn fit(&mut self, _X: &Self::Input, _y: &Self::Output) -> Result<(), MlError> {
///         self.scale = Some(2.0);
///         Ok(())
///     }
/// }
///
/// impl Predictor for ScaleModel {
///     type Input = Vec<f64>;
///     type Output = Vec<f64>;
///     fn predict(&self, X: &Self::Input) -> Result<Self::Output, MlError> {
///         let s = self.scale.ok_or(MlError::NotFitted)?;
///         Ok(X.iter().map(|v| v * s).collect())
///     }
/// }
///
/// impl Transformer for ScaleModel {}
///
/// let mut model = ScaleModel { scale: None };
/// assert!(model.transform(&vec![1.0]).is_err());
/// model.fit(&vec![1.0], &vec![1.0])?;
/// assert_eq!(model.transform(&vec![1.0, 2.0])?, vec![2.0, 4.0]);
/// # Ok::<(), MlError>(())
/// ```
pub trait Transformer: Estimator + Predictor {
    /// Transform `X` using the fitted parameters (defaults to `predict`).
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet.
    /// `X` is capital because feature matrices are conventionally uppercase in ML.
    ///
    /// # Errors
    ///
    /// Returns `MlError::NotFitted` if `fit` has not been called yet, and
    /// `MlError::EmptyInput` if `X` has no rows.
    #[allow(non_snake_case)]
    fn transform(
        &self,
        X: &<Self as Predictor>::Input,
    ) -> Result<<Self as Predictor>::Output, MlError> {
        self.predict(X)
    }
}
