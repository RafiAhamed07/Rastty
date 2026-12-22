//! Logistic regression: binary classification via gradient descent.
//!
//! Math note: models `P(y=1 | x) = σ(x·coef + intercept)` where `σ(z) =
//! 1/(1+e⁻ᶻ)` is the logistic (sigmoid) function. Fit by minimizing binary
//! cross-entropy (log-loss)
//!
//! ```text
//! L(w, b) = -(1/m) Σᵢ [ yᵢ log pᵢ + (1 - yᵢ) log(1 - pᵢ) ],
//!   pᵢ = σ(xᵢ·w + b)
//!```
//!
//! with gradient `∇_w L = Xᵀ(p - y) / m`, `∇_b L = Σ(p - y) / m`, solved by
//! batch gradient descent. Labels must be exactly `0.0` or `1.0`.
//!
//! # Separable data
//!
//! For perfectly separable data the log-loss has no finite minimum: the
//! optimal weights grow without bound as `p → 0` or `1`, so gradient descent
//! keeps stepping and `GdResult.converged` is `false`. This is expected, not a
//! bug — no special-casing is applied; increase `max_iter` or shrink
//! `learning_rate` if you need a larger margin.
//!
//! # Examples
//!
//! ```
//! use rustml::{Estimator, Predictor, MlError};
//! use rustml::linalg::Matrix;
//! use rustml::models::LogisticRegression;
//!
//! // Separable 2D data: y = 1 when x0 + x1 > 1.5.
//! let X = Matrix::from_vec(4, 2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
//! let y = vec![0.0, 0.0, 0.0, 1.0];
//! let mut model = LogisticRegression::new().learning_rate(1.0).max_iter(50_000);
//! model.fit(&X, &y).unwrap();
//! let preds = model.predict(&X).unwrap();
//! assert_eq!(preds, y);
//! let probs = model.predict_proba(&X).unwrap();
//! assert!(probs[3] > 0.5);
//! # Ok::<(), MlError>(())
//! ```

use crate::linalg::Matrix;
use crate::optim::gradient_descent;
use crate::traits::{Estimator, Predictor};
use crate::MlError;

/// Hyperparameters for logistic regression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticRegressionBuilder {
    learning_rate: f64,
    max_iter: usize,
    tol: f64,
    fit_intercept: bool,
}

impl Default for LogisticRegressionBuilder {
    /// Default: lr 0.01, 1000 iterations, tol 1e-4, intercept on.
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            max_iter: 1000,
            tol: 1e-4,
            fit_intercept: true,
        }
    }
}

impl LogisticRegressionBuilder {
    /// Create a new builder with the default hyperparameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the learning rate (step size) for gradient descent.
    #[must_use]
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the maximum number of gradient-descent iterations.
    #[must_use]
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the early-stopping tolerance on the loss change.
    #[must_use]
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set whether to fit an intercept term.
    #[must_use]
    pub fn fit_intercept(mut self, fit: bool) -> Self {
        self.fit_intercept = fit;
        self
    }
}

/// Binary logistic regression: `P(y=1 | x) = σ(x·coef + intercept)`.
///
/// Implements [`Estimator`] and [`Predictor`]. Fitted state lives in
/// `Option<...>`; `predict`/`predict_proba` before `fit` returns
/// [`MlError::NotFitted`].
///
/// # Errors
///
/// - [`MlError::EmptyInput`] if `X` has no rows or `y` is empty.
/// - [`MlError::ShapeMismatch`] if `X` rows ≠ `y` length.
/// - [`MlError::InvalidParameter`] if any label is not `0.0` or `1.0`, or any
///   entry of `X`/`y` is NaN or infinite.
/// - [`MlError::NotFitted`] if `predict`/`predict_proba` runs before `fit`.
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    coef: Option<Vec<f64>>,
    intercept: Option<f64>,
    fit_intercept: bool,
    learning_rate: f64,
    max_iter: usize,
    tol: f64,
}

impl Default for LogisticRegression {
    /// A model with default hyperparameters and no fitted state.
    fn default() -> Self {
        Self::new()
    }
}

impl LogisticRegression {
    /// Create a new `LogisticRegression` with default hyperparameters and no
    /// fitted state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            coef: None,
            intercept: None,
            fit_intercept: true,
            learning_rate: 0.01,
            max_iter: 1000,
            tol: 1e-4,
        }
    }

    /// Set the learning rate (step size) for gradient descent.
    #[must_use]
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the maximum number of gradient-descent iterations.
    #[must_use]
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the early-stopping tolerance on the loss change.
    #[must_use]
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set whether to fit an intercept term.
    #[must_use]
    pub fn fit_intercept(mut self, fit: bool) -> Self {
        self.fit_intercept = fit;
        self
    }

    /// The fitted feature coefficients `coef` (length = `X.cols()`),
    /// excluding the intercept.
    ///
    /// Returns `None` if `fit` has not been called yet.
    #[must_use]
    pub fn coef(&self) -> Option<&[f64]> {
        self.coef.as_deref()
    }

    /// The fitted intercept.
    ///
    /// Returns `None` if `fit` has not been called yet, or if
    /// `fit_intercept` was `false`.
    #[must_use]
    pub fn intercept(&self) -> Option<f64> {
        self.intercept
    }

    /// Predict class probabilities `P(y=1 | x) = σ(x·coef + intercept)`.
    ///
    /// Returns values in `(0, 1)` — one per row of `X`.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::NotFitted`] if `fit` has not been called yet.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Vec<f64>, MlError> {
        let n_features = x.cols();
        let coef = self.coef.as_ref().ok_or(MlError::NotFitted)?;
        if coef.len() != n_features {
            return Err(MlError::ShapeMismatch {
                expected: (n_features, 0),
                got: (coef.len(), 0),
            });
        }
        let mut out = Vec::with_capacity(x.rows());
        for r in 0..x.rows() {
            let mut logit = self.intercept.unwrap_or(0.0);
            for (c, &coef_val) in coef.iter().enumerate() {
                logit += coef_val * *x.get((r, c))?;
            }
            out.push(LogisticRegression::sigmoid(logit));
        }
        Ok(out)
    }
}

/// Logistic (sigmoid) function: `σ(z) = 1 / (1 + e⁻ᶻ)`.
///
/// Evaluated in a numerically stable way that never overflows: for `z >= 0`
/// use `1/(1+e⁻ᶻ)`, for `z < 0` use `eᶻ/(1+eᶻ)`. Both forms keep the
/// exponent's argument non-positive, so `exp` returns a finite value in
/// `(0, 1]` and the result stays in `(0, 1)`.
///
/// # Examples
///
/// ```
/// use rustml::models::LogisticRegression;
///
/// // σ(0) = 0.5 exactly.
/// assert!((LogisticRegression::sigmoid(0.0) - 0.5).abs() < 1e-15);
/// // Large positive z saturates at 1, large negative at 0 (no overflow).
/// assert!(LogisticRegression::sigmoid(100.0) > 0.999);
/// assert!(LogisticRegression::sigmoid(-100.0) < 0.001);
/// # Ok::<(), rustml::MlError>(())
/// ```
impl LogisticRegression {
    /// Compute `σ(z)` in a numerically stable way.
    #[must_use]
    pub fn sigmoid(z: f64) -> f64 {
        if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let ez = z.exp();
            ez / (1.0 + ez)
        }
    }
}

impl Estimator for LogisticRegression {
    /// Fit the model to `(X, y)` by minimizing binary cross-entropy with batch
    /// gradient descent.
    ///
    /// Borrows `X` and `y`; keeps only the fitted `coef` and `intercept`.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::EmptyInput`] if `X` or `y` is empty,
    /// [`MlError::ShapeMismatch`] if their lengths disagree,
    /// [`MlError::InvalidParameter`] if any label is not `0.0` or `1.0` or any
    /// entry is non-finite, and propagates `gradient_descent` errors
    /// (non-finite loss, bad hyperparameters).
    #[allow(clippy::float_cmp)] // labels must be *exactly* 0.0 or 1.0 per the spec
    fn fit(&mut self, x_matrix: &Matrix, y_labels: &[f64]) -> Result<(), MlError> {
        if x_matrix.rows() == 0 || y_labels.is_empty() {
            return Err(MlError::EmptyInput);
        }
        if x_matrix.rows() != y_labels.len() {
            return Err(MlError::ShapeMismatch {
                expected: (x_matrix.rows(), x_matrix.rows()),
                got: (y_labels.len(), 0),
            });
        }
        let n_features = x_matrix.cols();
        // Validate labels: every entry must be exactly 0.0 or 1.0.
        for (i, &yi) in y_labels.iter().enumerate() {
            if !(yi == 0.0 || yi == 1.0) {
                return Err(MlError::InvalidParameter(format!(
                    "label at row {i} must be 0.0 or 1.0, got {yi}"
                )));
            }
            if !yi.is_finite() {
                return Err(MlError::InvalidParameter(format!(
                    "label at row {i} is not finite"
                )));
            }
        }
        // Validate X entries are finite.
        for r in 0..x_matrix.rows() {
            for c in 0..n_features {
                if !x_matrix.get((r, c))?.is_finite() {
                    return Err(MlError::InvalidParameter(format!(
                        "X[{r},{c}] is not finite"
                    )));
                }
            }
        }

        let n_rows = x_matrix.rows();
        // Build the design matrix: prepend a column of 1s for the intercept.
        let n_params = if self.fit_intercept {
            n_features + 1
        } else {
            n_features
        };
        let mut x_design_data: Vec<f64> = Vec::with_capacity(n_rows * n_params);
        for r in 0..n_rows {
            if self.fit_intercept {
                x_design_data.push(1.0);
            }
            for c in 0..n_features {
                x_design_data.push(*x_matrix.get((r, c))?);
            }
        }
        let x_design = Matrix::from_vec(n_rows, n_params, x_design_data)?;

        let initial = vec![0.0; n_params];
        let result = gradient_descent(
            &initial,
            |weights| {
                // logits = X_design · weights; p = σ(logits); residuals = p - y.
                let logits = x_design.matvec(weights)?;
                let mut p = Vec::with_capacity(n_rows);
                for &logit in &logits {
                    p.push(LogisticRegression::sigmoid(logit));
                }
                #[allow(clippy::cast_precision_loss)]
                let n_rows_f64 = n_rows as f64; // row count cast; fine for ML losses.
                                                // Binary cross-entropy: -(1/m) Σ [y log p + (1-y) log(1-p)].
                                                // Clip p to [eps, 1-eps] so log never sees 0.
                let eps = 1e-12f64;
                let loss: f64 = p
                    .iter()
                    .zip(y_labels.iter())
                    .map(|(&pi, &yi)| {
                        let pc = pi.clamp(eps, 1.0 - eps);
                        let term1 = yi * pc.ln();
                        let term2 = (1.0 - yi) * (1.0 - pc).ln();
                        -(term1 + term2)
                    })
                    .sum::<f64>()
                    / n_rows_f64;
                // Gradient: X_designᵀ(p - y) / m — the intercept column (if any)
                // picks up Σ(p - y) / m automatically via the leading 1s.
                let residuals: Vec<f64> = p
                    .iter()
                    .zip(y_labels.iter())
                    .map(|(&pi, &yi)| pi - yi)
                    .collect();
                let grad = x_design
                    .t_matvec(&residuals)?
                    .iter()
                    .map(|&g| g / n_rows_f64)
                    .collect();
                Ok((loss, grad))
            },
            self.learning_rate,
            self.max_iter,
            self.tol,
        )?;

        // Split the fitted weight vector into coef and intercept.
        let theta = result.weights;
        if self.fit_intercept {
            self.intercept = Some(theta[0]);
            self.coef = Some(theta[1..].to_vec());
        } else {
            self.intercept = None;
            self.coef = Some(theta);
        }
        Ok(())
    }
}

impl Predictor for LogisticRegression {
    /// Predict class labels `0.0`/`1.0` by thresholding
    /// `P(y=1 | x) = σ(x·coef + intercept)` at `0.5`.
    ///
    /// Returns [`MlError::NotFitted`] if `fit` has not been called yet.
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>, MlError> {
        let probs = self.predict_proba(x)?;
        Ok(probs
            .into_iter()
            .map(|p| if p >= 0.5 { 1.0 } else { 0.0 })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn sigmoid_known_values() {
        assert_relative_eq!(LogisticRegression::sigmoid(0.0), 0.5, epsilon = 1e-15);
        assert_relative_eq!(
            LogisticRegression::sigmoid(1.0),
            0.731_058_578_630_004_9,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            LogisticRegression::sigmoid(-1.0),
            0.268_941_421_369_995_1,
            epsilon = 1e-12
        );
        // Symmetry: σ(-z) = 1 - σ(z).
        for z in [0.0, 1.0, -2.0, 10.0] {
            assert_relative_eq!(
                LogisticRegression::sigmoid(-z),
                1.0 - LogisticRegression::sigmoid(z),
                epsilon = 1e-15
            );
        }
        // Stability: no overflow at large |z|.
        assert!(LogisticRegression::sigmoid(1000.0).is_finite());
        assert!(LogisticRegression::sigmoid(-1000.0).is_finite());
        assert_relative_eq!(LogisticRegression::sigmoid(1000.0), 1.0, epsilon = 1e-12);
        assert_relative_eq!(LogisticRegression::sigmoid(-1000.0), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn hand_computed_log_loss_and_gradient() {
        // One feature, no intercept: X = [[1], [2]], y = [0, 1].
        // w = 0 → logits = [0, 0], p = [0.5, 0.5].
        // loss = -(1/2)[ln(0.5) + ln(0.5)] = -ln(0.5) = ln(2) ≈ 0.6931.
        // grad = Xᵀ(p - y)/2 = [1*0.5 + 2*(-0.5)]/2 = -0.25.
        let x_matrix = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
        let y_labels: [f64; 2] = [0.0, 1.0];
        let weights = vec![0.0];
        let logits = x_matrix.matvec(&weights).unwrap();
        let p: Vec<f64> = logits
            .iter()
            .map(|&logit| LogisticRegression::sigmoid(logit))
            .collect();
        assert_relative_eq!(p[0], 0.5, epsilon = 1e-15);
        assert_relative_eq!(p[1], 0.5, epsilon = 1e-15);
        let loss: f64 = p
            .iter()
            .zip(y_labels.iter())
            .map(|(&pi, &yi)| -(yi * pi.ln() + (1.0 - yi) * (1.0 - pi).ln()))
            .sum::<f64>()
            / 2.0;
        assert_relative_eq!(loss, std::f64::consts::LN_2, epsilon = 1e-12);
        let residuals: Vec<f64> = p
            .iter()
            .zip(y_labels.iter())
            .map(|(&pi, &yi)| pi - yi)
            .collect();
        let grad = x_matrix
            .t_matvec(&residuals)
            .unwrap()
            .iter()
            .map(|&g| g / 2.0)
            .collect::<Vec<_>>();
        assert_relative_eq!(grad[0], -0.25, epsilon = 1e-15);
    }

    #[test]
    fn hand_computed_reference_fit() {
        // Separable 2D data: y = 1 iff x0 + x1 >= 1.5.
        // Points: (0,0)->0, (0,1)->0, (1,0)->0, (1,1)->1.
        let x = Matrix::from_vec(4, 2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
        let y = vec![0.0, 0.0, 0.0, 1.0];
        let mut model = LogisticRegression::new()
            .learning_rate(1.0)
            .max_iter(50_000)
            .tol(1e-12);
        model.fit(&x, &y).unwrap();
        // All predictions should match the labels.
        let preds = model.predict(&x).unwrap();
        assert_eq!(preds, y);
        // The positive example gets the highest probability.
        let probs = model.predict_proba(&x).unwrap();
        assert!(probs[3] > 0.5);
        for (i, &p) in probs.iter().enumerate().take(3) {
            assert!(p < 0.5, "point {i} prob {p} should be < 0.5");
        }
        // coef()/intercept() accessors return fitted state.
        assert_eq!(model.coef().unwrap().len(), 2);
        assert!(model.intercept().is_some());
    }

    #[test]
    fn no_intercept() {
        // Separable through the origin: x=-1 -> 0, x=1 -> 1 (w > 0 works).
        let x = Matrix::from_vec(2, 1, vec![-1.0, 1.0]).unwrap();
        let y = vec![0.0, 1.0];
        let mut model = LogisticRegression::new()
            .fit_intercept(false)
            .learning_rate(1.0)
            .max_iter(10_000);
        model.fit(&x, &y).unwrap();
        assert_eq!(model.intercept(), None);
        assert_eq!(model.coef().unwrap().len(), 1);
        assert!(model.coef().unwrap()[0] > 0.0);
        let preds = model.predict(&x).unwrap();
        assert_eq!(preds, y);
    }

    #[test]
    fn predict_before_fit_not_fitted() {
        let x = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
        let model = LogisticRegression::new();
        assert!(matches!(model.predict(&x), Err(MlError::NotFitted)));
        assert!(matches!(model.predict_proba(&x), Err(MlError::NotFitted)));
    }

    #[test]
    fn bad_labels_error() {
        let x = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
        let mut model = LogisticRegression::new();
        // Label 2.0 is invalid.
        assert!(matches!(
            model.fit(&x, &[0.0, 2.0]),
            Err(MlError::InvalidParameter { .. })
        ));
        // Label -0.5 is invalid.
        assert!(matches!(
            model.fit(&x, &[0.0, -0.5]),
            Err(MlError::InvalidParameter { .. })
        ));
        // NaN label is invalid.
        assert!(matches!(
            model.fit(&x, &[0.0, f64::NAN]),
            Err(MlError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn empty_input_errors() {
        let x = Matrix::from_vec(0, 1, vec![]).unwrap();
        let mut model = LogisticRegression::new();
        assert!(matches!(model.fit(&x, &[]), Err(MlError::EmptyInput)));
        let x = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
        assert!(matches!(model.fit(&x, &[]), Err(MlError::EmptyInput)));
    }

    #[test]
    fn shape_mismatch_rows_vs_y() {
        let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
        let y = vec![0.0, 1.0];
        let mut model = LogisticRegression::new();
        let err = model.fit(&x, &y).unwrap_err();
        assert!(matches!(err, MlError::ShapeMismatch { .. }));
    }

    #[test]
    fn non_finite_input_errors() {
        let x = Matrix::from_vec(2, 1, vec![f64::NAN, 2.0]).unwrap();
        let y = vec![0.0, 1.0];
        let mut model = LogisticRegression::new();
        assert!(matches!(
            model.fit(&x, &y),
            Err(MlError::InvalidParameter { .. })
        ));
        let x = Matrix::from_vec(2, 1, vec![1.0, f64::INFINITY]).unwrap();
        assert!(matches!(
            model.fit(&x, &y),
            Err(MlError::InvalidParameter { .. })
        ));
    }
}
