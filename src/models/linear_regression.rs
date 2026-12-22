//! Linear regression: ordinary least squares via the normal equation.
//!
//! Math note: `y = Xθ + ε`, where `θ` holds the coefficients (a leading column
//! of 1s is prepended to the design matrix when `fit_intercept` is on, so
//! `θ[0]` is the intercept). The closed-form solution `θ = (XᵀX)⁻¹Xᵀy` is
//! computed by solving `XᵀX θ = Xᵀy` with [`Matrix::solve`] — Gaussian
//! elimination with partial pivoting, never an explicit inverse.
//!
//! # Examples
//!
//! ```
//! use rustml::{Estimator, Predictor, MlError};
//! use rustml::linalg::Matrix;
//! use rustml::models::LinearRegression;
//!
//! // Perfect linear relationship: y = 2 + 3x
//! let X = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
//! let y = vec![5.0, 8.0, 11.0]; // 2 + 3*1 = 5, 2 + 3*2 = 8, 2 + 3*3 = 11
//! let mut model = LinearRegression::new();
//! model.fit(&X, &y).unwrap();
//! let preds = model.predict(&X).unwrap();
//! assert!((preds[0] - 5.0).abs() < 1e-6);
//! assert!((preds[1] - 8.0).abs() < 1e-6);
//! assert!((preds[2] - 11.0).abs() < 1e-6);
//! # Ok::<(), MlError>(())
//! ```

use crate::linalg::Matrix;
use crate::optim::{gradient_descent, Solver};
use crate::traits::{Estimator, Predictor};
use crate::MlError;

/// Hyperparameter: whether to fit an intercept term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearRegressionBuilder {
    fit_intercept: bool,
}

impl Default for LinearRegressionBuilder {
    /// Default: intercept included.
    fn default() -> Self {
        Self {
            fit_intercept: true,
        }
    }
}

impl LinearRegressionBuilder {
    /// Create a new builder with the default (`fit_intercept = true`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether to fit an intercept term.
    ///
    /// When `true` (the default), a column of 1s is prepended to the design
    /// matrix so the model learns `y = intercept + X·coef`.
    #[must_use]
    pub fn fit_intercept(mut self, fit: bool) -> Self {
        self.fit_intercept = fit;
        self
    }
}

/// Linear regression model: `y = X·coef + intercept + ε`.
///
/// Implements [`Estimator`] and [`Predictor`]. Fitted state (`θ`, the full
/// coefficient vector) is stored as `Option<...>`; `predict` before `fit`
/// returns [`MlError::NotFitted`].
///
/// # Errors
///
/// - [`MlError::EmptyInput`] if `X` has no rows or `y` is empty.
/// - [`MlError::ShapeMismatch`] if `X` rows ≠ `y` length, or there are fewer
///   rows than fitted parameters.
/// - [`MlError::InvalidParameter`] if any entry of `X` or `y` is NaN or
///   infinite (rejected by [`Matrix::solve`]).
/// - [`MlError::SingularMatrix`] if the features are collinear, so no unique
///   least-squares solution exists.
#[derive(Debug, Clone)]
pub struct LinearRegression {
    theta: Option<Vec<f64>>,
    fit_intercept: bool,
    solver: Solver,
}

impl Default for LinearRegression {
    /// A model with an intercept and no fitted state.
    fn default() -> Self {
        Self::new()
    }
}

impl LinearRegression {
    /// Create a new `LinearRegression` with an intercept, no fitted state, and
    /// the normal-equation solver.
    #[must_use]
    pub fn new() -> Self {
        Self {
            theta: None,
            fit_intercept: true,
            solver: Solver::NormalEquation,
        }
    }

    /// Set whether to fit an intercept term.
    #[must_use]
    pub fn fit_intercept(mut self, fit: bool) -> Self {
        self.fit_intercept = fit;
        self
    }

    /// Choose the solver used by `fit`: the closed-form normal equation
    /// (`Solver::NormalEquation`) or batch gradient descent
    /// (`Solver::GradientDescent { learning_rate, max_iter, tol }`).
    ///
    /// Gradient descent minimizes `1/(2m) * ||X·w - y||^2` with gradient
    /// `Xᵀ(X·w - y) / m`; `tol` stops early when the loss change is `<= tol`.
    #[must_use]
    pub fn solver(mut self, solver: Solver) -> Self {
        self.solver = solver;
        self
    }

    /// The fitted feature coefficients `coef` (length = `X.cols()`), excluding
    /// the intercept.
    ///
    /// Returns `None` if `fit` has not been called yet.
    #[must_use]
    pub fn coef(&self) -> Option<&[f64]> {
        self.theta.as_ref().map(|t| {
            if self.fit_intercept {
                &t[1..]
            } else {
                t.as_slice()
            }
        })
    }

    /// The fitted intercept (`θ[0]`).
    ///
    /// Returns `None` if `fit` has not been called yet, or if
    /// `fit_intercept` was `false`.
    #[must_use]
    pub fn intercept(&self) -> Option<f64> {
        if !self.fit_intercept {
            return None;
        }
        self.theta.as_ref().map(|t| t[0])
    }
}

impl Estimator for LinearRegression {
    /// Fit the model to `(X, y)` using [`self.solver`](Self::solver):
    /// the normal equation (`Solver::NormalEquation`) or batch gradient
    /// descent (`Solver::GradientDescent { .. }`).
    ///
    /// Borrows `X` and `y`; keeps only the fitted `θ`.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::EmptyInput`] if `X` or `y` is empty,
    /// [`MlError::ShapeMismatch`] if their lengths disagree or there are fewer
    /// rows than parameters, [`MlError::InvalidParameter`] on non-finite input
    /// or a non-finite objective loss, and [`MlError::SingularMatrix`] for
    /// collinear features under the normal equation.
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<(), MlError> {
        if x.rows() == 0 || y.is_empty() {
            return Err(MlError::EmptyInput);
        }
        if x.rows() != y.len() {
            return Err(MlError::ShapeMismatch {
                expected: (x.rows(), x.rows()),
                got: (y.len(), 0),
            });
        }

        let n_features = x.cols();
        let n_params = if self.fit_intercept {
            n_features + 1
        } else {
            n_features
        };
        // Need at least as many rows as parameters for a unique solution.
        if x.rows() < n_params {
            return Err(MlError::ShapeMismatch {
                expected: (n_params, n_params),
                got: (x.rows(), x.rows()),
            });
        }

        let m = x.rows();
        // Build the design matrix: prepend a column of 1s for the intercept.
        let mut x_design_data: Vec<f64> = Vec::with_capacity(m * n_params);
        for r in 0..m {
            if self.fit_intercept {
                x_design_data.push(1.0);
            }
            for c in 0..n_features {
                x_design_data.push(*x.get((r, c))?);
            }
        }
        let x_design = Matrix::from_vec(m, n_params, x_design_data)?;

        match self.solver {
            Solver::NormalEquation => {
                // Normal equation: XᵀX θ = Xᵀy, solved by Gaussian elimination
                // (Matrix::solve) — no explicit inverse. `solve` validates
                // finiteness (InvalidParameter) and detects collinearity
                // (SingularMatrix).
                let xtx = x_design.transpose()?.matmul(&x_design)?;
                let xty = x_design.t_matvec(y)?;
                let theta = xtx.solve(&xty)?;

                self.theta = Some(theta);
                Ok(())
            }
            Solver::GradientDescent {
                learning_rate,
                max_iter,
                tol,
            } => {
                // Minimize MSE `1/(2m) * ||X·w - y||^2` whose gradient is
                // `Xᵀ(X·w - y) / m`. Start from zeros so the intercept, if any,
                // is learned like any other coefficient.
                let initial = vec![0.0; n_params];
                let result = gradient_descent(
                    &initial,
                    |w| {
                        // residuals = X·w - y; loss = sum(residuals^2) / (2m),
                        // gradient = Xᵀ(residuals) / m.
                        let predictions = x_design.matvec(w)?;
                        let residuals: Vec<f64> = predictions
                            .iter()
                            .zip(y.iter())
                            .map(|(&p, &t)| p - t)
                            .collect();
                        #[allow(clippy::cast_precision_loss)]
                        let m_f64 = m as f64; // row count cast; fine for ML losses.
                        let loss: f64 =
                            residuals.iter().map(|&d| d * d).sum::<f64>() / (2.0 * m_f64);
                        let grad = x_design
                            .t_matvec(&residuals)?
                            .iter()
                            .map(|&g| g / m_f64)
                            .collect();
                        Ok((loss, grad))
                    },
                    learning_rate,
                    max_iter,
                    tol,
                )?;
                self.theta = Some(result.weights);
                Ok(())
            }
        }
    }
}

impl Predictor for LinearRegression {
    /// Predict targets for `X`: `ŷ = X·coef + intercept`.
    ///
    /// Returns [`MlError::NotFitted`] if `fit` has not been called yet.
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>, MlError> {
        let theta = self.theta.as_ref().ok_or(MlError::NotFitted)?;
        let n_features = x.cols();
        let expected_n = if self.fit_intercept {
            n_features + 1
        } else {
            n_features
        };
        if theta.len() != expected_n {
            return Err(MlError::ShapeMismatch {
                expected: (expected_n, 0),
                got: (theta.len(), 0),
            });
        }

        let y_pred: Result<Vec<f64>, MlError> = (0..x.rows())
            .map(|r| {
                let mut acc = 0.0;
                if self.fit_intercept {
                    // theta[0] is the intercept (multiplied by the constant 1.0).
                    acc += theta[0];
                    for (j, &coef) in theta.iter().enumerate().skip(1) {
                        acc += coef * *x.get((r, j - 1))?;
                    }
                } else {
                    for (j, &coef) in theta.iter().enumerate() {
                        acc += coef * *x.get((r, j))?;
                    }
                }
                Ok(acc)
            })
            .collect();
        y_pred
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn hand_computed_reference_result() {
        // Two points: (0, 1) and (1, 3). With intercept, θ = [1, 2] exactly.
        // Hand-computed: X = [[1,0],[1,1]], y = [1,3];
        // XᵀX = [[2,1],[1,1]], Xᵀy = [4,3]; solving gives θ = [1,2].
        let x = Matrix::from_vec(2, 1, vec![0.0, 1.0]).unwrap();
        let y = vec![1.0, 3.0];
        let mut model = LinearRegression::new();
        model.fit(&x, &y).unwrap();
        let theta = model.theta.as_deref().unwrap();
        assert_relative_eq!(theta[0], 1.0, epsilon = 1e-10); // intercept
        assert_relative_eq!(theta[1], 2.0, epsilon = 1e-10); // slope
                                                             // coef()/intercept() accessors.
        assert_relative_eq!(model.coef().unwrap()[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(model.intercept().unwrap(), 1.0, epsilon = 1e-10);
        // Predict on a new point x = 2: 1 + 2*2 = 5.
        let x_test = Matrix::from_vec(1, 1, vec![2.0]).unwrap();
        let preds = model.predict(&x_test).unwrap();
        assert_relative_eq!(preds[0], 5.0, epsilon = 1e-10);
    }

    #[test]
    fn multi_feature_hand_computed() {
        // 4 samples, 2 features + intercept (3 params, m > n).
        // y = 1 - 2*col0 + 3*col1 exactly, so theta = [1, -2, 3].
        let x = Matrix::from_vec(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 5.0, 4.0, 8.0]).unwrap();
        let y = vec![
            1.0 - 2.0 * 1.0 + 3.0 * 2.0,
            1.0 - 2.0 * 2.0 + 3.0 * 4.0,
            1.0 - 2.0 * 3.0 + 3.0 * 5.0,
            1.0 - 2.0 * 4.0 + 3.0 * 8.0,
        ];
        let mut model = LinearRegression::new();
        model.fit(&x, &y).unwrap();
        let theta = model.theta.as_deref().unwrap();
        assert_relative_eq!(theta[0], 1.0, epsilon = 1e-9); // intercept
        assert_relative_eq!(theta[1], -2.0, epsilon = 1e-9);
        assert_relative_eq!(theta[2], 3.0, epsilon = 1e-9);
        assert_relative_eq!(model.coef().unwrap()[0], -2.0, epsilon = 1e-9);
        assert_relative_eq!(model.coef().unwrap()[1], 3.0, epsilon = 1e-9);
        assert_relative_eq!(model.intercept().unwrap(), 1.0, epsilon = 1e-9);
        let preds = model.predict(&x).unwrap();
        for (&p, &t) in preds.iter().zip(y.iter()) {
            assert_relative_eq!(p, t, epsilon = 1e-9);
        }
    }

    #[test]
    fn no_intercept() {
        // y = 3x, no intercept.
        let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
        let y = vec![3.0, 6.0, 9.0];
        let mut model = LinearRegression::new().fit_intercept(false);
        model.fit(&x, &y).unwrap();
        let theta = model.theta.as_deref().unwrap();
        assert_relative_eq!(theta[0], 3.0, epsilon = 1e-9);
        assert_relative_eq!(model.coef().unwrap()[0], 3.0, epsilon = 1e-9);
        assert_eq!(model.intercept(), None);
        let preds = model.predict(&x).unwrap();
        for (&p, &t) in preds.iter().zip(y.iter()) {
            assert_relative_eq!(p, t, epsilon = 1e-9);
        }
    }

    #[test]
    fn gradient_descent_solver_fits_linear_data() {
        // y = 1 + 2x exactly; GD should recover theta ≈ [1, 2].
        let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
        let y = vec![3.0, 5.0, 7.0];
        let mut model = LinearRegression::new().solver(Solver::GradientDescent {
            learning_rate: 0.1,
            max_iter: 100_000,
            tol: 1e-14,
        });
        model.fit(&x, &y).unwrap();
        let theta = model.theta.as_deref().unwrap();
        assert_relative_eq!(theta[0], 1.0, epsilon = 1e-4); // intercept
        assert_relative_eq!(theta[1], 2.0, epsilon = 1e-4); // slope
        let preds = model.predict(&x).unwrap();
        for (&p, &t) in preds.iter().zip(y.iter()) {
            assert_relative_eq!(p, t, epsilon = 1e-4);
        }
    }

    #[test]
    fn collinear_features_singular() {
        // col1 = 2*col0 → XᵀX singular.
        let x = Matrix::from_vec(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0]).unwrap();
        let y = vec![1.0, 2.0, 3.0];
        let mut model = LinearRegression::new();
        assert!(matches!(model.fit(&x, &y), Err(MlError::SingularMatrix)));
    }

    #[test]
    fn fewer_rows_than_parameters() {
        // 1 row, 2 params (intercept + 1 feature) → underdetermined.
        let x = Matrix::from_vec(1, 1, vec![5.0]).unwrap();
        let y = vec![7.0];
        let mut model = LinearRegression::new();
        assert!(matches!(
            model.fit(&x, &y),
            Err(MlError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn predict_before_fit_not_fitted() {
        let x = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
        let err = LinearRegression::new().predict(&x).unwrap_err();
        assert!(matches!(err, MlError::NotFitted));
    }

    #[test]
    fn empty_input_errors() {
        let x = Matrix::from_vec(0, 1, vec![]).unwrap();
        let mut model = LinearRegression::new();
        assert!(matches!(model.fit(&x, &[]), Err(MlError::EmptyInput)));
        let x = Matrix::from_vec(2, 1, vec![1.0, 2.0]).unwrap();
        assert!(matches!(model.fit(&x, &[]), Err(MlError::EmptyInput)));
    }

    #[test]
    fn shape_mismatch_rows_vs_y() {
        let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
        let y = vec![1.0, 2.0];
        let mut model = LinearRegression::new();
        let err = model.fit(&x, &y).unwrap_err();
        assert!(matches!(err, MlError::ShapeMismatch { .. }));
    }

    #[test]
    fn non_finite_input_errors() {
        let x = Matrix::from_vec(2, 1, vec![f64::NAN, 2.0]).unwrap();
        let y = vec![1.0, 2.0];
        let mut model = LinearRegression::new();
        assert!(matches!(
            model.fit(&x, &y),
            Err(MlError::InvalidParameter { .. })
        ));
        let x = Matrix::from_vec(2, 1, vec![1.0, f64::INFINITY]).unwrap();
        let y = vec![1.0, 2.0];
        assert!(matches!(
            model.fit(&x, &y),
            Err(MlError::InvalidParameter { .. })
        ));
    }
}
