//! Batch gradient descent.
//!
//! Math note: given an objective `L(w)` that returns `(loss, gradient)` for a
//! parameter vector `w`, iterate
//!
//! ```text
//! w ← w - lr · ∇L(w)
//! ```
//!
//! until `|L(w_new) - L(w)| <= tol` (converged) or `max_iter` iterations pass.
//!
//! # Examples
//!
//! Minimize `L(w) = (w - 3)^2`, whose minimum is `0` at `w = 3`.
//!
//! ```
//! use rustml::optim::gradient_descent;
//!
//! let result = gradient_descent(
//!     &[0.0],
//!     |w| Ok(((w[0] - 3.0).powi(2), vec![2.0 * (w[0] - 3.0)])),
//!     0.1,
//!     1000,
//!     1e-14,
//! )
//! .unwrap();
//! assert!(result.converged);
//! assert!((result.weights[0] - 3.0).abs() < 1e-6);
//! assert!(*result.loss_history.last().unwrap() < 1e-10);
//! # Ok::<(), rustml::MlError>(())
//! ```
use crate::MlError;

/// Result of a gradient-descent run.
///
/// `weights` are the final parameters, `loss_history` holds the loss at the
/// initial point and after every iteration, `iterations` is the number of
/// gradient steps taken, and `converged` is `true` when the loss change fell
/// below `tol` before `max_iter` was exhausted.
#[derive(Debug, Clone, PartialEq)]
pub struct GdResult {
    pub weights: Vec<f64>,
    pub loss_history: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

/// Choice of solver for a fitted model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Solver {
    /// Closed-form solution (normal equation).
    NormalEquation,
    /// Batch gradient descent with these hyperparameters.
    GradientDescent {
        learning_rate: f64,
        max_iter: usize,
        tol: f64,
    },
}

/// Run batch gradient descent on `objective` starting from `init_weights`.
///
/// `objective(w)` must return `(L(w), ∇L(w))`. The loss at the initial point
/// is recorded first, then each iteration takes one gradient step and records
/// the new loss. Stops early when `|L_new - L| <= tol`.
///
/// # Errors
///
/// - `MlError::EmptyInput` if `init_weights` is empty.
/// - `MlError::InvalidParameter` if `learning_rate` is not positive and finite,
///   `max_iter` is zero, `tol` is negative, or the objective returns a
///   non-finite loss.
/// - `MlError::ShapeMismatch` if the gradient returned by `objective` has a
///   different length than `init_weights`.
pub fn gradient_descent(
    init_weights: &[f64],
    mut objective: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), MlError>,
    learning_rate: f64,
    max_iter: usize,
    tol: f64,
) -> Result<GdResult, MlError> {
    if init_weights.is_empty() {
        return Err(MlError::EmptyInput);
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err(MlError::InvalidParameter(format!(
            "learning_rate must be positive and finite, got {learning_rate}"
        )));
    }
    if max_iter == 0 {
        return Err(MlError::InvalidParameter(
            "max_iter must be greater than 0".to_string(),
        ));
    }
    if tol.is_nan() || tol < 0.0 {
        return Err(MlError::InvalidParameter(format!(
            "tol must be >= 0, got {tol}"
        )));
    }

    let mut weights = init_weights.to_vec();
    let (mut loss, mut grad) = objective(&weights)?;
    if !loss.is_finite() {
        return Err(MlError::InvalidParameter(
            "objective returned a non-finite loss".to_string(),
        ));
    }
    if grad.len() != weights.len() {
        return Err(MlError::ShapeMismatch {
            expected: (weights.len(), 0),
            got: (grad.len(), 0),
        });
    }

    let mut loss_history = vec![loss];
    let mut iterations = 0;
    let mut converged = false;

    for iter in 1..=max_iter {
        // Gradient step: w ← w - lr·∇L(w), in place so no extra allocation.
        for (w, &g) in weights.iter_mut().zip(grad.iter()) {
            *w -= learning_rate * g;
        }

        let (new_loss, new_grad) = objective(&weights)?;
        if !new_loss.is_finite() {
            return Err(MlError::InvalidParameter(
                "objective returned a non-finite loss".to_string(),
            ));
        }
        if new_grad.len() != weights.len() {
            return Err(MlError::ShapeMismatch {
                expected: (weights.len(), 0),
                got: (new_grad.len(), 0),
            });
        }

        loss_history.push(new_loss);
        iterations = iter;
        if (new_loss - loss).abs() <= tol {
            converged = true;
            break;
        }
        loss = new_loss;
        grad = new_grad;
    }

    Ok(GdResult {
        weights,
        loss_history,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn quadratic_converges_to_known_minimum() {
        // L(w) = (w - 3)^2, min 0 at w = 3; ∇L = 2(w - 3).
        let result = gradient_descent(
            &[0.0],
            |w| Ok(((w[0] - 3.0).powi(2), vec![2.0 * (w[0] - 3.0)])),
            0.1,
            100_000,
            1e-15,
        )
        .unwrap();
        assert!(result.converged);
        assert_relative_eq!(result.weights[0], 3.0, epsilon = 1e-6);
        assert!(result.loss_history[0] > *result.loss_history.last().unwrap());
    }

    #[test]
    fn multidimensional_quadratic() {
        // L(w) = (w0-1)^2 + (w1+2)^2, min at w = [1, -2].
        let result = gradient_descent(
            &[0.0, 0.0],
            |w| {
                Ok((
                    (w[0] - 1.0).powi(2) + (w[1] + 2.0).powi(2),
                    vec![2.0 * (w[0] - 1.0), 2.0 * (w[1] + 2.0)],
                ))
            },
            0.1,
            100_000,
            1e-15,
        )
        .unwrap();
        assert!(result.converged);
        assert_relative_eq!(result.weights[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(result.weights[1], -2.0, epsilon = 1e-6);
    }

    #[test]
    fn hits_iteration_cap_without_converging() {
        // Tiny learning rate on a flat-ish curve: won't converge in 1 step.
        let result = gradient_descent(
            &[0.0],
            |w| Ok(((w[0] - 3.0).powi(2), vec![2.0 * (w[0] - 3.0)])),
            1e-9,
            1,
            1e-12,
        )
        .unwrap();
        assert!(!result.converged);
        assert_eq!(result.iterations, 1);
        assert_eq!(result.loss_history.len(), 2); // initial + 1 iteration
    }

    #[test]
    fn empty_weights_error() {
        let err = gradient_descent(&[], |_| Ok((0.0, vec![])), 0.1, 10, 1e-8).unwrap_err();
        assert!(matches!(err, MlError::EmptyInput));
    }

    #[test]
    fn bad_learning_rate_errors() {
        for lr in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let err = gradient_descent(&[1.0], |_| Ok((1.0, vec![1.0])), lr, 10, 1e-8).unwrap_err();
            assert!(matches!(err, MlError::InvalidParameter { .. }), "lr={lr}");
        }
    }

    #[test]
    fn zero_max_iter_error() {
        let err = gradient_descent(&[1.0], |_| Ok((1.0, vec![1.0])), 0.1, 0, 1e-8).unwrap_err();
        assert!(matches!(err, MlError::InvalidParameter { .. }));
    }

    #[test]
    fn negative_tol_error() {
        let err = gradient_descent(&[1.0], |_| Ok((1.0, vec![1.0])), 0.1, 10, -1.0).unwrap_err();
        assert!(matches!(err, MlError::InvalidParameter { .. }));
        let err =
            gradient_descent(&[1.0], |_| Ok((1.0, vec![1.0])), 0.1, 10, f64::NAN).unwrap_err();
        assert!(matches!(err, MlError::InvalidParameter { .. }));
    }

    #[test]
    fn non_finite_loss_errors() {
        let err =
            gradient_descent(&[1.0], |_| Ok((f64::NAN, vec![1.0])), 0.1, 10, 1e-8).unwrap_err();
        assert!(matches!(err, MlError::InvalidParameter { .. }));
        let err = gradient_descent(&[1.0], |_| Ok((f64::INFINITY, vec![1.0])), 0.1, 10, 1e-8)
            .unwrap_err();
        assert!(matches!(err, MlError::InvalidParameter { .. }));
    }

    #[test]
    fn gradient_length_mismatch_error() {
        let err = gradient_descent(
            &[1.0, 2.0],
            |_| Ok((1.0, vec![1.0])), // length 1 != 2
            0.1,
            10,
            1e-8,
        )
        .unwrap_err();
        assert!(matches!(err, MlError::ShapeMismatch { .. }));
    }
}
