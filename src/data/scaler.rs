//! Feature-wise standardization (zero mean, unit variance).
//!
//! Math note: for each column `j`, `transform(X)[(i, j)] = (X[(i, j)] -
//! mean[j]) / scale[j]`, where `mean[j]` and `scale[j]` (the population
//! standard deviation) are learned by `fit`. A constant column gets `scale =
//! 1` so it is centered to zero without dividing by zero.
//!
//! Ownership note: `fit`/`transform` borrow `X`; the scaler owns the fitted
//! `(mean, scale)` pair in a single `Option<...>`.

use crate::linalg::Matrix;
use crate::traits::Transformer;
use crate::MlError;

/// Standardizes features by removing the mean and scaling to unit variance.
///
/// Population standard deviation is used (`sqrt(sum((x - mean)^2) / n)`).
/// Fitted state lives in a single `Option<(Vec<f64>, Vec<f64>)>`; `transform`
/// before `fit` returns `MlError::NotFitted`.
///
/// # Examples
///
/// ```
/// use rustml::data::StandardScaler;
/// use rustml::linalg::Matrix;
/// use rustml::traits::Transformer;
///
/// let x = Matrix::from_vec(4, 2, vec![
///     1.0, 2.0,
///     2.0, 4.0,
///     3.0, 6.0,
///     4.0, 8.0,
/// ]).unwrap();
/// let mut scaler = StandardScaler::new();
/// scaler.fit(&x).unwrap();
/// let z = scaler.transform(&x).unwrap();
/// // Each column now has mean ≈ 0 and population std ≈ 1.
/// assert!((z.get((0, 0)).unwrap() + z.get((3, 0)).unwrap()).abs() < 1e-9);
/// ```
pub struct StandardScaler {
    fitted: Option<(Vec<f64>, Vec<f64>)>,
}

impl StandardScaler {
    /// Create an unfitted `StandardScaler`.
    ///
    /// Math note: no fitted parameters yet; every accessor returns `None`
    /// until `fit` is called.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::data::StandardScaler;
    ///
    /// let scaler = StandardScaler::new();
    /// assert!(scaler.mean().is_none());
    /// assert!(scaler.scale().is_none());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self { fitted: None }
    }

    /// Returns the per-column mean learned by `fit`, or `None` if unfitted.
    ///
    /// Math note: entry `j` is `mean[j]`, the column `j` mean from `fit`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::data::StandardScaler;
    /// use rustml::linalg::Matrix;
    /// use rustml::traits::Transformer;
    ///
    /// let x = Matrix::from_vec(2, 1, vec![1.0, 3.0]).unwrap();
    /// let mut scaler = StandardScaler::new();
    /// assert!(scaler.mean().is_none());
    /// scaler.fit(&x).unwrap();
    /// assert_eq!(scaler.mean().unwrap(), vec![2.0]);
    /// ```
    #[must_use]
    pub fn mean(&self) -> Option<&[f64]> {
        self.fitted.as_ref().map(|(m, _)| m.as_slice())
    }

    /// Returns the per-column scale learned by `fit`, or `None` if unfitted.
    ///
    /// Math note: entry `j` is `scale[j]`, the column `j` population std from
    /// `fit` (or `1` for a constant column).
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::data::StandardScaler;
    /// use rustml::linalg::Matrix;
    /// use rustml::traits::Transformer;
    ///
    /// let x = Matrix::from_vec(2, 1, vec![1.0, 3.0]).unwrap();
    /// let mut scaler = StandardScaler::new();
    /// assert!(scaler.scale().is_none());
    /// scaler.fit(&x).unwrap();
    /// assert_eq!(scaler.scale().unwrap(), vec![1.0]);
    /// ```
    #[must_use]
    pub fn scale(&self) -> Option<&[f64]> {
        self.fitted.as_ref().map(|(_, s)| s.as_slice())
    }
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl Transformer for StandardScaler {
    fn fit(&mut self, x: &Matrix) -> Result<(), MlError> {
        if x.rows() == 0 || x.cols() == 0 {
            return Err(MlError::EmptyInput);
        }
        let n = x.rows();
        let cols = x.cols();
        let mut mean = vec![0.0; cols];
        // Column sums: borrow X; propagate get errors instead of unwrapping.
        // Matrix is row-major and exposes no row-slice iterator, so column
        // access requires indexed get((r, c)).
        #[allow(clippy::needless_range_loop)]
        for r in 0..n {
            for (c, m) in mean.iter_mut().enumerate() {
                *m += *x.get((r, c))?;
            }
        }
        // cast_precision_loss: `n` is a row count; any realistic dataset has
        // far fewer than 2^53 rows, so the f64 conversion is exact here.
        #[allow(clippy::cast_precision_loss)]
        let n_f64 = n as f64;
        for v in &mut mean {
            *v /= n_f64;
        }
        // Population variance: sum((x - mean)^2) / n.
        let mut var = vec![0.0; cols];
        #[allow(clippy::needless_range_loop)]
        for r in 0..n {
            for (c, v) in var.iter_mut().enumerate() {
                let d = *x.get((r, c))? - mean[c];
                *v += d * d;
            }
        }
        let mut scale = vec![0.0; cols];
        for (c, s) in scale.iter_mut().enumerate() {
            *s = (var[c] / n_f64).sqrt();
            if *s == 0.0 {
                // Constant column: center to zero, avoid divide-by-zero.
                *s = 1.0;
            }
        }
        self.fitted = Some((mean, scale));
        Ok(())
    }

    fn transform(&self, x: &Matrix) -> Result<Matrix, MlError> {
        let (mean, scale) = self.fitted.as_ref().ok_or(MlError::NotFitted)?;
        if x.rows() == 0 {
            return Err(MlError::EmptyInput);
        }
        if x.cols() != mean.len() {
            return Err(MlError::ShapeMismatch {
                expected: (mean.len(), 0),
                got: (x.cols(), 0),
            });
        }
        let mut data = Vec::with_capacity(x.rows() * x.cols());
        // borrow X; propagate get errors instead of unwrapping.
        #[allow(clippy::needless_range_loop)]
        for r in 0..x.rows() {
            for c in 0..x.cols() {
                data.push((*x.get((r, c))? - mean[c]) / scale[c]);
            }
        }
        Matrix::from_vec(x.rows(), x.cols(), data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn fit_transform_hand_computed() {
        // Column 0: [1, 2, 3, 4], mean 2.5, pop std sqrt(1.25) ≈ 1.118034.
        // Column 1: [2, 4, 6, 8], mean 5, pop std sqrt(5) ≈ 2.236068.
        let x = Matrix::from_vec(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(&x).unwrap();
        let z = scaler.transform(&x).unwrap();
        assert_eq!((z.rows(), z.cols()), (4, 2));
        // Column 0 standardized values.
        assert_relative_eq!(*z.get((0, 0)).unwrap(), -1.341_641, epsilon = 1e-4);
        assert_relative_eq!(*z.get((3, 0)).unwrap(), 1.341_641, epsilon = 1e-4);
        // Column mean ≈ 0, std ≈ 1.
        let c0_mean = (0..4).map(|r| *z.get((r, 0)).unwrap()).sum::<f64>() / 4.0;
        assert_relative_eq!(c0_mean, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn constant_column_scale_one() {
        // Column 0 constant at 7: centered to 0, scale forced to 1.
        let x = Matrix::from_vec(3, 2, vec![7.0, 1.0, 7.0, 2.0, 7.0, 3.0]).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(&x).unwrap();
        let z = scaler.transform(&x).unwrap();
        assert_relative_eq!(*z.get((0, 0)).unwrap(), 0.0);
        assert_relative_eq!(*z.get((1, 0)).unwrap(), 0.0);
        assert_relative_eq!(*z.get((2, 0)).unwrap(), 0.0);
    }

    #[test]
    fn transform_before_fit_err() {
        let scaler = StandardScaler::new();
        let x = Matrix::new(2, 2).unwrap();
        assert!(matches!(scaler.transform(&x), Err(MlError::NotFitted)));
    }

    #[test]
    fn transform_shape_mismatch_err() {
        let mut scaler = StandardScaler::new();
        let x = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        scaler.fit(&x).unwrap();
        let wrong = Matrix::new(2, 3).unwrap();
        assert!(matches!(
            scaler.transform(&wrong),
            Err(MlError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn fit_empty_x_err() {
        let mut scaler = StandardScaler::new();
        let x = Matrix::new(0, 2).unwrap();
        assert!(matches!(scaler.fit(&x), Err(MlError::EmptyInput)));
    }

    #[test]
    fn transform_empty_x_err() {
        let mut scaler = StandardScaler::new();
        let x = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        scaler.fit(&x).unwrap();
        let empty = Matrix::new(0, 2).unwrap();
        assert!(matches!(scaler.transform(&empty), Err(MlError::EmptyInput)));
    }

    // --- new: scikit-learn reference test ---
    #[test]
    fn reference_matches_scikit_learn() {
        // values from scikit-learn StandardScaler, generated by scripts/reference_scaler.py
        let x = Matrix::from_vec(
            4,
            3,
            vec![
                1.0, 10.0, 5.0, 2.0, 20.0, 5.0, 3.0, 30.0, 5.0, 4.0, 40.0, 5.0,
            ],
        )
        .unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(&x).unwrap();
        let z = scaler.transform(&x).unwrap();
        assert_eq!((z.rows(), z.cols()), (4, 3));
        // Column 0: [1, 2, 3, 4], mean 2.5, scale 1.118_033_99.
        assert_relative_eq!(*z.get((0, 0)).unwrap(), -1.341_640_79, epsilon = 1e-6);
        assert_relative_eq!(*z.get((1, 0)).unwrap(), -0.447_213_6, epsilon = 1e-6);
        assert_relative_eq!(*z.get((2, 0)).unwrap(), 0.447_213_6, epsilon = 1e-6);
        assert_relative_eq!(*z.get((3, 0)).unwrap(), 1.341_640_79, epsilon = 1e-6);
        // Column 1: [10, 20, 30, 40], mean 25.0, scale 11.180_339_89.
        assert_relative_eq!(*z.get((0, 1)).unwrap(), -1.341_640_79, epsilon = 1e-6);
        assert_relative_eq!(*z.get((1, 1)).unwrap(), -0.447_213_6, epsilon = 1e-6);
        assert_relative_eq!(*z.get((2, 1)).unwrap(), 0.447_213_6, epsilon = 1e-6);
        assert_relative_eq!(*z.get((3, 1)).unwrap(), 1.341_640_79, epsilon = 1e-6);
        // Column 2 is constant at 5: centered to 0, scale forced to 1.
        for r in 0..4 {
            assert_relative_eq!(*z.get((r, 2)).unwrap(), 0.0, epsilon = 1e-6);
        }
        // Accessors expose the fitted mean and scale.
        let mean = scaler.mean().unwrap();
        assert_relative_eq!(mean[0], 2.5, epsilon = 1e-6);
        assert_relative_eq!(mean[1], 25.0, epsilon = 1e-6);
        assert_relative_eq!(mean[2], 5.0, epsilon = 1e-6);
        let scale = scaler.scale().unwrap();
        assert_relative_eq!(scale[0], 1.118_033_99, epsilon = 1e-6);
        assert_relative_eq!(scale[1], 11.180_339_89, epsilon = 1e-6);
        assert_relative_eq!(scale[2], 1.0, epsilon = 1e-6);
    }

    // --- new: fit_transform matches fit then transform ---
    #[test]
    fn fit_transform_matches_fit_then_transform() {
        let x = Matrix::from_vec(4, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let mut scaler_a = StandardScaler::new();
        scaler_a.fit(&x).unwrap();
        let z_a = scaler_a.transform(&x).unwrap();

        let mut scaler_b = StandardScaler::new();
        let z_b = scaler_b.fit_transform(&x).unwrap();

        assert_eq!((z_a.rows(), z_a.cols()), (z_b.rows(), z_b.cols()));
        for r in 0..z_a.rows() {
            for c in 0..z_a.cols() {
                assert_relative_eq!(
                    *z_a.get((r, c)).unwrap(),
                    *z_b.get((r, c)).unwrap(),
                    epsilon = 1e-12
                );
            }
        }
    }

    // --- new: NaN input test ---
    #[test]
    fn nan_input_propagates_without_panic() {
        // A NaN in the input must propagate through fit/transform rather than
        // panicking; at least one standardized output is NaN.
        let x = Matrix::from_vec(3, 1, vec![1.0, f64::NAN, 3.0]).unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(&x).unwrap();
        let z = scaler.transform(&x).unwrap();
        assert!(
            z.get((0, 0)).unwrap().is_nan()
                || z.get((1, 0)).unwrap().is_nan()
                || z.get((2, 0)).unwrap().is_nan()
        );
    }
}
