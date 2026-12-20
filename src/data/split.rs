//! Train/test split with a seeded RNG.
//!
//! Math note: rows of `X` are shuffled with a Fisher-Yates shuffle (via
//! `rand::seq::SliceRandom::shuffle` on a seeded `StdRng`), then the first
//! `n - test_size` rows go to train and the rest to test, where
//! `test_size = ceil(test_ratio * n)`.
//!
//! Ownership note: `X` is borrowed; `y` is borrowed; the returned `Split`
//! owns its own `Matrix`/`Vec<f64>` copies.

use crate::linalg::Matrix;
use crate::MlError;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

/// The result of [`train_test_split`].
///
/// `x_train`/`y_train` are the training rows/targets, `x_test`/`y_test` the
/// test rows/targets. Row order within each side follows the shuffled order.
#[derive(Debug)]
pub struct Split {
    pub x_train: Matrix,
    pub x_test: Matrix,
    pub y_train: Vec<f64>,
    pub y_test: Vec<f64>,
}

/// Split `(X, y)` into train and test sets with a seeded RNG.
///
/// Math note: `test_size = ceil(test_ratio * n)`, `train_size = n - test_size`.
/// A Fisher-Yates shuffle of row indices `0..n` (seeded `StdRng`) decides
/// which rows go where, so the same `(seed, X, y)` always yields the same
/// split.
///
/// # Errors
///
/// - `MlError::InvalidParameter` when `test_ratio` is not strictly in
///   `(0, 1)`, or when the split would leave 0 rows in train or test.
/// - `MlError::EmptyInput` when `X` has no rows.
/// - `MlError::ShapeMismatch` when `y.len() != X.rows()`.
///
/// # Examples
///
/// ```
/// use rustml::data::train_test_split;
/// use rustml::linalg::Matrix;
///
/// let x = Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let y = vec![10.0, 20.0, 30.0, 40.0];
/// let split = train_test_split(&x, &y, 0.5, 42).unwrap();
/// assert_eq!(split.x_train.rows() + split.x_test.rows(), 4);
/// assert_eq!(split.y_train.len() + split.y_test.len(), 4);
/// ```
pub fn train_test_split(
    x: &Matrix,
    y: &[f64],
    test_ratio: f64,
    seed: u64,
) -> Result<Split, MlError> {
    if test_ratio.is_nan() || test_ratio <= 0.0 || test_ratio >= 1.0 {
        return Err(MlError::InvalidParameter(format!(
            "test_ratio must be strictly between 0 and 1, got {test_ratio}"
        )));
    }
    if x.rows() == 0 {
        return Err(MlError::EmptyInput);
    }
    if y.len() != x.rows() {
        return Err(MlError::ShapeMismatch {
            expected: (x.rows(), 0),
            got: (y.len(), 0),
        });
    }

    let n = x.rows();
    // cast_sign_loss / cast_possible_truncation / cast_precision_loss:
    // test_ratio is in (0, 1) (validated above) and n is a row count, so
    // test_ratio * n fits in f64 exactly for any realistic dataset and the
    // ceil result is a small, non-negative usize.
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    let test_size = (test_ratio * n as f64).ceil() as usize;
    let train_size = n - test_size;
    if train_size == 0 || test_size == 0 {
        return Err(MlError::InvalidParameter(format!(
            "test_ratio {test_ratio} leaves 0 rows in train or test for n={n}"
        )));
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(&mut rng);

    let (train_idx, test_idx) = indices.split_at(train_size);
    let x_train = x.select_rows(train_idx)?;
    let x_test = x.select_rows(test_idx)?;
    let y_train: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
    let y_test: Vec<f64> = test_idx.iter().map(|&i| y[i]).collect();

    Ok(Split {
        x_train,
        x_test,
        y_train,
        y_test,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn sample_data() -> (Matrix, Vec<f64>) {
        let x = Matrix::from_vec(6, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let y = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        (x, y)
    }

    #[test]
    fn split_row_counts() {
        let (x, y) = sample_data();
        let split = train_test_split(&x, &y, 0.5, 1).unwrap();
        assert_eq!(split.x_train.rows() + split.x_test.rows(), 6);
        assert_eq!(split.y_train.len() + split.y_test.len(), 6);
        assert_eq!(split.x_train.cols(), 1);
        assert_eq!(split.x_test.cols(), 1);
    }

    #[test]
    fn split_deterministic_same_seed() {
        let (x, y) = sample_data();
        let a = train_test_split(&x, &y, 0.5, 7).unwrap();
        let b = train_test_split(&x, &y, 0.5, 7).unwrap();
        assert_eq!(a.x_train.rows(), b.x_train.rows());
        assert_eq!(a.x_test.rows(), b.x_test.rows());
        assert_eq!(a.y_train, b.y_train);
        assert_eq!(a.y_test, b.y_test);
    }

    #[test]
    fn split_different_seed_different_split() {
        let (x, y) = sample_data();
        let a = train_test_split(&x, &y, 0.5, 1).unwrap();
        let b = train_test_split(&x, &y, 0.5, 2).unwrap();
        // Concatenate train rows then test rows: this is the full shuffled
        // permutation, which must differ between seeds.
        let mut order_a: Vec<f64> = Vec::new();
        let mut order_b: Vec<f64> = Vec::new();
        for r in 0..a.x_train.rows() {
            order_a.push(*a.x_train.get((r, 0)).unwrap());
            order_b.push(*b.x_train.get((r, 0)).unwrap());
        }
        for r in 0..a.x_test.rows() {
            order_a.push(*a.x_test.get((r, 0)).unwrap());
            order_b.push(*b.x_test.get((r, 0)).unwrap());
        }
        assert_ne!(order_a, order_b);
    }

    #[test]
    fn split_invalid_test_ratio() {
        let (x, y) = sample_data();
        for bad in [0.0, 1.0, -0.1, 1.1, f64::NAN] {
            assert!(
                train_test_split(&x, &y, bad, 1).is_err(),
                "test_ratio {bad} should be invalid"
            );
        }
    }

    #[test]
    fn split_empty_x_err() {
        let x = Matrix::new(0, 2).unwrap();
        let err = train_test_split(&x, &[], 0.5, 1).unwrap_err();
        assert!(matches!(err, MlError::EmptyInput));
    }

    #[test]
    fn split_shape_mismatch_err() {
        let (x, y) = sample_data();
        let err = train_test_split(&x, &y[..3], 0.5, 1).unwrap_err();
        assert!(matches!(err, MlError::ShapeMismatch { .. }));
    }

    #[test]
    fn split_too_few_rows_err() {
        // n == 1: any split leaves 0 rows on one side.
        let x = Matrix::new(1, 1).unwrap();
        let y = vec![1.0];
        assert!(train_test_split(&x, &y, 0.5, 1).is_err());
    }

    #[test]
    fn split_rows_are_permutation() {
        let (x, y) = sample_data();
        let split = train_test_split(&x, &y, 0.5, 3).unwrap();
        let mut seen: Vec<f64> = Vec::new();
        for r in 0..split.x_train.rows() {
            seen.push(*split.x_train.get((r, 0)).unwrap());
        }
        for r in 0..split.x_test.rows() {
            seen.push(*split.x_test.get((r, 0)).unwrap());
        }
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(seen, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_relative_eq!(
            split.y_train.iter().sum::<f64>() + split.y_test.iter().sum::<f64>(),
            210.0
        );
    }
}
