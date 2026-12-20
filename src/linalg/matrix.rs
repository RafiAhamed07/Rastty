//! Row-major matrix of `f64` values.
//!
//! Math note: an `m×n` matrix holds `m*n` elements in row-major order; element
//! `(r, c)` sits at offset `r * n + c` in the backing `Vec<f64>`. Every
//! public item below carries a doc comment with a short math note and a
//! doctest example, matching the project rule that public items document
//! themselves.
//!
//! Ownership note: `get`/`rows`/`cols` borrow (`&self`) so callers keep their
//! data; only `from_vec` takes ownership of its input `Vec<f64>`.

use crate::MlError;
use std::ops::{Index, IndexMut};

/// An `m×n` matrix stored row-major as `Vec<f64>`.
///
/// # Examples
///
/// ```
/// use rustml::linalg::Matrix;
///
/// let m = Matrix::new(2, 3);
/// assert_eq!((m.rows(), m.cols()), (2, 3));
/// assert_eq!(m.get((1, 2)), Ok(&0.0));
/// ```
#[derive(Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Create a `rows × cols` matrix filled with zeros.
    ///
    /// Math note: returns the zero matrix `0_{rows×cols}`; every entry is
    /// `0.0` and indexing later yields `&0.0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::new(2, 3);
    /// assert_eq!(m.rows(), 2);
    /// assert_eq!(m.cols(), 3);
    /// assert_eq!(m.get((0, 0)), Ok(&0.0));
    /// assert_eq!(m.get((1, 2)), Ok(&0.0));
    /// ```
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Build a `Matrix` from a flat `Vec<f64>` in row-major order.
    ///
    /// Math note: `data[r * cols + c]` becomes element `(r, c)`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `data.len() != rows * cols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(m[(0, 1)], 2.0);
    /// assert_eq!(m[(1, 0)], 3.0);
    ///
    /// assert!(Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0]).is_err());
    /// ```
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, MlError> {
        let expected = rows * cols;
        if data.len() != expected {
            return Err(MlError::ShapeMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::new(5, 2);
    /// assert_eq!(m.rows(), 5);
    /// ```
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::new(5, 2);
    /// assert_eq!(m.cols(), 2);
    /// ```
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bounds-checked element access returning `Result`, never panicking.
    ///
    /// Math note: valid only when `0 <= r < rows` and `0 <= c < cols`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when the index is out of bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::new(2, 2);
    /// assert_eq!(m.get((0, 1)), Ok(&0.0));
    /// assert!(m.get((2, 0)).is_err());
    /// ```
    pub fn get(&self, (row, col): (usize, usize)) -> Result<&f64, MlError> {
        if row >= self.rows || col >= self.cols {
            return Err(MlError::ShapeMismatch {
                expected: self.rows * self.cols,
                got: row * self.cols + col,
            });
        }
        Ok(&self.data[row * self.cols + col])
    }

    /// Transpose the matrix.
    ///
    /// Math note: `transpose(self)[(c, r)] = self[(r, c)]`; an `m×n` matrix
    /// becomes `n×m`. Always succeeds — no shape restriction.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let t = m.transpose();
    /// assert_eq!((t.rows(), t.cols()), (3, 2));
    /// assert_eq!(t[(0, 1)], 4.0);
    /// ```
    #[must_use]
    pub fn transpose(&self) -> Matrix {
        let mut data = vec![0.0; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        Matrix {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    /// Verify `self` and `other` have identical dimensions.
    ///
    /// Used by the element-wise binary ops. Returns a `ShapeMismatch` error
    /// describing each matrix's total element count when they differ — even
    /// when the counts coincidentally agree (e.g. `2×3` vs `3×2`).
    fn check_same_shape(&self, other: &Matrix) -> Result<(), MlError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MlError::ShapeMismatch {
                expected: self.rows * self.cols,
                got: other.rows * other.cols,
            });
        }
        Ok(())
    }

    /// Element-wise addition: `self + other`.
    ///
    /// Math note: `(self + other)[(r, c)] = self[(r, c)] + other[(r, c)]`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `self` and `other` differ in
    /// shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
    /// let c = a.add(&b).unwrap();
    /// assert_eq!(c[(0, 0)], 6.0);
    /// assert_eq!(c[(1, 1)], 12.0);
    /// ```
    pub fn add(&self, other: &Matrix) -> Result<Matrix, MlError> {
        self.check_same_shape(other)?;
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Element-wise subtraction: `self - other`.
    ///
    /// Math note: `(self - other)[(r, c)] = self[(r, c)] - other[(r, c)]`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `self` and `other` differ in
    /// shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let a = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
    /// let b = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let c = a.sub(&b).unwrap();
    /// assert_eq!(c[(0, 0)], 4.0);
    /// assert_eq!(c[(1, 1)], 4.0);
    /// ```
    pub fn sub(&self, other: &Matrix) -> Result<Matrix, MlError> {
        self.check_same_shape(other)?;
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Element-wise (Hadamard) multiplication: `self ⊙ other`.
    ///
    /// Math note: `(self ⊙ other)[(r, c)] = self[(r, c)] * other[(r, c)]`.
    /// This is *not* matrix multiplication — see [`Matrix::matmul`].
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `self` and `other` differ in
    /// shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
    /// let c = a.mul_elementwise(&b).unwrap();
    /// assert_eq!(c[(0, 0)], 5.0);
    /// assert_eq!(c[(1, 1)], 32.0);
    /// ```
    pub fn mul_elementwise(&self, other: &Matrix) -> Result<Matrix, MlError> {
        self.check_same_shape(other)?;
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .collect();
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Matrix multiplication: `self × other`.
    ///
    /// Math note: an `m×k` matrix times a `k×n` matrix yields an `m×n`
    /// matrix where `result[(r, c)] = sum_k self[(r, k)] * other[(k, c)]`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `self.cols != other.rows`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
    /// let c = a.matmul(&b).unwrap();
    /// assert_eq!((c.rows(), c.cols()), (2, 2));
    /// assert_eq!(c[(0, 0)], 58.0);
    /// assert_eq!(c[(1, 1)], 154.0);
    /// ```
    pub fn matmul(&self, other: &Matrix) -> Result<Matrix, MlError> {
        if self.cols != other.rows {
            return Err(MlError::ShapeMismatch {
                expected: self.cols,
                got: other.rows,
            });
        }
        let mut data = vec![0.0; self.rows * other.cols];
        for r in 0..self.rows {
            for c in 0..other.cols {
                let mut acc = 0.0;
                for k in 0..self.cols {
                    acc += self.data[r * self.cols + k] * other.data[k * other.cols + c];
                }
                data[r * other.cols + c] = acc;
            }
        }
        Ok(Matrix {
            rows: self.rows,
            cols: other.cols,
            data,
        })
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    /// Index into the matrix by `(row, col)`.
    ///
    /// Math note: `m[(r, c)]` = `data[r * cols + c]`. Panics if the index is
    /// out of bounds — use [`Matrix::get`] for a non-panicking alternative.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(m[(1, 0)], 3.0);
    /// ```
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        &self.data[row * self.cols + col]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        &mut self.data[row * self.cols + col]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn new_creates_zero_matrix() {
        let m = Matrix::new(2, 3);
        assert_eq!((m.rows(), m.cols()), (2, 3));
        assert_eq!(m.data.len(), 6);
        assert!(m.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn from_vec_valid() {
        let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 2);
        assert_eq!(m.get((0, 0)), Ok(&1.0));
        assert_eq!(m.get((1, 1)), Ok(&4.0));
    }

    #[test]
    fn from_vec_wrong_length_err() {
        let err = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0]).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: 4,
                got: 3
            }
        );
    }

    #[test]
    fn indexing_read_write() {
        let mut m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(m[(0, 1)], 2.0);
        m[(1, 0)] = 9.0;
        assert_eq!(m[(1, 0)], 9.0);
        assert_eq!(m.get((1, 0)), Ok(&9.0));
    }

    #[test]
    fn get_out_of_bounds_err() {
        let m = Matrix::new(2, 2);
        assert!(m.get((2, 0)).is_err());
        assert!(m.get((0, 2)).is_err());
    }

    #[test]
    fn hand_computed_reference_result() {
        // Hand-computed: from_vec lays out `vec![1,2,3,4]` as
        // [[1, 2],
        //  [3, 4]] in row-major order.
        let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 1)], 2.0);
        assert_eq!(m[(1, 0)], 3.0);
        assert_eq!(m[(1, 1)], 4.0);
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 2);
    }

    // --- transpose ---

    #[test]
    fn transpose_hand_computed() {
        // Hand-computed: [[1, 2, 3], [4, 5, 6]] (2x3) transposes to
        // [[1, 4], [2, 5], [3, 6]] (3x2).
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = m.transpose();
        assert_eq!((t.rows(), t.cols()), (3, 2));
        assert_eq!(t[(0, 0)], 1.0);
        assert_eq!(t[(0, 1)], 4.0);
        assert_eq!(t[(1, 0)], 2.0);
        assert_eq!(t[(1, 1)], 5.0);
        assert_eq!(t[(2, 0)], 3.0);
        assert_eq!(t[(2, 1)], 6.0);
        // Original unchanged (borrow, not consume).
        assert_eq!(m[(0, 2)], 3.0);
    }

    #[test]
    fn transpose_double_returns_original() {
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = m.transpose().transpose();
        assert_eq!((t.rows(), t.cols()), (2, 3));
        assert_eq!(t.data, m.data);
    }

    // --- add ---

    #[test]
    fn add_hand_computed() {
        // Hand-computed element-wise sum:
        // [[1, 2, 3]] + [[10, 20, 30]] = [[11, 22, 33]].
        let a = Matrix::from_vec(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
        let b = Matrix::from_vec(1, 3, vec![10.0, 20.0, 30.0]).unwrap();
        let c = a.add(&b).unwrap();
        assert_eq!(c[(0, 0)], 11.0);
        assert_eq!(c[(0, 1)], 22.0);
        assert_eq!(c[(0, 2)], 33.0);
    }

    #[test]
    fn add_shape_mismatch_err() {
        // 2x3 vs 3x2 differ in shape even though both hold 6 elements.
        let a = Matrix::new(2, 3);
        let b = Matrix::new(3, 2);
        let err = a.add(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: 6,
                got: 6
            }
        );
    }

    // --- sub ---

    #[test]
    fn sub_hand_computed() {
        // Hand-computed element-wise difference:
        // [[10, 20, 30]] - [[1, 2, 3]] = [[9, 18, 27]].
        let a = Matrix::from_vec(1, 3, vec![10.0, 20.0, 30.0]).unwrap();
        let b = Matrix::from_vec(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
        let c = a.sub(&b).unwrap();
        assert_eq!(c[(0, 0)], 9.0);
        assert_eq!(c[(0, 1)], 18.0);
        assert_eq!(c[(0, 2)], 27.0);
    }

    #[test]
    fn sub_shape_mismatch_err() {
        let a = Matrix::new(2, 3);
        let b = Matrix::new(3, 2);
        let err = a.sub(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: 6,
                got: 6
            }
        );
    }

    // --- mul_elementwise ---

    #[test]
    fn mul_elementwise_hand_computed() {
        // Hand-computed element-wise (Hadamard) product:
        // [[1, 2, 3]] ⊙ [[10, 20, 30]] = [[10, 40, 90]].
        let a = Matrix::from_vec(1, 3, vec![1.0, 2.0, 3.0]).unwrap();
        let b = Matrix::from_vec(1, 3, vec![10.0, 20.0, 30.0]).unwrap();
        let c = a.mul_elementwise(&b).unwrap();
        assert_eq!(c[(0, 0)], 10.0);
        assert_eq!(c[(0, 1)], 40.0);
        assert_eq!(c[(0, 2)], 90.0);
    }

    #[test]
    fn mul_elementwise_shape_mismatch_err() {
        let a = Matrix::new(2, 3);
        let b = Matrix::new(3, 2);
        let err = a.mul_elementwise(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: 6,
                got: 6
            }
        );
    }

    // --- matmul ---

    #[test]
    fn matmul_hand_computed() {
        // Hand-computed: [[1, 2, 3], [4, 5, 6]] (2x3) x
        // [[7, 8], [9, 10], [11, 12]] (3x2) =
        // [[58, 64], [139, 154]] (2x2).
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!((c.rows(), c.cols()), (2, 2));
        assert_eq!(c[(0, 0)], 58.0);
        assert_eq!(c[(0, 1)], 64.0);
        assert_eq!(c[(1, 0)], 139.0);
        assert_eq!(c[(1, 1)], 154.0);
    }

    #[test]
    fn matmul_shape_mismatch_err() {
        // 2x3 vs 2x3: self.cols (3) != other.rows (2).
        let a = Matrix::new(2, 3);
        let b = Matrix::new(2, 3);
        let err = a.matmul(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: 3,
                got: 2
            }
        );
    }

    #[test]
    fn matmul_2x3_by_3x2_matches_hand_computation() {
        // Hand-computed on paper: C[i][j] = row i of A dot column j of B
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();

        let c = a.matmul(&b).unwrap();

        assert_eq!(c.rows(), 2);
        assert_eq!(c.cols(), 2);
        assert_relative_eq!(c[(0, 0)], 58.0);
        assert_relative_eq!(c[(0, 1)], 64.0);
        assert_relative_eq!(c[(1, 0)], 139.0);
        assert_relative_eq!(c[(1, 1)], 154.0);
    }

    #[test]
    fn matmul_shape_mismatch_returns_error() {
        // 2x3 times 2x3: inner dimensions (3 and 2) don't match
        let a = Matrix::from_vec(2, 3, vec![1.0; 6]).unwrap();
        let b = Matrix::from_vec(2, 3, vec![1.0; 6]).unwrap();
        assert!(matches!(a.matmul(&b), Err(MlError::ShapeMismatch { .. })));
    }

    // --- zero-sized matrices ---

    #[test]
    fn zero_sized_new() {
        // new(0, 3) is a 0x3 matrix with no elements; rows/cols still report.
        let m = Matrix::new(0, 3);
        assert_eq!((m.rows(), m.cols()), (0, 3));
        assert_eq!(m.data.len(), 0);
        // get on any row is out of bounds.
        assert!(m.get((0, 0)).is_err());
    }

    #[test]
    fn zero_sized_transpose() {
        // Transpose of a 0x3 matrix is a 3x0 matrix, still empty.
        let m = Matrix::new(0, 3);
        let t = m.transpose();
        assert_eq!((t.rows(), t.cols()), (3, 0));
        assert_eq!(t.data.len(), 0);
    }

    #[test]
    fn zero_sized_matmul() {
        // k=0: a 2x0 times a 0x3 yields a 2x3 zero matrix (empty inner sum).
        let a = Matrix::new(2, 0);
        let b = Matrix::new(0, 3);
        let c = a.matmul(&b).unwrap();
        assert_eq!((c.rows(), c.cols()), (2, 3));
        assert!(c.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn zero_sized_add() {
        // Same zero shape adds fine, yielding an empty 0x3 matrix.
        let a = Matrix::new(0, 3);
        let b = Matrix::new(0, 3);
        let c = a.add(&b).unwrap();
        assert_eq!((c.rows(), c.cols()), (0, 3));
        assert_eq!(c.data.len(), 0);
    }
}
