//! Row-major matrix of `f64` values.
//!
//! Math note: an `m×n` matrix holds `m*n` elements in row-major order; element
//! `(r, c)` sits at offset `r * n + c` in the backing `Vec<f64>`. Every
//! public item below carries a doc comment with a short math note and a
//! doctest example, matching the project rule that public items document
//! themselves.
//!
//! Ownership note: `get`/`get_mut`/`rows`/`cols` borrow (`&self`) so callers
//! keep their data; only `from_vec` takes ownership of its input `Vec<f64>`.

use crate::MlError;
use std::fmt;

/// An `m×n` matrix stored row-major as `Vec<f64>`.
///
/// # Examples
///
/// ```
/// use rustml::linalg::Matrix;
///
/// let m = Matrix::new(2, 3).unwrap();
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
    /// # Errors
    ///
    /// Returns `MlError::InvalidParameter` when `rows * cols` would overflow
    /// `usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::new(2, 3).unwrap();
    /// assert_eq!(m.rows(), 2);
    /// assert_eq!(m.cols(), 3);
    /// assert_eq!(m.get((0, 0)), Ok(&0.0));
    /// assert_eq!(m.get((1, 2)), Ok(&0.0));
    /// ```
    #[allow(clippy::double_must_use)]
    pub fn new(rows: usize, cols: usize) -> Result<Self, MlError> {
        let size = rows.checked_mul(cols).ok_or(MlError::InvalidParameter(
            "matrix dimensions overflow usize".to_string(),
        ))?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; size],
        })
    }

    /// Build a `Matrix` from a flat `Vec<f64>` in row-major order.
    ///
    /// Math note: `data[r * cols + c]` becomes element `(r, c)`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::InvalidParameter` when `rows * cols` would overflow
    /// `usize`, or `MlError::ShapeMismatch` when `data.len() != rows * cols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(*m.get((0, 1)).unwrap(), 2.0);
    /// assert_eq!(*m.get((1, 0)).unwrap(), 3.0);
    ///
    /// assert!(Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0]).is_err());
    /// ```
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, MlError> {
        let expected = rows.checked_mul(cols).ok_or(MlError::InvalidParameter(
            "matrix dimensions overflow usize".to_string(),
        ))?;
        if data.len() != expected {
            return Err(MlError::ShapeMismatch {
                expected: (rows, cols),
                got: (data.len(), 0),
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
    /// let m = Matrix::new(5, 2).unwrap();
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
    /// let m = Matrix::new(5, 2).unwrap();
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
    /// let m = Matrix::new(2, 2).unwrap();
    /// assert_eq!(*m.get((0, 1)).unwrap(), 0.0);
    /// assert!(m.get((2, 0)).is_err());
    /// ```
    pub fn get(&self, (row, col): (usize, usize)) -> Result<&f64, MlError> {
        if row >= self.rows || col >= self.cols {
            return Err(MlError::ShapeMismatch {
                expected: (self.rows, self.cols),
                got: (row, col),
            });
        }
        Ok(&self.data[row * self.cols + col])
    }

    /// Mutable bounds-checked element access returning `Result`, never panicking.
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
    /// let mut m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// *m.get_mut((1, 0)).unwrap() = 9.0;
    /// assert_eq!(*m.get((1, 0)).unwrap(), 9.0);
    /// ```
    pub fn get_mut(&mut self, (row, col): (usize, usize)) -> Result<&mut f64, MlError> {
        if row >= self.rows || col >= self.cols {
            return Err(MlError::ShapeMismatch {
                expected: (self.rows, self.cols),
                got: (row, col),
            });
        }
        Ok(&mut self.data[row * self.cols + col])
    }

    /// Transpose the matrix.
    ///
    /// Math note: `transpose(self)[(c, r)] = self[(r, c)]`; an `m×n` matrix
    /// becomes `n×m`. Always succeeds — no shape restriction.
    ///
    /// # Errors
    ///
    /// Returns `MlError::InvalidParameter` when `rows * cols` would overflow
    /// `usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let t = m.transpose().unwrap();
    /// assert_eq!((t.rows(), t.cols()), (3, 2));
    /// assert_eq!(*t.get((0, 1)).unwrap(), 4.0);
    /// ```
    pub fn transpose(&self) -> Result<Matrix, MlError> {
        let size = self
            .rows
            .checked_mul(self.cols)
            .ok_or(MlError::InvalidParameter(
                "matrix dimensions overflow usize".to_string(),
            ))?;
        let mut data = vec![0.0; size];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        Ok(Matrix {
            rows: self.cols,
            cols: self.rows,
            data,
        })
    }

    /// Verify `self` and `other` have identical dimensions.
    ///
    /// Used by the element-wise binary ops. Returns a `ShapeMismatch` error
    /// describing each matrix's full `(rows, cols)` shape when they differ —
    /// so `2×3` vs `3×2` is now distinguishable even though both hold 6
    /// elements.
    fn check_same_shape(&self, other: &Matrix) -> Result<(), MlError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MlError::ShapeMismatch {
                expected: (self.rows, self.cols),
                got: (other.rows, other.cols),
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
    /// assert_eq!(*c.get((0, 0)).unwrap(), 6.0);
    /// assert_eq!(*c.get((1, 1)).unwrap(), 12.0);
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
    /// assert_eq!(*c.get((0, 0)).unwrap(), 4.0);
    /// assert_eq!(*c.get((1, 1)).unwrap(), 4.0);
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
    /// assert_eq!(*c.get((0, 0)).unwrap(), 5.0);
    /// assert_eq!(*c.get((1, 1)).unwrap(), 32.0);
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

    /// Select rows by index: `result[i] = self[indices[i]]`.
    ///
    /// Math note: the result has `indices.len()` rows and the same number of
    /// columns as `self`; element `(i, c)` of the result is element
    /// `(indices[i], c)` of `self`. `self` is borrowed and unchanged.
    ///
    /// # Errors
    ///
    /// Returns `MlError::InvalidParameter` when any index is `>= self.rows`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let s = m.select_rows(&[2, 0]).unwrap();
    /// assert_eq!((s.rows(), s.cols()), (2, 2));
    /// assert_eq!(*s.get((0, 0)).unwrap(), 5.0);
    /// assert_eq!(*s.get((1, 1)).unwrap(), 2.0);
    /// assert!(m.select_rows(&[3]).is_err());
    /// ```
    pub fn select_rows(&self, indices: &[usize]) -> Result<Matrix, MlError> {
        for &idx in indices {
            if idx >= self.rows {
                return Err(MlError::InvalidParameter(format!(
                    "row index {idx} out of bounds for matrix with {} rows",
                    self.rows
                )));
            }
        }
        let mut data = Vec::with_capacity(indices.len() * self.cols);
        for &idx in indices {
            let base = idx * self.cols;
            for c in 0..self.cols {
                data.push(self.data[base + c]);
            }
        }
        Ok(Matrix {
            rows: indices.len(),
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
    /// Returns `MlError::ShapeMismatch` when `self.cols != other.rows`, or
    /// `MlError::InvalidParameter` when `rows * other.cols` would overflow
    /// `usize`.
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
    /// assert_eq!(*c.get((0, 0)).unwrap(), 58.0);
    /// assert_eq!(*c.get((1, 1)).unwrap(), 154.0);
    /// ```
    pub fn matmul(&self, other: &Matrix) -> Result<Matrix, MlError> {
        if self.cols != other.rows {
            return Err(MlError::ShapeMismatch {
                expected: (self.cols, 0),
                got: (other.rows, 0),
            });
        }
        let size = self
            .rows
            .checked_mul(other.cols)
            .ok_or(MlError::InvalidParameter(
                "matrix dimensions overflow usize".to_string(),
            ))?;
        let mut data = vec![0.0; size];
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

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in 0..self.rows {
            if r > 0 {
                writeln!(f)?;
            }
            write!(f, "[")?;
            for c in 0..self.cols {
                if c > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", self.data[r * self.cols + c])?;
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn new_creates_zero_matrix() {
        let m = Matrix::new(2, 3).unwrap();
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
                expected: (2, 2),
                got: (3, 0)
            }
        );
    }

    #[test]
    fn get_read_write() {
        let mut m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(*m.get((0, 1)).unwrap(), 2.0);
        *m.get_mut((1, 0)).unwrap() = 9.0;
        assert_eq!(*m.get((1, 0)).unwrap(), 9.0);
        assert_eq!(m.get((1, 0)), Ok(&9.0));
    }

    #[test]
    fn get_out_of_bounds_err() {
        let mut m = Matrix::new(2, 2).unwrap();
        assert!(m.get((2, 0)).is_err());
        assert!(m.get((0, 2)).is_err());
        assert!(m.get_mut((2, 0)).is_err());
    }

    #[test]
    fn hand_computed_reference_result() {
        // Hand-computed: from_vec lays out `vec![1,2,3,4]` as
        // [[1, 2],
        //  [3, 4]] in row-major order.
        let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(*m.get((0, 0)).unwrap(), 1.0);
        assert_eq!(*m.get((0, 1)).unwrap(), 2.0);
        assert_eq!(*m.get((1, 0)).unwrap(), 3.0);
        assert_eq!(*m.get((1, 1)).unwrap(), 4.0);
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 2);
    }

    // --- transpose ---

    #[test]
    fn transpose_hand_computed() {
        // Hand-computed: [[1, 2, 3], [4, 5, 6]] (2x3) transposes to
        // [[1, 4], [2, 5], [3, 6]] (3x2).
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = m.transpose().unwrap();
        assert_eq!((t.rows(), t.cols()), (3, 2));
        assert_eq!(*t.get((0, 0)).unwrap(), 1.0);
        assert_eq!(*t.get((0, 1)).unwrap(), 4.0);
        assert_eq!(*t.get((1, 0)).unwrap(), 2.0);
        assert_eq!(*t.get((1, 1)).unwrap(), 5.0);
        assert_eq!(*t.get((2, 0)).unwrap(), 3.0);
        assert_eq!(*t.get((2, 1)).unwrap(), 6.0);
        // Original unchanged (borrow, not consume).
        assert_eq!(*m.get((0, 2)).unwrap(), 3.0);
    }

    #[test]
    fn transpose_double_returns_original() {
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = m.transpose().unwrap().transpose().unwrap();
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
        assert_eq!(*c.get((0, 0)).unwrap(), 11.0);
        assert_eq!(*c.get((0, 1)).unwrap(), 22.0);
        assert_eq!(*c.get((0, 2)).unwrap(), 33.0);
    }

    #[test]
    fn add_shape_mismatch_err() {
        // 2x3 vs 3x2 differ in shape even though both hold 6 elements.
        let a = Matrix::new(2, 3).unwrap();
        let b = Matrix::new(3, 2).unwrap();
        let err = a.add(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: (2, 3),
                got: (3, 2)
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
        assert_eq!(*c.get((0, 0)).unwrap(), 9.0);
        assert_eq!(*c.get((0, 1)).unwrap(), 18.0);
        assert_eq!(*c.get((0, 2)).unwrap(), 27.0);
    }

    #[test]
    fn sub_shape_mismatch_err() {
        let a = Matrix::new(2, 3).unwrap();
        let b = Matrix::new(3, 2).unwrap();
        let err = a.sub(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: (2, 3),
                got: (3, 2)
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
        assert_eq!(*c.get((0, 0)).unwrap(), 10.0);
        assert_eq!(*c.get((0, 1)).unwrap(), 40.0);
        assert_eq!(*c.get((0, 2)).unwrap(), 90.0);
    }

    #[test]
    fn mul_elementwise_shape_mismatch_err() {
        let a = Matrix::new(2, 3).unwrap();
        let b = Matrix::new(3, 2).unwrap();
        let err = a.mul_elementwise(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: (2, 3),
                got: (3, 2)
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
        assert_eq!(*c.get((0, 0)).unwrap(), 58.0);
        assert_eq!(*c.get((0, 1)).unwrap(), 64.0);
        assert_eq!(*c.get((1, 0)).unwrap(), 139.0);
        assert_eq!(*c.get((1, 1)).unwrap(), 154.0);
    }

    #[test]
    fn matmul_shape_mismatch_err() {
        // 2x3 vs 2x3: self.cols (3) != other.rows (2).
        let a = Matrix::new(2, 3).unwrap();
        let b = Matrix::new(2, 3).unwrap();
        let err = a.matmul(&b).unwrap_err();
        assert_eq!(
            err,
            MlError::ShapeMismatch {
                expected: (3, 0),
                got: (2, 0)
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
        assert_relative_eq!(*c.get((0, 0)).unwrap(), 58.0);
        assert_relative_eq!(*c.get((0, 1)).unwrap(), 64.0);
        assert_relative_eq!(*c.get((1, 0)).unwrap(), 139.0);
        assert_relative_eq!(*c.get((1, 1)).unwrap(), 154.0);
    }

    #[test]
    fn matmul_shape_mismatch_returns_error() {
        // 2x3 times 2x3: inner dimensions (3 and 2) don't match
        let a = Matrix::from_vec(2, 3, vec![1.0; 6]).unwrap();
        let b = Matrix::from_vec(2, 3, vec![1.0; 6]).unwrap();
        assert!(matches!(a.matmul(&b), Err(MlError::ShapeMismatch { .. })));
    }

    // --- select_rows ---

    #[test]
    fn select_rows_hand_computed() {
        // Hand-computed: rows [2, 0] of [[1, 2], [3, 4], [5, 6]] ->
        // [[5, 6], [1, 2]].
        let m = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let s = m.select_rows(&[2, 0]).unwrap();
        assert_eq!((s.rows(), s.cols()), (2, 2));
        assert_eq!(*s.get((0, 0)).unwrap(), 5.0);
        assert_eq!(*s.get((0, 1)).unwrap(), 6.0);
        assert_eq!(*s.get((1, 0)).unwrap(), 1.0);
        assert_eq!(*s.get((1, 1)).unwrap(), 2.0);
        // Original unchanged (borrow).
        assert_eq!(*m.get((0, 0)).unwrap(), 1.0);
    }

    #[test]
    fn select_rows_out_of_bounds_err() {
        let m = Matrix::new(2, 3).unwrap();
        assert!(matches!(
            m.select_rows(&[0, 2]),
            Err(MlError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn select_rows_empty_indices() {
        let m = Matrix::new(3, 2).unwrap();
        let s = m.select_rows(&[]).unwrap();
        assert_eq!((s.rows(), s.cols()), (0, 2));
    }

    #[test]
    fn select_rows_all_in_order_matches_original() {
        let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let s = m.select_rows(&[0, 1]).unwrap();
        assert_eq!(s.data, m.data);
    }

    // --- zero-sized matrices ---

    #[test]
    fn zero_sized_new() {
        // new(0, 3) is a 0x3 matrix with no elements; rows/cols still report.
        let m = Matrix::new(0, 3).unwrap();
        assert_eq!((m.rows(), m.cols()), (0, 3));
        assert_eq!(m.data.len(), 0);
        // get on any row is out of bounds.
        assert!(m.get((0, 0)).is_err());
    }

    #[test]
    fn zero_sized_transpose() {
        // Transpose of a 0x3 matrix is a 3x0 matrix, still empty.
        let m = Matrix::new(0, 3).unwrap();
        let t = m.transpose().unwrap();
        assert_eq!((t.rows(), t.cols()), (3, 0));
        assert_eq!(t.data.len(), 0);
    }

    #[test]
    fn zero_sized_matmul() {
        // k=0: a 2x0 times a 0x3 yields a 2x3 zero matrix (empty inner sum).
        let a = Matrix::new(2, 0).unwrap();
        let b = Matrix::new(0, 3).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!((c.rows(), c.cols()), (2, 3));
        assert!(c.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn zero_sized_add() {
        // Same zero shape adds fine, yielding an empty 0x3 matrix.
        let a = Matrix::new(0, 3).unwrap();
        let b = Matrix::new(0, 3).unwrap();
        let c = a.add(&b).unwrap();
        assert_eq!((c.rows(), c.cols()), (0, 3));
        assert_eq!(c.data.len(), 0);
    }
}
