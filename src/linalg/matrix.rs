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

    /// Matrix-by-vector product: `self × x` with `x` a length-`self.cols`
    /// column vector. `self` is borrowed and unchanged; the result owns its
    /// data, so a `Vector` result is just `Vector::from_vec(out)` if you need
    /// one.
    ///
    /// Math note: `(self · x)[r] = sum_c self[(r, c)] * x[c]` for `r = 0..rows`,
    /// an `m`-vector from an `m×n` times an `n`-vector.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `x.len() != self.cols`.
    ///
    /// # Panics / finiteness
    ///
    /// Does not validate that `x` or `self` contain only finite values; the
    /// caller may pass NaN/inf and will get NaN/inf out. If you need rejected
    /// non-finite input, call [`Matrix::solve`] on a square system instead,
    /// which validates `A` and `b` up front.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// assert_eq!(m.matvec(&[1.0, 2.0, 3.0]).unwrap(), vec![14.0, 32.0]);
    /// ```
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, MlError> {
        if x.len() != self.cols {
            return Err(MlError::ShapeMismatch {
                expected: (self.cols, 0),
                got: (x.len(), 0),
            });
        }
        let mut out = vec![0.0; self.rows];
        for r in 0..self.rows {
            let mut acc = 0.0;
            for c in 0..self.cols {
                acc += self.data[r * self.cols + c] * x[c];
            }
            out[r] = acc;
        }
        Ok(out)
    }

    /// Transposed matrix-by-vector product: `selfᵀ × x` with `x` a
    /// length-`self.rows` column vector. Equivalent to
    /// `self.transpose()?.matvec(x)` but without building the transpose.
    ///
    /// Math note: `(selfᵀ · x)[c] = sum_r self[(r, c)] * x[r]` for `c =
    /// 0..cols`, an `n`-vector from an `m×n` times an `m`-vector.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `x.len() != self.rows`.
    ///
    /// # Panics / finiteness
    ///
    /// Does not validate that `x` or `self` contain only finite values; the
    /// caller may pass NaN/inf and will get NaN/inf out. For a fallible
    /// finite-only path on a square system see [`Matrix::solve`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// assert_eq!(m.t_matvec(&[1.0, 2.0, 3.0]).unwrap(), vec![22.0, 28.0]);
    /// ```
    pub fn t_matvec(&self, x: &[f64]) -> Result<Vec<f64>, MlError> {
        if x.len() != self.rows {
            return Err(MlError::ShapeMismatch {
                expected: (self.rows, 0),
                got: (x.len(), 0),
            });
        }
        let mut out = vec![0.0; self.cols];
        for c in 0..self.cols {
            let mut acc = 0.0;
            for r in 0..self.rows {
                acc += self.data[r * self.cols + c] * x[r];
            }
            out[c] = acc;
        }
        Ok(out)
    }

    /// Solve `self · x = b` by Gaussian elimination with partial pivoting on
    /// working copies (`self` and `b` are borrowed and unchanged).
    ///
    /// Math note: for a square `n×n` `self` and length-`n` `b`, returns `x`
    /// such that `self · x = b`, when `self` is numerically non-singular.
    ///
    /// # Errors
    ///
    /// - `MlError::ShapeMismatch` when `self` is not square or `b.len() !=
    ///   self.rows`.
    /// - `MlError::InvalidParameter` when any entry of `self` or `b` is NaN
    ///   or infinite.
    /// - `MlError::SingularMatrix` when `|pivot| <= PIVOT_TOLERANCE *
    ///   max|self|` for the pivot found by partial pivoting.
    ///
    /// # Edge cases
    ///
    /// `solve` on a `0×0` matrix with empty `b` returns `Ok(vec![])`; a
    /// `0×N` matrix (`N > 0`) is non-square and returns `ShapeMismatch`.
    ///
    /// # Panics / finiteness
    ///
    /// Never panics; rejects non-finite input instead of returning NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0]).unwrap();
    /// assert_eq!(m.solve(&[5.0, 10.0]).unwrap(), vec![1.0, 3.0]);
    /// ```
    #[allow(clippy::many_single_char_names)]
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, MlError> {
        if self.rows != self.cols {
            return Err(MlError::ShapeMismatch {
                expected: (self.rows, self.cols),
                got: (self.rows, self.rows),
            });
        }
        if b.len() != self.rows {
            return Err(MlError::ShapeMismatch {
                expected: (self.rows, 0),
                got: (b.len(), 0),
            });
        }
        let n = self.rows;
        if n == 0 {
            return Ok(vec![]);
        }
        let mut a = self.data.clone();
        let mut r = b.to_vec();
        // Check every entry explicitly: f64::max(NaN, x) returns x, so a
        // max-based scale would silently hide NaN and let it reach the
        // pivots.
        if !self.data.iter().all(|&v| v.is_finite()) {
            return Err(MlError::InvalidParameter(
                "matrix contains NaN or infinite entries".to_string(),
            ));
        }
        if !b.iter().all(|&v| v.is_finite()) {
            return Err(MlError::InvalidParameter(
                "b contains NaN or infinite entries".to_string(),
            ));
        }
        // Safe now that every entry is finite; used as the pivot tolerance
        // scale so results do not depend on the units of the input.
        let scale = self.data.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        for k in 0..n {
            // Partial pivoting: pick the largest |a[i][k]| in column k.
            // The range k..n is never empty (k < n), so fold it to an
            // index instead of unwrapping an Option.
            let piv = (k..n).fold(k, |piv, i| {
                if a[i * n + k].abs() > a[piv * n + k].abs() {
                    i
                } else {
                    piv
                }
            });
            let tol = 1e-12 * scale;
            if a[piv * n + k].abs() <= tol {
                return Err(MlError::SingularMatrix);
            }
            if piv != k {
                // swap whole rows (all columns, not just k..n) so previous
                // elimination columns stay consistent with the rows
                for c in 0..n {
                    a.swap(k * n + c, piv * n + c);
                }
                r.swap(k, piv);
            }
            // elimination
            for i in (k + 1)..n {
                let factor = a[i * n + k] / a[k * n + k];
                for j in k..n {
                    a[i * n + j] -= factor * a[k * n + j];
                }
                r[i] -= factor * r[k];
            }
        }
        // Back substitution on the now upper-triangular system.
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut acc = r[i];
            for j in (i + 1)..n {
                acc -= a[i * n + j] * x[j];
            }
            x[i] = acc / a[i * n + i];
        }
        Ok(x)
    }
}

impl fmt::Display for Matrix {
    /// Prints the matrix row by row, each row on its own line in `[a, b, c]`
    /// form; a 1-row matrix prints on one line.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Matrix;
    ///
    /// let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(format!("{m}"), "[1, 2]\n[3, 4]");
    /// ```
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

    // --- matvec / t_matvec ---

    #[test]
    fn matvec_hand_computed() {
        // [[1, 2, 3], [4, 5, 6]] (2x3) x [1, 2, 3] = [14, 32].
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(a.matvec(&[1.0, 2.0, 3.0]).unwrap(), vec![14.0, 32.0]);
    }

    #[test]
    fn matvec_one_by_one() {
        let a = Matrix::from_vec(1, 1, vec![5.0]).unwrap();
        assert_eq!(a.matvec(&[3.0]).unwrap(), vec![15.0]);
    }

    #[test]
    fn matvec_empty() {
        // 0x2 times a length-2 vector yields an empty result.
        let a = Matrix::new(0, 2).unwrap();
        assert_eq!(a.matvec(&[1.0, 2.0]).unwrap(), Vec::<f64>::new());
    }

    #[test]
    fn matvec_wrong_length_err() {
        let a = Matrix::new(2, 3).unwrap();
        assert!(matches!(
            a.matvec(&[1.0, 2.0]),
            Err(MlError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn t_matvec_hand_computed() {
        // A = [[1, 2], [3, 4], [5, 6]] (3x2), A^T [1, 2, 3] = [22, 28].
        let a = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(a.t_matvec(&[1.0, 2.0, 3.0]).unwrap(), vec![22.0, 28.0]);
    }

    #[test]
    fn t_matvec_wrong_length_err() {
        // 2x3 transposed has 2 rows, so x must have length 2; 3 is wrong.
        let a = Matrix::new(2, 3).unwrap();
        assert!(matches!(
            a.t_matvec(&[1.0, 2.0, 3.0]),
            Err(MlError::ShapeMismatch { .. })
        ));
    }

    // --- solve ---

    #[test]
    fn solve_zero_by_zero() {
        // 0x0 with empty b solves to the empty vector; 0xN (N > 0) is non-square.
        let a = Matrix::new(0, 0).unwrap();
        assert_eq!(a.solve(&[]).unwrap(), vec![]);
        let a = Matrix::new(0, 2).unwrap();
        assert!(matches!(a.solve(&[]), Err(MlError::ShapeMismatch { .. })));
    }

    #[test]
    fn solve_wrong_b_length_err() {
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(matches!(
            a.solve(&[1.0]),
            Err(MlError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            a.solve(&[1.0, 2.0, 3.0]),
            Err(MlError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn solve_non_square_err() {
        let a = Matrix::new(2, 3).unwrap();
        assert!(matches!(
            a.solve(&[1.0, 2.0]),
            Err(MlError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn solve_permutation_hand_computed() {
        // [[0, 1], [1, 0]] x [2, 3] = [3, 2] (exercises row pivoting).
        let a = Matrix::from_vec(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(a.solve(&[2.0, 3.0]).unwrap(), vec![3.0, 2.0]);
    }

    #[test]
    fn solve_three_by_three_hand_computed() {
        // [[2,1,-1],[-3,-1,2],[-2,1,2]] x = [8,-11,-3] -> [2,3,-1].
        let a =
            Matrix::from_vec(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0]).unwrap();
        let x = a.solve(&[8.0, -11.0, -3.0]).unwrap();
        assert_relative_eq!(x[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(x[1], 3.0, epsilon = 1e-10);
        assert_relative_eq!(x[2], -1.0, epsilon = 1e-10);
    }

    #[test]
    fn solve_small_systems_hand_computed() {
        // [[2,1],[1,3]] x [5,10] = [1,3].
        let a = Matrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0]).unwrap();
        let x = a.solve(&[5.0, 10.0]).unwrap();
        assert_relative_eq!(x[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(x[1], 3.0, epsilon = 1e-10);
        // [[4]] x [8] = [2].
        let a = Matrix::from_vec(1, 1, vec![4.0]).unwrap();
        let x = a.solve(&[8.0]).unwrap();
        assert_relative_eq!(x[0], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn solve_residual_norm_is_tiny() {
        // 5x5 Hilbert matrix; ||A x_hat - b||_inf should be near zero.
        let hilbert: Vec<f64> = (0..5)
            .flat_map(|i| (0..5).map(move |j| 1.0 / f64::from(i + j + 1)))
            .collect();
        let a = Matrix::from_vec(5, 5, hilbert).unwrap();
        let b = a.matvec(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let x_hat = a.solve(&b).unwrap();
        let ax = a.matvec(&x_hat).unwrap();
        let residual: f64 = ax
            .iter()
            .zip(b.iter())
            .map(|(&ai, &bi)| (ai - bi).abs())
            .fold(0.0f64, f64::max);
        assert!(residual < 1e-9, "residual {residual} not near zero");
    }

    #[test]
    fn solve_scale_invariance() {
        // A * 1e-9 solves the same system; singular * 1e9 still errors.
        let a =
            Matrix::from_vec(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0]).unwrap();
        let b = a.matvec(&[2.0, 3.0, -1.0]).unwrap();
        // A' = 1e-9 * A and b' = 1e-9 * b give the same solution x.
        let tiny = Matrix::from_vec(3, 3, a.data.iter().map(|&v| v * 1e-9).collect()).unwrap();
        let b_tiny: Vec<f64> = b.iter().map(|&v| v * 1e-9).collect();
        let x_hat = tiny.solve(&b_tiny).unwrap();
        assert_relative_eq!(x_hat[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(x_hat[1], 3.0, epsilon = 1e-10);
        assert_relative_eq!(x_hat[2], -1.0, epsilon = 1e-10);

        let singular = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        let scaled =
            Matrix::from_vec(2, 2, singular.data.iter().map(|&v| v * 1e9).collect()).unwrap();
        assert!(matches!(
            scaled.solve(&[1.0, 2.0]),
            Err(MlError::SingularMatrix)
        ));
    }

    #[test]
    fn solve_exact_singular_err() {
        // [[1, 2], [2, 4]] has a zero pivot after elimination.
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        assert!(matches!(a.solve(&[1.0, 2.0]), Err(MlError::SingularMatrix)));
    }

    #[test]
    fn solve_near_singular_err() {
        // [[1, 2], [2, 4 + 1e-14]] is numerically singular relative to its scale.
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0 + 1e-14]).unwrap();
        assert!(matches!(a.solve(&[1.0, 2.0]), Err(MlError::SingularMatrix)));
    }

    #[test]
    fn solve_non_finite_input_err() {
        let a = Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 3.0, 4.0]).unwrap();
        assert!(matches!(
            a.solve(&[1.0, 2.0]),
            Err(MlError::InvalidParameter { .. })
        ));
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(matches!(
            a.solve(&[1.0, f64::NAN]),
            Err(MlError::InvalidParameter { .. })
        ));
        let a = Matrix::from_vec(2, 2, vec![f64::INFINITY, 2.0, 3.0, 4.0]).unwrap();
        assert!(matches!(
            a.solve(&[1.0, 2.0]),
            Err(MlError::InvalidParameter { .. })
        ));
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(matches!(
            a.solve(&[f64::INFINITY, 2.0]),
            Err(MlError::InvalidParameter { .. })
        ));
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(matches!(
            a.solve(&[1.0, f64::NEG_INFINITY]),
            Err(MlError::InvalidParameter { .. })
        ));
    }

    // --- Display ---

    #[test]
    fn display_formats() {
        let m = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(format!("{m}"), "[1, 2]\n[3, 4]");
    }
}
