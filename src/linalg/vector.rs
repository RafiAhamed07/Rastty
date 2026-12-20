//! A 1-D `Vector` of `f64` values.
//!
//! Math note: a length-`n` vector stores `n` values; element `i` lives at
//! `data[i]`. Vectors are the Phase-1 target container alongside [`Matrix`](crate::linalg::Matrix).

use crate::MlError;
use std::fmt;

/// An `n`-element vector of `f64`.
///
/// # Examples
///
/// ```
/// use rustml::linalg::Vector;
///
/// let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
/// assert_eq!(v.len(), 3);
/// assert_eq!(v.get(1), Ok(&2.0));
/// ```
#[derive(Debug, PartialEq)]
pub struct Vector {
    data: Vec<f64>,
}

impl Vector {
    /// Build a `Vector` from a `Vec<f64>`.
    ///
    /// Math note: `data[i]` becomes element `i`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::EmptyInput` when `data` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(v.len(), 3);
    ///
    /// assert!(Vector::from_vec(vec![]).is_err());
    /// ```
    pub fn from_vec(data: Vec<f64>) -> Result<Self, MlError> {
        if data.is_empty() {
            return Err(MlError::EmptyInput);
        }
        Ok(Self { data })
    }

    /// Number of elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(v.len(), 3);
    /// ```
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the vector contains no elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// assert!(!v.is_empty());
    /// assert!(Vector::from_vec(vec![]).is_err());
    /// ```
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Bounds-checked element access returning `Result`, never panicking.
    ///
    /// Math note: valid only when `0 <= i < len`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `i` is out of bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(*v.get(1).unwrap(), 2.0);
    /// assert!(v.get(3).is_err());
    /// ```
    pub fn get(&self, i: usize) -> Result<&f64, MlError> {
        if i >= self.data.len() {
            return Err(MlError::ShapeMismatch {
                expected: (self.data.len(), 0),
                got: (i, 0),
            });
        }
        Ok(&self.data[i])
    }

    /// Mutable bounds-checked element access returning `Result`, never panicking.
    ///
    /// Math note: valid only when `0 <= i < len`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when `i` is out of bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let mut v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// *v.get_mut(1).unwrap() = 9.0;
    /// assert_eq!(*v.get(1).unwrap(), 9.0);
    /// ```
    pub fn get_mut(&mut self, i: usize) -> Result<&mut f64, MlError> {
        if i >= self.data.len() {
            return Err(MlError::ShapeMismatch {
                expected: (self.data.len(), 0),
                got: (i, 0),
            });
        }
        Ok(&mut self.data[i])
    }

    /// Element-wise addition: `self + other`.
    ///
    /// Math note: `(self + other)[i] = self[i] + other[i]`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when lengths differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let a = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// let b = Vector::from_vec(vec![4.0, 5.0, 6.0]).unwrap();
    /// let c = a.add(&b).unwrap();
    /// assert_eq!(*c.get(0).unwrap(), 5.0);
    /// assert_eq!(*c.get(2).unwrap(), 9.0);
    /// ```
    pub fn add(&self, other: &Vector) -> Result<Vector, MlError> {
        if self.data.len() != other.data.len() {
            return Err(MlError::ShapeMismatch {
                expected: (self.data.len(), 0),
                got: (other.data.len(), 0),
            });
        }
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Ok(Vector { data })
    }

    /// Element-wise subtraction: `self - other`.
    ///
    /// Math note: `(self - other)[i] = self[i] - other[i]`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when lengths differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let a = Vector::from_vec(vec![4.0, 5.0, 6.0]).unwrap();
    /// let b = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// let c = a.sub(&b).unwrap();
    /// assert_eq!(*c.get(0).unwrap(), 3.0);
    /// assert_eq!(*c.get(2).unwrap(), 3.0);
    /// ```
    pub fn sub(&self, other: &Vector) -> Result<Vector, MlError> {
        if self.data.len() != other.data.len() {
            return Err(MlError::ShapeMismatch {
                expected: (self.data.len(), 0),
                got: (other.data.len(), 0),
            });
        }
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        Ok(Vector { data })
    }

    /// Dot product: `self · other`.
    ///
    /// Math note: `self · other = sum_i self[i] * other[i]`, a scalar `f64`.
    ///
    /// # Errors
    ///
    /// Returns `MlError::ShapeMismatch` when lengths differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustml::linalg::Vector;
    ///
    /// let a = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    /// let b = Vector::from_vec(vec![4.0, 5.0, 6.0]).unwrap();
    /// assert_eq!(a.dot(&b).unwrap(), 32.0); // 1*4 + 2*5 + 3*6
    /// ```
    pub fn dot(&self, other: &Vector) -> Result<f64, MlError> {
        if self.data.len() != other.data.len() {
            return Err(MlError::ShapeMismatch {
                expected: (self.data.len(), 0),
                got: (other.data.len(), 0),
            });
        }
        Ok(self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .sum())
    }
}

impl fmt::Display for Vector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, v) in self.data.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{v}")?;
        }
        write!(f, "]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn from_vec_valid() {
        let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v.get(0), Ok(&1.0));
        assert_eq!(v.get(2), Ok(&3.0));
    }

    #[test]
    fn from_vec_empty_err() {
        assert!(matches!(Vector::from_vec(vec![]), Err(MlError::EmptyInput)));
    }

    #[test]
    fn get_out_of_bounds_err() {
        let mut v = Vector::from_vec(vec![1.0, 2.0]).unwrap();
        assert!(v.get(2).is_err());
        assert!(v.get_mut(2).is_err());
    }

    #[test]
    fn get_read_write() {
        let mut v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(*v.get(1).unwrap(), 2.0);
        *v.get_mut(1).unwrap() = 9.0;
        assert_eq!(*v.get(1).unwrap(), 9.0);
    }

    #[test]
    fn add_hand_computed() {
        // [1, 2, 3] + [4, 5, 6] = [5, 7, 9]
        let a = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        let b = Vector::from_vec(vec![4.0, 5.0, 6.0]).unwrap();
        let c = a.add(&b).unwrap();
        assert_eq!(*c.get(0).unwrap(), 5.0);
        assert_eq!(*c.get(1).unwrap(), 7.0);
        assert_eq!(*c.get(2).unwrap(), 9.0);
    }

    #[test]
    fn add_shape_mismatch_err() {
        let a = Vector::from_vec(vec![1.0, 2.0]).unwrap();
        let b = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        assert!(matches!(a.add(&b), Err(MlError::ShapeMismatch { .. })));
    }

    #[test]
    fn sub_hand_computed() {
        // [4, 5, 6] - [1, 2, 3] = [3, 3, 3]
        let a = Vector::from_vec(vec![4.0, 5.0, 6.0]).unwrap();
        let b = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        let c = a.sub(&b).unwrap();
        assert_eq!(*c.get(0).unwrap(), 3.0);
        assert_eq!(*c.get(2).unwrap(), 3.0);
    }

    #[test]
    fn dot_hand_computed() {
        // [1, 2, 3] · [4, 5, 6] = 1*4 + 2*5 + 3*6 = 32
        let a = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        let b = Vector::from_vec(vec![4.0, 5.0, 6.0]).unwrap();
        assert_relative_eq!(a.dot(&b).unwrap(), 32.0);
    }

    #[test]
    fn dot_shape_mismatch_err() {
        let a = Vector::from_vec(vec![1.0, 2.0]).unwrap();
        let b = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        assert!(matches!(a.dot(&b), Err(MlError::ShapeMismatch { .. })));
    }

    #[test]
    fn display_formats() {
        let v = Vector::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(format!("{v}"), "[1, 2, 3]");
    }
}
