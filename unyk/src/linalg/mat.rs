//! Fixed-size row-major matrices.

use crate::{
    linalg::vec::{VecN, Vector},
    num::identity::{AdditiveIdentity, MultiplicativeIdentity},
};
use core::ops::{Add, Div, Index, IndexMut, Mul, Neg, Sub};

/// A row-major matrix with `R` rows and `C` columns.
#[cfg_attr(feature = "derive", derive(unyk_derive::FeatureEncoding))]
#[cfg_attr(feature = "derive", feature_encoding(crate = "crate::ml"))]
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(transparent)]
pub struct Matrix<T: Copy + PartialEq, const R: usize, const C: usize>([[T; C]; R]);

impl<T: Copy + PartialEq, const R: usize, const C: usize> Matrix<T, R, C> {
    /// Creates a matrix from its rows.
    #[inline]
    pub const fn from_array(rows: [[T; C]; R]) -> Self {
        Self(rows)
    }

    /// Returns the matrix rows as a nested array.
    #[inline]
    pub const fn as_array(self) -> [[T; C]; R] {
        self.0
    }

    /// Returns the component at `(row, column)`, or `None` if out of bounds.
    #[inline]
    pub const fn get(self, row: usize, column: usize) -> Option<T> {
        if row < R && column < C {
            Some(self.0[row][column])
        } else {
            None
        }
    }

    /// Returns a copy with the component at `(row, column)` replaced, or
    /// `None` if the indices are out of bounds.
    #[inline]
    pub fn with_element(mut self, row: usize, column: usize, value: T) -> Option<Self> {
        if row < R && column < C {
            self.0[row][column] = value;
            Some(self)
        } else {
            None
        }
    }

    /// Returns the requested row as a vector, or `None` if out of bounds.
    #[inline]
    pub const fn row(self, row: usize) -> Option<Vector<T, C>> {
        if row < R {
            Some(Vector::from_array(self.0[row]))
        } else {
            None
        }
    }

    /// Returns the requested column as a vector, or `None` if out of bounds.
    #[inline]
    pub fn column(self, column: usize) -> Option<Vector<T, R>> {
        if column >= C {
            return None;
        }
        Some(Vector::from_array(core::array::from_fn(|row| {
            self.0[row][column]
        })))
    }

    /// Returns the transpose, swapping rows and columns.
    #[inline]
    pub fn transpose(self) -> Matrix<T, C, R> {
        Matrix::from_array(core::array::from_fn(|row| {
            core::array::from_fn(|column| self.0[column][row])
        }))
    }
}

impl<T: Copy + PartialEq + AdditiveIdentity, const R: usize, const C: usize> Matrix<T, R, C> {
    /// The zero matrix.
    pub const ZERO: Self = Self([[T::ZERO; C]; R]);
}

impl<T: Copy + PartialEq + AdditiveIdentity + MultiplicativeIdentity, const N: usize>
    Matrix<T, N, N>
{
    /// Creates the identity matrix.
    #[inline]
    pub fn identity() -> Self {
        Self(core::array::from_fn(|row| {
            core::array::from_fn(|column| if row == column { T::ONE } else { T::ZERO })
        }))
    }
}

impl<T: Copy + PartialEq, const R: usize, const C: usize> From<[[T; C]; R]> for Matrix<T, R, C> {
    #[inline]
    fn from(rows: [[T; C]; R]) -> Self {
        Self::from_array(rows)
    }
}

impl<T: Copy + PartialEq, const R: usize, const C: usize> From<Matrix<T, R, C>> for [[T; C]; R] {
    #[inline]
    fn from(matrix: Matrix<T, R, C>) -> Self {
        matrix.0
    }
}

impl<T: Copy + PartialEq, const R: usize, const C: usize> Index<(usize, usize)>
    for Matrix<T, R, C>
{
    type Output = T;

    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &Self::Output {
        &self.0[row][column]
    }
}

impl<T: Copy + PartialEq, const R: usize, const C: usize> IndexMut<(usize, usize)>
    for Matrix<T, R, C>
{
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut Self::Output {
        &mut self.0[row][column]
    }
}

impl<T: Copy + PartialEq + Add<Output = T>, const R: usize, const C: usize> Add
    for Matrix<T, R, C>
{
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|row| {
            core::array::from_fn(|column| self.0[row][column] + rhs.0[row][column])
        }))
    }
}

impl<T: Copy + PartialEq + Sub<Output = T>, const R: usize, const C: usize> Sub
    for Matrix<T, R, C>
{
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|row| {
            core::array::from_fn(|column| self.0[row][column] - rhs.0[row][column])
        }))
    }
}

impl<T: Copy + PartialEq + Mul<Output = T>, const R: usize, const C: usize> Mul<T>
    for Matrix<T, R, C>
{
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        Self(self.0.map(|row| row.map(|component| component * rhs)))
    }
}

impl<T: Copy + PartialEq + Div<Output = T>, const R: usize, const C: usize> Div<T>
    for Matrix<T, R, C>
{
    type Output = Self;

    #[inline]
    fn div(self, rhs: T) -> Self::Output {
        Self(self.0.map(|row| row.map(|component| component / rhs)))
    }
}

impl<T: Copy + PartialEq + Neg<Output = T>, const R: usize, const C: usize> Neg
    for Matrix<T, R, C>
{
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(self.0.map(|row| row.map(Neg::neg)))
    }
}

impl<
    T: Copy + PartialEq + AdditiveIdentity + Add<Output = T> + Mul<Output = T>,
    const R: usize,
    const C: usize,
    const K: usize,
> Mul<Matrix<T, C, K>> for Matrix<T, R, C>
{
    type Output = Matrix<T, R, K>;

    fn mul(self, rhs: Matrix<T, C, K>) -> Self::Output {
        let mut result = [[T::ZERO; K]; R];
        for row in 0..R {
            for column in 0..K {
                let mut sum = T::ZERO;
                for index in 0..C {
                    sum = sum + self.0[row][index] * rhs.0[index][column];
                }
                result[row][column] = sum;
            }
        }
        Matrix::from_array(result)
    }
}

impl<
    T: Copy + PartialEq + AdditiveIdentity + Add<Output = T> + Mul<Output = T>,
    const R: usize,
    const C: usize,
> Mul<Vector<T, C>> for Matrix<T, R, C>
{
    type Output = VecN<T, R>;

    fn mul(self, rhs: Vector<T, C>) -> Self::Output {
        let mut result = [T::ZERO; R];
        for row in 0..R {
            let mut sum = T::ZERO;
            for column in 0..C {
                sum = sum + self.0[row][column] * rhs.as_array()[column];
            }
            result[row] = sum;
        }
        Vector::from_array(result)
    }
}

/// A two-by-two matrix.
pub type Mat2<T> = Matrix<T, 2, 2>;
/// A three-by-three matrix.
pub type Mat3<T> = Matrix<T, 3, 3>;
/// A four-by-four matrix.
pub type Mat4<T> = Matrix<T, 4, 4>;

/// A two-by-two matrix with `f32` components.
pub type Mat2f32 = Mat2<f32>;
/// A two-by-two matrix with `f64` components.
pub type Mat2f64 = Mat2<f64>;
/// A three-by-three matrix with `f32` components.
pub type Mat3f32 = Mat3<f32>;
/// A three-by-three matrix with `f64` components.
pub type Mat3f64 = Mat3<f64>;
/// A four-by-four matrix with `f32` components.
pub type Mat4f32 = Mat4<f32>;
/// A four-by-four matrix with `f64` components.
pub type Mat4f64 = Mat4<f64>;
