//! Multiplicative inverses for scalar and user-defined numeric types.

/// Multiplicative inverse operation.
pub trait Inv {
    /// Result type of the inverse.
    type Output;

    /// Returns the multiplicative inverse of this value.
    fn inv(self) -> Self::Output;
}

impl Inv for f32 {
    type Output = Self;

    #[inline]
    fn inv(self) -> Self::Output {
        1.0 / self
    }
}

impl Inv for f64 {
    type Output = Self;

    #[inline]
    fn inv(self) -> Self::Output {
        1.0 / self
    }
}

#[cfg(feature = "half")]
impl Inv for half::f16 {
    type Output = Self;

    #[inline]
    fn inv(self) -> Self::Output {
        Self::ONE / self
    }
}

#[cfg(feature = "half")]
impl Inv for half::bf16 {
    type Output = Self;

    #[inline]
    fn inv(self) -> Self::Output {
        Self::ONE / self
    }
}
