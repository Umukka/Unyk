//! Error functions and the gamma function.
//!
//! These optional capabilities are separate from `Float`. The local kernels
//! are used in both `std` and `no_std` builds, with no external math dependency.

use crate::kernels;
/// The error function operation.
pub trait Erf {
    /// Result type of the operation.
    type Output;
    /// Returns the error function of this value.
    fn erf(self) -> Self::Output;
}

impl Erf for f64 {
    type Output = Self;
    #[inline]
    fn erf(self) -> Self {
        kernels::erf(self)
    }
}
impl Erf for f32 {
    type Output = Self;
    #[inline]
    fn erf(self) -> Self {
        kernels::erf(self as f64) as f32
    }
}

/// The complementary error function operation.
pub trait Erfc {
    /// Result type of the operation.
    type Output;
    /// Returns the complementary error function of this value.
    /// Computes the positive tail directly, avoiding cancellation in `1 - erf(x)`.
    fn erfc(self) -> Self::Output;
}

impl Erfc for f64 {
    type Output = Self;
    #[inline]
    fn erfc(self) -> Self {
        kernels::erfc(self)
    }
}
impl Erfc for f32 {
    type Output = Self;
    #[inline]
    fn erfc(self) -> Self {
        kernels::erfc(self as f64) as f32
    }
}

/// The gamma function operation.
pub trait Gamma {
    /// Result type of the operation.
    type Output;
    /// Returns the gamma function of this value.
    /// Signed zero returns signed infinity; negative integers and negative infinity return NaN.
    fn gamma(self) -> Self::Output;
}

impl Gamma for f64 {
    type Output = Self;
    #[inline]
    fn gamma(self) -> Self {
        kernels::tgamma(self)
    }
}
impl Gamma for f32 {
    type Output = Self;
    #[inline]
    fn gamma(self) -> Self {
        kernels::tgamma(self as f64) as f32
    }
}
