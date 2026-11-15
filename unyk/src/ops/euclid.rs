//! Euclidean quotient and remainder operations.

use crate::num::float::Float;
/// Euclidean division with a nonnegative remainder.
///
/// For floats, rounding may make the remainder equal to `abs(rhs)`.
/// Zero divisors and non-finite operands follow primitive float semantics.
/// Integer implementations panic on division by zero or signed division overflow.
/// Nonzero implementations also panic if any requested result is zero.
pub trait Euclid: Sized {
    /// Returns the Euclidean quotient of `self` and `rhs`.
    fn div_euclid(self, rhs: Self) -> Self;
    /// Returns the Euclidean remainder of `self` divided by `rhs`.
    fn rem_euclid(self, rhs: Self) -> Self;
    /// Returns the Euclidean quotient and remainder together.
    fn div_rem_euclid(self, rhs: Self) -> (Self, Self);
}

/// Forwards Euclidean quotient and remainder to primitive integer operations.
macro_rules! impl_integer_euclid {
    ($($ty:ty),+ $(,)?) => {$(
        impl Euclid for $ty {
            #[inline]
            fn div_euclid(self, rhs: Self) -> Self { <$ty>::div_euclid(self, rhs) }
            #[inline]
            fn rem_euclid(self, rhs: Self) -> Self { <$ty>::rem_euclid(self, rhs) }
            #[inline]
            fn div_rem_euclid(self, rhs: Self) -> (Self, Self) {
                (<$ty>::div_euclid(self, rhs), <$ty>::rem_euclid(self, rhs))
            }
        }
    )+};
}
impl_integer_euclid!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// Implements floating-point Euclidean quotient and remainder with nonnegative remainders.
macro_rules! impl_float_euclid {
    ($($ty:ty),+ $(,)?) => {$(
        impl Euclid for $ty {
            #[inline]
            fn div_euclid(self, rhs: Self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::div_euclid(self, rhs) }
                #[cfg(not(feature = "std"))]
                {
                    let q = Float::trunc(self / rhs);
                    if self % rhs < 0.0 {
                        if rhs > 0.0 { q - 1.0 } else { q + 1.0 }
                    } else { q }
                }
            }
            #[inline]
            fn rem_euclid(self, rhs: Self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::rem_euclid(self, rhs) }
                #[cfg(not(feature = "std"))]
                {
                    let r = self % rhs;
                    if r < 0.0 { r + rhs.abs() } else { r }
                }
            }
            #[inline]
            fn div_rem_euclid(self, rhs: Self) -> (Self, Self) {
                let q = Float::trunc(self / rhs);
                let r = self % rhs;
                if r < 0.0 {
                    (if rhs > 0.0 { q - 1.0 } else { q + 1.0 }, r + rhs.abs())
                } else { (q, r) }
            }
        }
    )+};
}
impl_float_euclid!(f32, f64);
