//! Comparison helpers for scalar types.

use crate::{num::identity::AdditiveIdentity, ops::abs::Abs};
use core::ops::Neg;

/// Clamps values to an inclusive interval.
pub trait Clamp: Sized {
    /// Returns this value limited to `[min, max]`.
    ///
    /// Panics if `min > max` or either bound is unordered (NaN for floats).
    /// An unordered input value is returned unchanged.
    fn clamp(self, min: Self, max: Self) -> Self;
}

impl<T: PartialOrd> Clamp for T {
    #[inline]
    fn clamp(self, min: Self, max: Self) -> Self {
        assert!(min <= max, "invalid clamp bounds");
        if self < min {
            min
        } else if self > max {
            max
        } else {
            self
        }
    }
}

/// Limits scalar magnitude or vector Euclidean length.
pub trait ClampMagnitude<Limit = Self>: Sized {
    /// Clamps scalars to `[-limit, limit]`; vectors use a scalar length limit.
    ///
    /// Panics if `limit` is negative or unordered. Scalar implementations
    /// treat a negative zero limit as positive zero and preserve NaN inputs.
    /// Vector implementations require every component to be finite and panic
    /// otherwise; a positive infinite limit leaves a finite vector unchanged.
    fn clamp_magnitude(self, limit: Limit) -> Self;
}

impl<T> ClampMagnitude for T
where
    T: Clamp + Abs + AdditiveIdentity + Neg<Output = T> + PartialOrd + Copy,
{
    #[inline]
    fn clamp_magnitude(self, limit: Self) -> Self {
        assert!(limit >= T::ZERO, "limit must be non-negative");
        let limit = limit.abs();
        Clamp::clamp(self, -limit, limit)
    }
}

/// Approximate equality with a compile-time epsilon tolerance.
pub trait IsEq: Sized {
    /// Compares floats with a tolerance of `T` machine epsilons.
    ///
    /// For finite inputs, tests
    /// `abs(self - other) <= T * EPSILON * max(1, abs(self), abs(other))`,
    /// evaluated in a scaled form to avoid overflow. This is an absolute
    /// tolerance near zero and a relative tolerance at larger magnitudes.
    /// It does not count representable steps (ULPs).
    ///
    /// Equal infinities and signed zeros compare equal; NaNs never do.
    /// `T = 0` uses exact floating-point equality. Approximate equality is
    /// not transitive and does not change `PartialEq` semantics.
    fn is_eq<const T: u32>(self, other: Self) -> bool;
}
/// Provides scalar approximate-equality implementations for the listed primitive types.
macro_rules! impl_is_eq { ($($ty:ty),+) => {$( impl IsEq for $ty {
                #[inline]
                fn is_eq<const T: u32>(self, other: Self) -> bool {
                    if self == other {
                        return true;
                    }
                    if T == 0 || !self.is_finite() || !other.is_finite() {
                        return false;
                    }
                    let scale = (1.0 as $ty).max(self.abs()).max(other.abs());
                    let tolerance = (T as $ty) * <$ty>::EPSILON;
                    let difference = (self - other).abs();
                    if difference.is_finite() {
                        difference / scale <= tolerance
                    } else {
                        // Opposite finite extremes can overflow during subtraction.
                        (self / scale - other / scale).abs() <= tolerance
                    }
                }

} )+}; }
impl_is_eq!(f32, f64);

/// Midpoint evaluation without intermediate overflow.
pub trait Midpoint: Sized {
    /// Returns the midpoint; integer results round toward zero.
    /// Nonzero implementations panic if the midpoint would be zero.
    fn midpoint(self, other: Self) -> Self;
}

impl Midpoint for f32 {
    #[inline]
    fn midpoint(self, other: Self) -> Self {
        f32::midpoint(self, other)
    }
}
impl Midpoint for f64 {
    #[inline]
    fn midpoint(self, other: Self) -> Self {
        f64::midpoint(self, other)
    }
}
#[cfg(feature = "half")]
impl Midpoint for half::f16 {
    #[inline]
    fn midpoint(self, other: Self) -> Self {
        half::f16::from_f32(f32::midpoint(self.to_f32(), other.to_f32()))
    }
}
#[cfg(feature = "half")]
impl Midpoint for half::bf16 {
    #[inline]
    fn midpoint(self, other: Self) -> Self {
        half::bf16::from_f32(f32::midpoint(self.to_f32(), other.to_f32()))
    }
}
