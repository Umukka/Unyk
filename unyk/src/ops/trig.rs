//! Circular trigonometric operations in radians.
//!
//! Primitive methods are used with `std`. Local kernels use split remainders
//! and full-range Payne–Hanek reduction for large finite arguments without `std`.

#[cfg(not(feature = "std"))]
use crate::kernels;
/// The sine operation.
pub trait Sin {
    /// Result type of the operation.
    type Output;
    /// Returns the sine in radians.
    /// Infinite inputs return NaN.
    fn sin(self) -> Self::Output;
}

/// The cosine operation.
pub trait Cos {
    /// Result type of the operation.
    type Output;
    /// Returns the cosine in radians.
    /// Infinite inputs return NaN.
    fn cos(self) -> Self::Output;
}

/// The tangent operation.
pub trait Tan {
    /// Result type of the operation.
    type Output;
    /// Returns the tangent in radians.
    /// Infinite inputs return NaN.
    fn tan(self) -> Self::Output;
}

/// The inverse sine operation.
pub trait Asin {
    /// Result type of the operation.
    type Output;
    /// Returns the inverse sine in radians.
    /// Returns NaN for inputs outside [-1, 1].
    fn asin(self) -> Self::Output;
}

/// The inverse cosine operation.
pub trait Acos {
    /// Result type of the operation.
    type Output;
    /// Returns the inverse cosine in radians.
    /// Returns NaN for inputs outside [-1, 1].
    fn acos(self) -> Self::Output;
}

/// The inverse tangent operation.
pub trait Atan {
    /// Result type of the operation.
    type Output;
    /// Returns the inverse tangent in radians.
    fn atan(self) -> Self::Output;
}

/// Joint sine and cosine evaluation, sharing argument reduction.
pub trait SinCos {
    /// Scalar type of each component.
    type Output;
    /// Returns `(sin(self), cos(self))` for an angle in radians.
    fn sin_cos(self) -> (Self::Output, Self::Output);
}

/// Quadrant-aware inverse tangent.
pub trait Atan2<Rhs = Self> {
    /// Result type of the operation.
    type Output;
    /// Returns the angle of `(x, self)` in radians, in [-π, π].
    /// Signed zeros and infinities determine the quadrant as in primitive floats.
    fn atan2(self, x: Rhs) -> Self::Output;
}

/// Connects unary trigonometric traits to native methods or range-reduced kernels.
macro_rules! impl_trig {
    ($tr:ident, $method:ident) => {
        impl_trig!(@scalar f32, $tr, $method);
        impl_trig!(@scalar f64, $tr, $method);
    };
    (@scalar $ty:ty, $tr:ident, $method:ident) => {
        impl $tr for $ty {
            type Output = Self;
            #[inline]
            fn $method(self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::$method(self) }
                #[cfg(not(feature = "std"))]
                { kernels::$method(self as f64) as $ty }
            }
        }
    };
}
impl_trig!(Sin, sin);
impl_trig!(Cos, cos);
impl_trig!(Tan, tan);
impl_trig!(Asin, asin);
impl_trig!(Acos, acos);
impl_trig!(Atan, atan);

/// Implements shared sine/cosine evaluation and quadrant-aware inverse tangent.
macro_rules! impl_paired_trig {
    ($($ty:ty),+ $(,)?) => {$(
        impl SinCos for $ty {
            type Output = Self;
            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                #[cfg(feature = "std")]
                { <$ty>::sin_cos(self) }
                #[cfg(not(feature = "std"))]
                {
                    let (s, c) = kernels::sincos(self as f64);
                    (s as $ty, c as $ty)
                }
            }
        }
        impl Atan2 for $ty {
            type Output = Self;
            #[inline]
            fn atan2(self, x: Self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::atan2(self, x) }
                #[cfg(not(feature = "std"))]
                { kernels::atan2(self as f64, x as f64) as $ty }
            }
        }
    )+};
}
impl_paired_trig!(f32, f64);

/// Forwards optional half-precision paired trigonometry through binary64 kernels.
#[cfg(feature = "half")]
macro_rules! impl_half_paired_trig {
    ($($ty:ty),+ $(,)?) => { $(
        impl SinCos for $ty {
            type Output = Self;
            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                let (sin, cos) = SinCos::sin_cos(self.to_f64());
                (<$ty>::from_f64(sin), <$ty>::from_f64(cos))
            }
        }
        impl Atan2 for $ty {
            type Output = Self;
            #[inline]
            fn atan2(self, x: Self) -> Self { <$ty>::from_f64(Atan2::atan2(self.to_f64(), x.to_f64())) }
        }
    )+ };
}
#[cfg(feature = "half")]
impl_half_paired_trig!(half::f16, half::bf16);
