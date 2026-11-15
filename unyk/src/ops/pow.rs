//! Exponentiation capabilities with independently selected exponent types.

#[cfg(not(feature = "std"))]
use crate::kernels;
/// Raises a value to a power.
///
/// Implementations choose the exponent type through `Rhs`. For floating-point
/// values, `Pow<i32>` is intended for integer exponents and `Pow<Self>` for
/// floating-point exponents. Integer implementations follow primitive `pow`
/// overflow behavior: overflowing powers panic when overflow checks are enabled
/// and wrap otherwise. Use [`crate::ops::CheckedPow`] or another explicit policy
/// trait to select a policy. Nonzero implementations also reject zero results.
pub trait Pow<Rhs> {
    /// Result type of the power operation.
    type Output;

    /// Returns `self` raised to `rhs`.
    fn pow(self, rhs: Rhs) -> Self::Output;
}

/// Forwards primitive integer powers with unsigned exponents.
macro_rules! impl_pow_u32 {
    ($($t:ty),*) => {
        $(
            impl Pow<u32> for $t {
                type Output = Self;

                #[inline]
                fn pow(self, rhs: u32) -> Self::Output {
                    <$t>::pow(self, rhs)
                }
            }
        )*
    };
}

impl_pow_u32!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// Implements floating powers with integer or floating exponents and no_std fallbacks.
macro_rules! impl_pow_float {
    ($ty:ty, $kernel:ident) => {
        impl Pow<i32> for $ty {
            type Output = Self;

            #[inline]
            fn pow(self, exponent: i32) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::powi(self, exponent)
                }
                #[cfg(not(feature = "std"))]
                {
                    pow_i32_f64(self as f64, exponent) as Self
                }
            }
        }

        impl Pow<$ty> for $ty {
            type Output = Self;

            #[inline]
            fn pow(self, exponent: Self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::powf(self, exponent)
                }
                #[cfg(not(feature = "std"))]
                {
                    kernels::$kernel(self, exponent)
                }
            }
        }
    };
}

#[cfg(not(feature = "std"))]
#[inline]
/// Raises a binary64 base to a signed exponent by squaring, reciprocating for negatives.
fn pow_i32_f64(base: f64, exponent: i32) -> f64 {
    if exponent == 0 {
        return 1.0;
    }
    if base.is_nan() {
        return base + base;
    }

    let mut factor = if exponent < 0 { 1.0 / base } else { base };
    let mut remaining = exponent.unsigned_abs();
    let mut result = 1.0;
    while remaining != 0 {
        if remaining & 1 != 0 {
            result *= factor;
        }
        remaining >>= 1;
        if remaining != 0 {
            factor *= factor;
        }
    }
    result
}

impl_pow_float!(f32, powf);
impl_pow_float!(f64, pow);
