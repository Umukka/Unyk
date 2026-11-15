//! Floating-point square roots and integer square-root capabilities.

#[cfg(feature = "half")]
use half::{bf16, f16};

/// Provides a native or software square-root entry point for a floating representation.
macro_rules! impl_sqrt {
    ($ty:ty, $bits:ty, $name:ident, $soft:ident, $fraction:literal, $bias:literal) => {
        /// Computes the square root, rounded to the nearest representable value.
        ///
        /// Uses the standard implementation with `std`, otherwise integer
        /// arithmetic. Preserves signed zero; negative inputs return NaN.
        #[inline]
        pub fn $name(value: $ty) -> $ty {
            #[cfg(feature = "std")]
            {
                value.sqrt()
            }
            #[cfg(not(feature = "std"))]
            {
                $soft(value)
            }
        }

        #[cfg(not(feature = "std"))]
        fn $soft(value: $ty) -> $ty {
            if value == 0.0 || value.is_nan() {
                return value;
            }
            if value < 0.0 {
                return <$ty>::NAN;
            }
            if value.is_infinite() {
                return value;
            }
            let bits = value.to_bits();
            let hidden = 1u128 << $fraction;
            let fraction_mask = (hidden - 1) as $bits;
            let mut significand = (bits & fraction_mask) as u128;
            let mut exponent = (bits >> $fraction) as i32 - $bias;
            if exponent == -$bias {
                exponent += 1;
                while significand < hidden {
                    significand <<= 1;
                    exponent -= 1;
                }
            } else {
                significand |= hidden;
            }
            if exponent & 1 != 0 {
                significand <<= 1;
                exponent -= 1;
            }
            let radicand = significand << $fraction;
            let mut root = radicand.isqrt();
            let remainder = radicand - root * root;
            if remainder > root {
                root += 1;
            }
            let mut result_exponent = exponent / 2 + $bias;
            if root == hidden << 1 {
                root >>= 1;
                result_exponent += 1;
            }
            <$ty>::from_bits(
                ((result_exponent as $bits) << $fraction) | ((root as $bits) & fraction_mask),
            )
        }
    };
}

impl_sqrt!(f32, u32, sqrtf32, software_sqrtf32, 23, 127);
impl_sqrt!(f64, u64, sqrtf64, software_sqrtf64, 52, 1023);

/// Computes the square root of an f16 value.
#[inline]
#[cfg(feature = "half")]
pub fn sqrtf16(value: f16) -> f16 {
    f16::from_f64(sqrtf64(value.to_f64()))
}

/// Computes the square root of a bf16 value.
#[inline]
#[cfg(feature = "half")]
pub fn sqrtbf16(value: bf16) -> bf16 {
    bf16::from_f64(sqrtf64(value.to_f64()))
}

/// A type with a square-root operation.
pub trait Sqrt {
    /// The result type of the square-root operation.
    type Output;

    /// Computes the square root of this value.
    fn sqrt(self) -> Self::Output;
}

/// An integer type with a floor square-root operation.
pub trait ISqrt {
    /// Computes the floor of the square root; panics for a negative input.
    fn isqrt(self) -> Self;
}

/// Integer square root with domain validation.
pub trait CheckedISqrt: ISqrt + Sized {
    /// Returns the floor square root, or None for a negative input.
    fn checked_isqrt(self) -> Option<Self>;
}

impl Sqrt for f32 {
    type Output = Self;

    #[inline]
    fn sqrt(self) -> Self::Output {
        sqrtf32(self)
    }
}

impl Sqrt for f64 {
    type Output = Self;

    #[inline]
    fn sqrt(self) -> Self::Output {
        sqrtf64(self)
    }
}

/// Forwards integer square-root operations to primitive implementations.
macro_rules! impl_isqrt {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ISqrt for $ty {
                #[inline]
                fn isqrt(self) -> Self {
                    <$ty>::isqrt(self)
                }
            }
        )+
    };
}

impl_isqrt!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);
/// Integer square root with a caller-verified nonnegative input.
pub trait UncheckedISqrt: CheckedISqrt {
    /// Returns the floor square root without checking the sign.
    ///
    /// # Safety
    /// The input must be nonnegative.
    unsafe fn unchecked_isqrt(self) -> Self;
}
/// Implements caller-validated square roots for signed integers through unsigned representations.
macro_rules! impl_unchecked_isqrt { ($(($s:ty,$u:ty)),+) => {$(
 impl UncheckedISqrt for $s {
  #[inline]
  unsafe fn unchecked_isqrt(self)->Self {
   // SAFETY: caller guarantees nonnegative input.
   unsafe {core::hint::assert_unchecked(self>=0);}
   (self as $u).isqrt() as Self
  }
 }
)+}; }
impl_unchecked_isqrt!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize)
);

/// Returns checked square roots for signed integers, rejecting negative values.
macro_rules! impl_checked_isqrt {
    (unsigned: $($ty:ty),+ $(,)?) => {$(
        impl CheckedISqrt for $ty {
            #[inline]
            fn checked_isqrt(self) -> Option<Self> { Some(<$ty>::isqrt(self)) }
        }
    )+};
    (signed: $($ty:ty),+ $(,)?) => {$(
        impl CheckedISqrt for $ty {
            #[inline]
            fn checked_isqrt(self) -> Option<Self> { <$ty>::checked_isqrt(self) }
        }
    )+};
}
impl_checked_isqrt!(unsigned: u8,u16,u32,u64,u128,usize);
impl_checked_isqrt!(signed: i8,i16,i32,i64,i128,isize);

/// Connects optional half-precision square-root traits to their existing scalar kernels.
#[cfg(feature = "half")]
macro_rules! impl_half_sqrt {
    ($(($ty:ty, $function:ident)),+ $(,)?) => { $(
        impl Sqrt for $ty {
            type Output = Self;
            #[inline]
            fn sqrt(self) -> Self { $function(self) }
        }
    )+ };
}
#[cfg(feature = "half")]
impl_half_sqrt!((f16, sqrtf16), (bf16, sqrtbf16));
