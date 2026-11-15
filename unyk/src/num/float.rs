//! Fundamental floating-point properties and representation operations.
//!
//! Additional capabilities such as square root or trigonometry are separate
//! traits in [`crate::ops`]; require them at the point of use.

use crate::num::{
    identity::{AdditiveIdentity, MultiplicativeIdentity},
    int::{UnsignedInt, ZeroableInt},
};

use core::{
    cmp::Ordering,
    num::FpCategory,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

/// Fundamental floating-point properties, arithmetic, and binary representation.
///
/// Implementors must keep the masks, widths, exponent limits, constants, and
/// bit conversions consistent with the represented format. Algorithms that
/// inspect these fields assume an IEEE-style binary sign/exponent/fraction
/// representation; a specific algorithm may impose narrower format limits.
/// Additional operation capabilities remain separate trait bounds.
pub trait Float:
    Copy
    + PartialEq
    + PartialOrd
    + AdditiveIdentity
    + MultiplicativeIdentity
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// Converts a double-precision scalar to this floating-point type.
    fn from_f64(value: f64) -> Self;

    /// Unsigned integer type matching this float's representation width.
    type Bits: UnsignedInt + ZeroableInt<ZeroableUnsigned = Self::Bits>;

    /// Euler's number, `e`.
    const E: Self;

    /// The reciprocal of pi, `1 / π`.
    const FRAC_1_PI: Self;

    /// The reciprocal of the square root of two, `1 / sqrt(2)`.
    const FRAC_1_SQRT_2: Self;

    /// Two divided by pi, `2 / π`.
    const FRAC_2_PI: Self;

    /// The reciprocal of the square root of pi.
    const FRAC_1_SQRT_PI: Self;

    /// The reciprocal of the square root of `2π`.
    const FRAC_1_SQRT_2PI: Self;

    /// Two divided by the square root of pi.
    const FRAC_2_SQRT_PI: Self;

    /// Half of pi, `π / 2`.
    const FRAC_PI_2: Self;

    /// One third of pi, `π / 3`.
    const FRAC_PI_3: Self;

    /// One quarter of pi, `π / 4`.
    const FRAC_PI_4: Self;

    /// One sixth of pi, `π / 6`.
    const FRAC_PI_6: Self;

    /// One eighth of pi, `π / 8`.
    const FRAC_PI_8: Self;

    /// The natural logarithm of ten, `ln(10)`.
    const LN_10: Self;

    /// The natural logarithm of two, `ln(2)`.
    const LN_2: Self;

    /// The base-10 logarithm of Euler's number, `log10(e)`.
    const LOG10_E: Self;

    /// The base-2 logarithm of Euler's number, `log2(e)`.
    const LOG2_E: Self;

    /// Pi, the ratio of a circle's circumference to its diameter.
    const PI: Self;

    /// The square root of three.
    const SQRT_3: Self;

    /// The reciprocal of the square root of three.
    const FRAC_1_SQRT_3: Self;

    /// The square root of five.
    const SQRT_5: Self;

    /// The reciprocal of the square root of five.
    const FRAC_1_SQRT_5: Self;

    /// The square root of two, `sqrt(2)`.
    const SQRT_2: Self;

    /// Tau, the ratio of a circle's circumference to its radius, `2π`.
    const TAU: Self;

    /// The base-10 logarithm of two, `log10(2)`.
    const LOG10_2: Self;

    /// The base-2 logarithm of ten, `log2(10)`.
    const LOG2_10: Self;

    /// The golden ratio.
    const GOLDEN_RATIO: Self;

    /// The Euler–Mascheroni constant.
    const EULER_GAMMA: Self;

    /// Largest finite value.
    const MAX: Self;

    /// Smallest finite value (most negative).
    const MIN: Self;

    /// Smallest positive normal value.
    const MIN_POSITIVE: Self;

    /// Positive safe-integer bound, `2^MANTISSA_DIGITS - 1`.
    ///
    /// Every integer in the inclusive range between `MIN_SAFE_INTEGER` and
    /// this bound, together with its adjacent integers, is exactly representable.
    /// Larger exactly representable integers also exist.
    const MAX_SAFE_INTEGER: Self::Bits;

    /// Largest base-10 exponent such that `10^MAX_10_EXP` is finite.
    const MAX_10_EXP: i32;

    /// Largest binary exponent such that `2^(MAX_EXP - 1)` is finite.
    const MAX_EXP: i32;

    /// Smallest base-10 exponent before values become subnormal.
    const MIN_10_EXP: i32;

    /// Smallest binary exponent before values become subnormal.
    const MIN_EXP: i32;

    /// Mask selecting the sign bit.
    const SIGN_MASK: Self::Bits;

    /// Mask selecting the exponent bits.
    const EXPONENT_MASK: Self::Bits;

    /// Mask selecting the stored mantissa bits.
    const MANTISSA_MASK: Self::Bits;

    /// Not-a-number value.
    const NAN: Self;

    /// Positive infinity.
    const INFINITY: Self;

    /// Negative infinity.
    const NEG_INFINITY: Self;

    /// Radix of the floating-point representation (2 for IEEE-754).
    const RADIX: u32;

    /// Total number of bits in the floating-point representation.
    const BITS: u32;

    /// Number of significant binary digits, including the implicit leading bit.
    const MANTISSA_DIGITS: u32;

    /// Approximate number of significant decimal digits.
    const DIGITS: u32;

    /// Negative safe-integer bound, `-(2^MANTISSA_DIGITS - 1)`.
    const MIN_SAFE_INTEGER: <Self::Bits as UnsignedInt>::Signed;

    /// Number of stored fraction bits in the IEEE-754 representation.
    ///
    /// This excludes the implicit leading significand bit for normal values.
    const MANTISSA_BITS: usize;

    /// Number of exponent bits in the IEEE-754 representation.
    const EXPONENT_BITS: usize;

    /// The difference between `1.0` and the next representable value.
    const EPSILON: Self;

    /// Returns whether this value is finite.
    fn is_finite(self) -> bool;

    /// Returns whether this value is infinite.
    fn is_infinite(self) -> bool;

    /// Returns whether this value is NaN.
    fn is_nan(self) -> bool;

    /// Constructs a floating-point value from its raw IEEE-754 bit pattern.
    fn from_bits(bits: Self::Bits) -> Self;

    /// Returns the raw IEEE-754 bit pattern of this value.
    fn to_bits(self) -> Self::Bits;

    /// Returns the integer part of the value, rounded toward zero.
    fn trunc(self) -> Self;

    /// Returns the fractional part of the value.
    fn fract(self) -> Self;

    /// Rounds toward positive infinity.
    fn ceil(self) -> Self;

    /// Rounds toward negative infinity.
    fn floor(self) -> Self;

    /// Rounds to the nearest integer, breaking ties away from zero.
    fn round(self) -> Self;

    /// Rounds to the nearest integer, breaking ties toward the even integer.
    fn round_ties_even(self) -> Self;

    /// Returns the IEEE-754 category of this value.
    fn classify(self) -> FpCategory;

    /// Returns whether this value is finite, nonzero, and normal.
    fn is_normal(self) -> bool;

    /// Returns whether this value is nonzero and subnormal.
    fn is_subnormal(self) -> bool;

    /// Returns the next greater representable value; preserves NaNs and positive infinity.
    fn next_up(self) -> Self;

    /// Returns the next smaller representable value; preserves NaNs and negative infinity.
    fn next_down(self) -> Self;

    /// Converts radians to degrees, following the primitive conversion.
    fn to_degrees(self) -> Self;

    /// Converts degrees to radians, following the primitive conversion.
    fn to_radians(self) -> Self;

    /// Performs addition while permitting algebraic optimizations.
    ///
    /// Optimizations such as reassociation may change the result compared with `+`.
    fn algebraic_add(self, rhs: Self) -> Self;

    /// Performs subtraction while permitting algebraic optimizations.
    ///
    /// Optimizations such as reassociation may change the result compared with `-`.
    fn algebraic_sub(self, rhs: Self) -> Self;

    /// Performs multiplication while permitting algebraic optimizations.
    ///
    /// Optimizations such as reassociation may change the result compared with `*`.
    fn algebraic_mul(self, rhs: Self) -> Self;

    /// Performs division while permitting algebraic optimizations.
    ///
    /// Optimizations such as reassociation may change the result compared with `/`.
    fn algebraic_div(self, rhs: Self) -> Self;

    /// Performs remainder while permitting algebraic optimizations.
    ///
    /// Optimizations such as reassociation may change the result compared with `%`.
    fn algebraic_rem(self, rhs: Self) -> Self;

    /// Compares values using IEEE-754 total ordering, including NaNs and signed zero.
    fn total_cmp(self, other: Self) -> Ordering;
}

#[inline]
#[cfg(not(feature = "std"))]
/// Clears fractional binary32 representation bits to round toward zero.
fn trunc_f32(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    if exponent < 0 {
        return f32::from_bits(bits & 0x8000_0000);
    }
    if exponent >= 23 {
        return value;
    }
    let fractional_mask = (1u32 << (23 - exponent)) - 1;
    f32::from_bits(bits & !fractional_mask)
}

#[inline]
#[cfg(not(feature = "std"))]
/// Clears fractional binary64 representation bits to round toward zero.
fn trunc_f64(value: f64) -> f64 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exponent < 0 {
        return f64::from_bits(bits & 0x8000_0000_0000_0000);
    }
    if exponent >= 52 {
        return value;
    }
    let fractional_mask = (1u64 << (52 - exponent)) - 1;
    f64::from_bits(bits & !fractional_mask)
}

#[inline]
#[cfg(not(feature = "std"))]
/// Returns the binary32 fractional part by subtracting truncation.
fn fract_f32(value: f32) -> f32 {
    value - trunc_f32(value)
}

#[inline]
#[cfg(not(feature = "std"))]
/// Returns the binary64 fractional part by subtracting truncation.
fn fract_f64(value: f64) -> f64 {
    value - trunc_f64(value)
}

/// Implements fundamental representation operations and constants for native float widths.
macro_rules! impl_float {
    ($(($ty:ty, $module:ident, $bits:ty, $signed:ty, $trunc:ident, $fract:ident, $mantissa_bits:literal, $exponent_bits:literal, $max_exact:literal, $sign_mask:literal, $exponent_mask:literal, $mantissa_mask:literal)),+ $(,)?) => {
        $(
            impl Float for $ty {
                #[inline]
                fn from_f64(value: f64) -> Self { value as Self }
                type Bits = $bits;
                const E: Self = core::$module::consts::E;
                const FRAC_1_PI: Self = core::$module::consts::FRAC_1_PI;
                const FRAC_1_SQRT_2: Self = core::$module::consts::FRAC_1_SQRT_2;
                const FRAC_2_PI: Self = core::$module::consts::FRAC_2_PI;
                const FRAC_1_SQRT_PI: Self = 0.564189583547756286948079451560772586_f64 as $ty;
                const FRAC_1_SQRT_2PI: Self = 0.398942280401432677939946059934381868_f64 as $ty;
                const FRAC_2_SQRT_PI: Self = 1.12837916709551257389615890312154517_f64 as $ty;
                const FRAC_PI_2: Self = core::$module::consts::FRAC_PI_2;
                const FRAC_PI_3: Self = core::$module::consts::FRAC_PI_3;
                const FRAC_PI_4: Self = core::$module::consts::FRAC_PI_4;
                const FRAC_PI_6: Self = core::$module::consts::FRAC_PI_6;
                const FRAC_PI_8: Self = core::$module::consts::FRAC_PI_8;
                const LN_10: Self = core::$module::consts::LN_10;
                const LN_2: Self = core::$module::consts::LN_2;
                const LOG10_E: Self = core::$module::consts::LOG10_E;
                const LOG2_E: Self = core::$module::consts::LOG2_E;
                const PI: Self = core::$module::consts::PI;
                const SQRT_3: Self = 1.732050807568877293527446341505872367_f64 as $ty;
                const FRAC_1_SQRT_3: Self = 0.577350269189625764509148780501957456_f64 as $ty;
                const SQRT_5: Self = 2.23606797749978969640917366873127623_f64 as $ty;
                const FRAC_1_SQRT_5: Self = 0.44721359549995793928183473374625524_f64 as $ty;
                const SQRT_2: Self = core::$module::consts::SQRT_2;
                const TAU: Self = core::$module::consts::TAU;
                const LOG10_2: Self = core::$module::consts::LOG10_2;
                const LOG2_10: Self = core::$module::consts::LOG2_10;
                const GOLDEN_RATIO: Self = 1.618033988749894848204586834365638118_f64 as $ty;
                const EULER_GAMMA: Self = 0.577215664901532860606512090082402431_f64 as $ty;
                const MAX: Self = <$ty>::MAX;
                const MIN: Self = <$ty>::MIN;
                const MIN_POSITIVE: Self = <$ty>::MIN_POSITIVE;
                const MAX_SAFE_INTEGER: Self::Bits = $max_exact;
                const MAX_10_EXP: i32 = <$ty>::MAX_10_EXP;
                const MAX_EXP: i32 = <$ty>::MAX_EXP;
                const MIN_10_EXP: i32 = <$ty>::MIN_10_EXP;
                const MIN_EXP: i32 = <$ty>::MIN_EXP;
                const SIGN_MASK: Self::Bits = $sign_mask;
                const EXPONENT_MASK: Self::Bits = $exponent_mask;
                const MANTISSA_MASK: Self::Bits = $mantissa_mask;
                const NAN: Self = <$ty>::NAN;
                const INFINITY: Self = <$ty>::INFINITY;
                const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;
                const RADIX: u32 = <$ty>::RADIX;
                const BITS: u32 = (1 + $mantissa_bits + $exponent_bits) as u32;
                const MANTISSA_DIGITS: u32 = <$ty>::MANTISSA_DIGITS;
                const DIGITS: u32 = <$ty>::DIGITS;
                const MIN_SAFE_INTEGER: <Self::Bits as UnsignedInt>::Signed = -($max_exact as $signed);
                const MANTISSA_BITS: usize = $mantissa_bits;
                const EXPONENT_BITS: usize = $exponent_bits;
                const EPSILON: Self = <$ty>::EPSILON;

                #[inline]
                fn is_finite(self) -> bool {
                    <$ty>::is_finite(self)
                }

                #[inline]
                fn is_infinite(self) -> bool {
                    <$ty>::is_infinite(self)
                }

                #[inline]
                fn is_nan(self) -> bool {
                    <$ty>::is_nan(self)
                }

                #[inline]
                fn from_bits(bits: Self::Bits) -> Self {
                    <$ty>::from_bits(bits)
                }

                #[inline]
                fn to_bits(self) -> Self::Bits {
                    <$ty>::to_bits(self)
                }

                #[inline]
                fn trunc(self) -> Self {
                    #[cfg(feature="std")] { <$ty>::trunc(self) }
                    #[cfg(not(feature="std"))] { $trunc(self) }
                }

                #[inline]
                fn fract(self) -> Self {
                    #[cfg(feature="std")] { <$ty>::fract(self) }
                    #[cfg(not(feature="std"))] { $fract(self) }
                }

                #[inline]
                fn ceil(self) -> Self {
                    #[cfg(feature = "std")]
                    { <$ty>::ceil(self) }
                    #[cfg(not(feature = "std"))]
                    { let t = $trunc(self); if self > t { t + 1.0 } else { t } }
                }

                #[inline]
                fn floor(self) -> Self {
                    #[cfg(feature = "std")]
                    { <$ty>::floor(self) }
                    #[cfg(not(feature = "std"))]
                    { let t = $trunc(self); if self < t { t - 1.0 } else { t } }
                }

                #[inline]
                fn round(self) -> Self {
                    #[cfg(feature = "std")]
                    { <$ty>::round(self) }
                    #[cfg(not(feature = "std"))]
                    { let t = $trunc(self); let difference = (self - t).abs(); if difference >= 0.5 { t + (1.0 as $ty).copysign(self) } else { t } }
                }

                #[inline]
                fn round_ties_even(self) -> Self {
                    #[cfg(feature = "std")]
                    { <$ty>::round_ties_even(self) }
                    #[cfg(not(feature = "std"))]
                    { let t = $trunc(self); let difference = (self - t).abs(); if difference > 0.5 || (difference == 0.5 && t % 2.0 != 0.0) { t + (1.0 as $ty).copysign(self) } else { t } }
                }

                #[inline]
                fn classify(self) -> FpCategory { <$ty>::classify(self) }

                #[inline]
                fn is_normal(self) -> bool { <$ty>::is_normal(self) }

                #[inline]
                fn is_subnormal(self) -> bool { <$ty>::is_subnormal(self) }

                #[inline]
                fn next_up(self) -> Self { <$ty>::next_up(self) }

                #[inline]
                fn next_down(self) -> Self { <$ty>::next_down(self) }


                #[inline]
                fn to_degrees(self) -> Self { <$ty>::to_degrees(self) }

                #[inline]
                fn to_radians(self) -> Self { <$ty>::to_radians(self) }

                #[inline]
                fn algebraic_add(self, rhs: Self) -> Self {
                    self + rhs
                }

                #[inline]
                fn algebraic_sub(self, rhs: Self) -> Self {
                    self - rhs
                }

                #[inline]
                fn algebraic_mul(self, rhs: Self) -> Self {
                    self * rhs
                }

                #[inline]
                fn algebraic_div(self, rhs: Self) -> Self {
                    self / rhs
                }

                #[inline]
                fn algebraic_rem(self, rhs: Self) -> Self {
                    self % rhs
                }

                #[inline]
                fn total_cmp(self, other: Self) -> Ordering {
                    <$ty>::total_cmp(&self, &other)
                }
            }
        )+
    };
}

impl_float!(
    (
        f32,
        f32,
        u32,
        i32,
        trunc_f32,
        fract_f32,
        23,
        8,
        16_777_215,
        0x8000_0000,
        0x7f80_0000,
        0x007f_ffff
    ),
    (
        f64,
        f64,
        u64,
        i64,
        trunc_f64,
        fract_f64,
        52,
        11,
        9_007_199_254_740_991,
        0x8000_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0x000f_ffff_ffff_ffff
    ),
);

#[cfg(feature = "half")]
/// Implements fundamental float operations for optional 16-bit formats via their bit layouts.
macro_rules! impl_half_float {
    ($ty:ty, $mantissa_bits:literal, $exponent_bits:literal, $max_exact:literal, $sign_mask:literal, $exponent_mask:literal, $mantissa_mask:literal) => {
        impl Float for $ty {
            type Bits = u16;
            const E: Self = <$ty>::from_f64_const(core::f64::consts::E);
            const FRAC_1_PI: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_1_PI);
            const FRAC_1_SQRT_2: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_1_SQRT_2);
            const FRAC_2_PI: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_2_PI);
            const FRAC_1_SQRT_PI: Self =
                <$ty>::from_f64_const(0.564189583547756286948079451560772586_f64);
            const FRAC_1_SQRT_2PI: Self =
                <$ty>::from_f64_const(0.398942280401432677939946059934381868_f64);
            const FRAC_2_SQRT_PI: Self =
                <$ty>::from_f64_const(1.12837916709551257389615890312154517_f64);
            const FRAC_PI_2: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_PI_2);
            const FRAC_PI_3: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_PI_3);
            const FRAC_PI_4: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_PI_4);
            const FRAC_PI_6: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_PI_6);
            const FRAC_PI_8: Self = <$ty>::from_f64_const(core::f64::consts::FRAC_PI_8);
            const LN_10: Self = <$ty>::from_f64_const(core::f64::consts::LN_10);
            const LN_2: Self = <$ty>::from_f64_const(core::f64::consts::LN_2);
            const LOG10_E: Self = <$ty>::from_f64_const(core::f64::consts::LOG10_E);
            const LOG2_E: Self = <$ty>::from_f64_const(core::f64::consts::LOG2_E);
            const PI: Self = <$ty>::from_f64_const(core::f64::consts::PI);
            const SQRT_3: Self = <$ty>::from_f64_const(1.732050807568877293527446341505872367_f64);
            const FRAC_1_SQRT_3: Self =
                <$ty>::from_f64_const(0.577350269189625764509148780501957456_f64);
            const SQRT_5: Self = <$ty>::from_f64_const(2.23606797749978969640917366873127623_f64);
            const FRAC_1_SQRT_5: Self =
                <$ty>::from_f64_const(0.44721359549995793928183473374625524_f64);
            const SQRT_2: Self = <$ty>::from_f64_const(core::f64::consts::SQRT_2);
            const TAU: Self = <$ty>::from_f64_const(core::f64::consts::TAU);
            const LOG10_2: Self = <$ty>::from_f64_const(core::f64::consts::LOG10_2);
            const LOG2_10: Self = <$ty>::from_f64_const(core::f64::consts::LOG2_10);
            const GOLDEN_RATIO: Self =
                <$ty>::from_f64_const(1.618033988749894848204586834365638118_f64);
            const EULER_GAMMA: Self =
                <$ty>::from_f64_const(0.577215664901532860606512090082402431_f64);
            const MAX: Self = <$ty>::MAX;
            const MIN: Self = <$ty>::MIN;
            const MIN_POSITIVE: Self = <$ty>::MIN_POSITIVE;
            const MAX_SAFE_INTEGER: Self::Bits = $max_exact;
            const MAX_10_EXP: i32 = <$ty>::MAX_10_EXP;
            const MAX_EXP: i32 = <$ty>::MAX_EXP;
            const MIN_10_EXP: i32 = <$ty>::MIN_10_EXP;
            const MIN_EXP: i32 = <$ty>::MIN_EXP;
            const SIGN_MASK: Self::Bits = $sign_mask;
            const EXPONENT_MASK: Self::Bits = $exponent_mask;
            const MANTISSA_MASK: Self::Bits = $mantissa_mask;
            const NAN: Self = <$ty>::NAN;
            const INFINITY: Self = <$ty>::INFINITY;
            const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;
            const RADIX: u32 = <$ty>::RADIX;
            const BITS: u32 = (1 + $mantissa_bits + $exponent_bits) as u32;
            const MANTISSA_DIGITS: u32 = <$ty>::MANTISSA_DIGITS;
            const DIGITS: u32 = <$ty>::DIGITS;
            const MIN_SAFE_INTEGER: <Self::Bits as UnsignedInt>::Signed = -($max_exact as i16);
            const MANTISSA_BITS: usize = $mantissa_bits;
            const EXPONENT_BITS: usize = $exponent_bits;
            const EPSILON: Self = <$ty>::EPSILON;

            #[inline]
            fn from_f64(value: f64) -> Self {
                <$ty>::from_f64(value)
            }
            #[inline]
            fn from_bits(bits: u16) -> Self {
                <$ty>::from_bits(bits)
            }
            #[inline]
            fn to_bits(self) -> u16 {
                <$ty>::to_bits(self)
            }
            #[inline]
            fn is_finite(self) -> bool {
                <$ty>::is_finite(self)
            }
            #[inline]
            fn is_infinite(self) -> bool {
                <$ty>::is_infinite(self)
            }
            #[inline]
            fn is_nan(self) -> bool {
                <$ty>::is_nan(self)
            }
            #[inline]
            fn classify(self) -> FpCategory {
                <$ty>::classify(self)
            }
            #[inline]
            fn is_normal(self) -> bool {
                <$ty>::is_normal(self)
            }
            #[inline]
            fn is_subnormal(self) -> bool {
                self.classify() == FpCategory::Subnormal
            }
            #[inline]
            fn total_cmp(self, other: Self) -> Ordering {
                <$ty>::total_cmp(&self, &other)
            }
            #[inline]
            fn next_up(self) -> Self {
                if self.is_nan() || self == Self::INFINITY {
                    return self;
                }
                if self == Self::ZERO {
                    return Self::from_bits(1);
                }
                let bits = self.to_bits();
                Self::from_bits(if self < Self::ZERO {
                    bits - 1
                } else {
                    bits + 1
                })
            }
            fn next_down(self) -> Self {
                if self.is_nan() || self == Self::NEG_INFINITY {
                    return self;
                }
                if self == Self::ZERO {
                    return Self::from_bits(0x8001);
                }
                let bits = self.to_bits();
                Self::from_bits(if self < Self::ZERO {
                    bits + 1
                } else {
                    bits - 1
                })
            }
            #[inline]
            fn trunc(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::trunc(self.to_f32()))
            }
            #[inline]
            fn fract(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::fract(self.to_f32()))
            }
            #[inline]
            fn ceil(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::ceil(self.to_f32()))
            }
            #[inline]
            fn floor(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::floor(self.to_f32()))
            }
            #[inline]
            fn round(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::round(self.to_f32()))
            }
            #[inline]
            fn round_ties_even(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::round_ties_even(self.to_f32()))
            }
            #[inline]
            fn to_degrees(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::to_degrees(self.to_f32()))
            }
            #[inline]
            fn to_radians(self) -> Self {
                <$ty>::from_f32(<f32 as Float>::to_radians(self.to_f32()))
            }
            #[inline]
            fn algebraic_add(self, rhs: Self) -> Self {
                <$ty>::from_f32(self.to_f32() + rhs.to_f32())
            }
            #[inline]
            fn algebraic_sub(self, rhs: Self) -> Self {
                <$ty>::from_f32(self.to_f32() - rhs.to_f32())
            }
            #[inline]
            fn algebraic_mul(self, rhs: Self) -> Self {
                <$ty>::from_f32(self.to_f32() * rhs.to_f32())
            }
            #[inline]
            fn algebraic_div(self, rhs: Self) -> Self {
                <$ty>::from_f32(self.to_f32() / rhs.to_f32())
            }
            #[inline]
            fn algebraic_rem(self, rhs: Self) -> Self {
                <$ty>::from_f32(self.to_f32() % rhs.to_f32())
            }
        }
    };
}
#[cfg(feature = "half")]
impl_half_float!(half::f16, 10, 5, 2047, 0x8000, 0x7c00, 0x03ff);
#[cfg(feature = "half")]
impl_half_float!(half::bf16, 7, 8, 255, 0x8000, 0x7f80, 0x007f);
