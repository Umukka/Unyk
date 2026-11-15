//! Internal numerical kernels adapted from rust-lang/libm 0.2.16.
//! Source and licensing details are in README.md and LICENSE.txt in this directory.
#![allow(clippy::all)]

use crate::num::float::Float;
/// Forces a floating evaluation through a volatile read, retaining upstream exception behavior.
macro_rules! force_eval {
    ($value:expr) => {{
        // SAFETY: the temporary is initialized and alive throughout this read.
        // Preserve the upstream routines' deliberate floating-point evaluations.
        unsafe { core::ptr::read_volatile(&$value) }
    }};
}
/// Performs the indexed table access used by the imported numerical kernels.
macro_rules! i {
    ($array:expr, $index:expr, ==, $rhs:expr) => {
        $array[$index] == $rhs
    };
    ($array:expr, $index:expr) => {
        $array[$index]
    };
    ($array:expr, $index:expr, =, $rhs:expr) => {
        $array[$index] = $rhs
    };
    ($array:expr, $index:expr, +=, $rhs:expr) => {
        $array[$index] += $rhs
    };
    ($array:expr, $index:expr, -=, $rhs:expr) => {
        $array[$index] -= $rhs
    };
    ($array:expr, $index:expr, &=, $rhs:expr) => {
        $array[$index] &= $rhs
    };
}
/// Performs the floating division used by the imported numerical kernels.
macro_rules! div {
    ($a:expr, $b:expr) => {
        $a / $b
    };
}

#[cfg(not(feature = "std"))]
/// Binary64 sine with argument reduction.
mod sin;
#[cfg(not(feature = "std"))]
pub(crate) use sin::sin;
#[cfg(not(feature = "std"))]
/// Binary64 cosine with argument reduction.
mod cos;
#[cfg(not(feature = "std"))]
pub(crate) use cos::cos;
#[cfg(not(feature = "std"))]
/// Joint binary64 sine/cosine evaluation sharing range reduction.
mod sincos;
#[cfg(not(feature = "std"))]
pub(crate) use sincos::sincos;
#[cfg(not(feature = "std"))]
/// Binary64 tangent with argument reduction.
mod tan;
#[cfg(not(feature = "std"))]
pub(crate) use tan::tan;
#[cfg(not(feature = "std"))]
/// Binary64 inverse sine with rational approximation.
mod asin;
#[cfg(not(feature = "std"))]
pub(crate) use asin::asin;
#[cfg(not(feature = "std"))]
/// Binary64 inverse cosine with rational approximation.
mod acos;
#[cfg(not(feature = "std"))]
pub(crate) use acos::acos;
#[cfg(not(feature = "std"))]
/// Binary64 inverse tangent with reduced arguments.
mod atan;
#[cfg(not(feature = "std"))]
pub(crate) use atan::atan;
#[cfg(not(feature = "std"))]
/// Quadrant-aware binary64 inverse tangent.
mod atan2;
#[cfg(not(feature = "std"))]
pub(crate) use atan2::atan2;
#[cfg(not(feature = "std"))]
/// Range reduction by pi/2 for ordinary finite arguments.
mod rem_pio2;
#[cfg(not(feature = "std"))]
pub(crate) use rem_pio2::rem_pio2;
#[cfg(not(feature = "std"))]
/// Large-argument Payne–Hanek reduction using split reciprocal-pi tables.
mod rem_pio2_large;
#[cfg(not(feature = "std"))]
pub(crate) use rem_pio2_large::rem_pio2_large;
/// Reduced-argument sine polynomial kernel.
mod k_sin;
pub(crate) use k_sin::k_sin;
/// Reduced-argument cosine polynomial kernel.
mod k_cos;
pub(crate) use k_cos::k_cos;
#[cfg(not(feature = "std"))]
/// Reduced-argument tangent polynomial kernel.
mod k_tan;
#[cfg(not(feature = "std"))]
pub(crate) use k_tan::k_tan;
/// Error-function and complementary-error-function kernels.
mod erf;
pub(crate) use erf::{erf, erfc};
/// Gamma function with reflection and rational approximation.
mod tgamma;
pub(crate) use tgamma::tgamma;
/// Binary64 real exponentiation with split logarithm and exponential evaluation.
mod pow;
pub(crate) use pow::pow;
#[cfg(not(feature = "std"))]
/// Binary32 real exponentiation with split logarithm and exponential evaluation.
mod powf;
#[cfg(not(feature = "std"))]
pub(crate) use powf::powf;
/// Binary64 exponential kernel with range reduction.
mod exp;
pub(crate) use exp::exp;

/// Clears the binary64 sign bit without changing the exponent or significand.
#[inline]
fn fabs(x: f64) -> f64 {
    x.abs()
}
/// Delegates to the shared no_std binary64 square-root implementation.
#[inline]
fn sqrt(x: f64) -> f64 {
    crate::ops::sqrt::sqrtf64(x)
}
/// Rounds a binary64 value down using the fundamental floating-point contract.
#[inline]
fn floor(x: f64) -> f64 {
    Float::floor(x)
}
/// Returns the high 32 bits of a binary64 representation.
#[inline]
fn get_high_word(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32
}
#[cfg(not(feature = "std"))]
/// Returns the low 32 bits of a binary64 representation.
#[inline]
fn get_low_word(x: f64) -> u32 {
    x.to_bits() as u32
}
/// Replaces the low 32 representation bits while preserving the high word.
#[inline]
fn with_set_low_word(x: f64, low: u32) -> f64 {
    f64::from_bits((x.to_bits() & 0xffff_ffff_0000_0000) | low as u64)
}
/// Replaces the high 32 representation bits while preserving the low word.
#[inline]
fn with_set_high_word(x: f64, high: u32) -> f64 {
    f64::from_bits((x.to_bits() & 0x0000_0000_ffff_ffff) | ((high as u64) << 32))
}
// Scale in exact, normal chunks, leaving subnormal rounding to the final step.
/// Multiplies a binary64 value by a power of two in stages to handle extreme exponents.
fn scalbn(mut x: f64, mut n: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    if n > 1023 {
        x *= f64::from_bits(2046u64 << 52);
        n -= 1023;
        if n > 1023 {
            x *= f64::from_bits(2046u64 << 52);
            n = (n - 1023).min(1023);
        }
    } else if n < -1022 {
        x *= f64::from_bits(54u64 << 52); // 2^-969
        n += 969;
        if n < -1022 {
            x *= f64::from_bits(54u64 << 52);
            n = (n + 969).max(-1022);
        }
    }
    x * f64::from_bits(((n + 1023) as u64) << 52)
}

#[cfg(not(feature = "std"))]
/// Clears the binary32 sign bit without changing the magnitude bits.
#[inline]
fn fabsf(x: f32) -> f32 {
    x.abs()
}
#[cfg(not(feature = "std"))]
/// Delegates to the shared no_std binary32 square-root implementation.
#[inline]
fn sqrtf(x: f32) -> f32 {
    crate::ops::sqrt::sqrtf32(x)
}
// A binary32 significand fits exactly in binary64. Scaling in binary64 and
// rounding once to binary32 also preserves the binary32 subnormal result.
#[cfg(not(feature = "std"))]
/// Scales a binary32 value through the binary64 scaling helper.
#[inline]
fn scalbnf(x: f32, n: i32) -> f32 {
    scalbn(x as f64, n) as f32
}
