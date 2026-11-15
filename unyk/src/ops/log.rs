//! Integer logarithms, floating-point logarithms, and configurable log approximations.

use crate::{
    approx::{CompactApprox, LogApproximation, PreciseApprox},
    num::{float::Float, int::Int},
    ops::bits::BitCount,
};

/// Parameters for the atanh-series logarithm implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogApproxParams {
    /// Number of atanh-series coefficients evaluated (at most 20).
    pub series_terms: usize,
    /// Coefficients `1/3, 1/5, ...` for `ln(m) = 2 atanh((m-1)/(m+1))`.
    pub atanh_coefficients: [f64; 20],
    /// High and low parts of `ln(2)`.
    pub ln_2_parts: [f64; 2],
    /// High and low parts of `1/ln(2)`.
    pub inv_ln_2_parts: [f64; 2],
    /// `1/ln(10)`.
    pub inv_ln_10: f64,
    /// High and low parts of `log10(2)`.
    pub log10_2_parts: [f64; 2],
}

/// Odd-power atanh-series coefficients used by logarithm range reduction.
const LOG_ATANH_COEFFICIENTS: [f64; 20] = [
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
    1.0 / 27.0,
    1.0 / 29.0,
    1.0 / 31.0,
    1.0 / 33.0,
    1.0 / 35.0,
    1.0 / 37.0,
    1.0 / 39.0,
    1.0 / 41.0,
];

/// Parameters tuned for a good speed/accuracy balance.
pub const LOG_APPROX_PRECISE: LogApproxParams = LogApproxParams {
    series_terms: 12,
    atanh_coefficients: LOG_ATANH_COEFFICIENTS,
    ln_2_parts: [
        6.931_471_803_691_238_164_90e-1,
        1.908_214_929_270_587_700_02e-10,
    ],
    inv_ln_2_parts: [1.442_695_040_888_963_387_00, 2.035_527_374_093_103_3e-17],
    inv_ln_10: 4.342_944_819_032_518_166_68e-1,
    log10_2_parts: [
        3.010_299_956_636_117_713_06e-1,
        3.694_239_077_158_930_786_16e-13,
    ],
};

/// Parameters using a reduced series for lower-cost logarithms.
pub const LOG_APPROX_COMPACT: LogApproxParams = LogApproxParams {
    series_terms: 5,
    ..LOG_APPROX_PRECISE
};

/// Full-series parameters for reliable logarithms.
pub const LOG_APPROX_RELIABLE: LogApproxParams = LogApproxParams {
    series_terms: 20,
    ..LOG_APPROX_PRECISE
};

/// Full-series logarithm backend used by the standard logarithm traits.
pub struct ReliableLogApprox;

impl LogApproximation for PreciseApprox {
    const LOG_APPROX: LogApproxParams = LOG_APPROX_PRECISE;
}

impl LogApproximation for CompactApprox {
    const LOG_APPROX: LogApproxParams = LOG_APPROX_COMPACT;
}

impl LogApproximation for ReliableLogApprox {
    #[inline]
    fn ln_f32(x: f32) -> f32 {
        Self::ln_f64(x as f64) as f32
    }
    #[inline]
    fn log2_f32(x: f32) -> f32 {
        Self::log2_f64(x as f64) as f32
    }
    #[inline]
    fn log10_f32(x: f32) -> f32 {
        Self::log10_f64(x as f64) as f32
    }
    #[inline]
    fn ln_1p_f32(x: f32) -> f32 {
        Self::ln_1p_f64(x as f64) as f32
    }
    #[inline]
    fn log_f32(x: f32, base: f32) -> f32 {
        Self::log_f64(x as f64, base as f64) as f32
    }

    const LOG_APPROX: LogApproxParams = LOG_APPROX_RELIABLE;
}

/// Mask selecting the stored binary64 significand fraction.
const F64_FRACTION_MASK: u64 = (1u64 << 52) - 1;
/// Mask selecting an extracted binary64 exponent field.
const F64_EXPONENT_MASK: u64 = 0x7ff;
/// Binary64 representation of one, used to reconstruct normalized significands.
const F64_ONE_BITS: u64 = 0x3ff0_0000_0000_0000;
/// Binary64 square-root-of-two boundary for logarithm argument reduction.
const F64_SQRT_2_BITS: u64 = 0x3ff6_a09e_667f_3bcd;

#[inline]
/// Evaluates the reduced logarithm series with the selected coefficient count.
fn twice_atanh_series(s: f64, params: LogApproxParams) -> f64 {
    let z = s * s;
    let terms = params
        .series_terms
        .clamp(1, params.atanh_coefficients.len());
    let coefficients = &params.atanh_coefficients[..terms];
    let mut polynomial = coefficients[terms - 1];
    for coefficient in coefficients[..terms - 1].iter().rev() {
        polynomial = *coefficient + z * polynomial;
    }
    2.0 * s * (1.0 + z * polynomial)
}

/// Returns `(k, ln(m))` for positive finite `x = 2^k * m`, with
/// `sqrt(1/2) <= m < sqrt(2)`.
#[inline]
fn log_parts_f64(x: f64, params: LogApproxParams) -> (i32, f64) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & F64_EXPONENT_MASK) as i32;
    let fraction = bits & F64_FRACTION_MASK;

    let (mut exponent, fraction) = if exponent == 0 {
        // Normalize subnormals without performing an inexact scaling step.
        let highest_bit = (u64::BITS - 1 - fraction.leading_zeros()) as i32;
        let normalized_fraction = (fraction << (52 - highest_bit)) & F64_FRACTION_MASK;
        (highest_bit - 1074, normalized_fraction)
    } else {
        (exponent - 1023, fraction)
    };

    let mut mantissa = f64::from_bits(F64_ONE_BITS | fraction);
    if mantissa.to_bits() >= F64_SQRT_2_BITS {
        mantissa *= 0.5;
        exponent += 1;
    }

    // log(m) = 2 atanh(s), where s = (m - 1) / (m + 1).
    // The reduction bounds |s| below 0.172; backend parameters select the
    // truncation point for the desired speed/accuracy tradeoff.
    let s = (mantissa - 1.0) / (mantissa + 1.0);
    let log_mantissa = twice_atanh_series(s, params);
    (exponent, log_mantissa)
}

#[inline]
/// Evaluates the natural logarithm with the selected approximation parameters.
pub(crate) fn ln_with_params(x: f64, params: LogApproxParams) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    let (exponent, log_mantissa) = log_parts_f64(x, params);
    let exponent = exponent as f64;
    exponent * params.ln_2_parts[0] + (log_mantissa + exponent * params.ln_2_parts[1])
}

#[inline]
/// Evaluates the base-two logarithm with the selected approximation parameters.
pub(crate) fn log2_with_params(x: f64, params: LogApproxParams) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    let (exponent, log_mantissa) = log_parts_f64(x, params);
    if log_mantissa == 0.0 {
        return exponent as f64;
    }
    let fractional =
        log_mantissa * params.inv_ln_2_parts[0] + log_mantissa * params.inv_ln_2_parts[1];
    exponent as f64 + fractional
}

#[inline]
/// Evaluates the base-ten logarithm with split constants and selected parameters.
pub(crate) fn log10_with_params(x: f64, params: LogApproxParams) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    let (exponent, log_mantissa) = log_parts_f64(x, params);
    let exponent = exponent as f64;
    exponent * params.log10_2_parts[0]
        + (log_mantissa * params.inv_ln_10 + exponent * params.log10_2_parts[1])
}

#[inline]
/// Evaluates `ln(1 + x)`, retaining small inputs without cancellation.
pub(crate) fn ln_1p_with_params(x: f64, params: LogApproxParams) -> f64 {
    if x == 0.0 {
        return x;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x < -1.0 {
        return f64::NAN;
    }
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    if x >= -0.5 && x <= 0.5 {
        // This form retains tiny x that would be rounded away by 1 + x.
        let s = x / (2.0 + x);
        return twice_atanh_series(s, params);
    }

    // Correct for rounding in u = 1 + x before taking its logarithm.
    let u = 1.0 + x;
    let correction = (if x > 0.0 {
        1.0 - (u - x)
    } else {
        x - (u - 1.0)
    }) / u;
    ln_with_params(u, params) + correction
}

#[inline]
/// Evaluates a logarithm with a supplied base and approximation parameters.
pub(crate) fn log_with_params(value: f64, base: f64, params: LogApproxParams) -> f64 {
    if value < 0.0 || base <= 0.0 || base == 1.0 {
        return f64::NAN;
    }
    ln_with_params(value, params) / ln_with_params(base, params)
}

/// Natural logarithm.
pub trait Ln {
    /// Result type of the natural logarithm.
    type Output;

    /// Returns the natural logarithm of this value.
    fn ln(self) -> Self::Output;
}

/// Base-2 logarithm.
pub trait Log2 {
    /// Result type of the base-2 logarithm.
    type Output;

    /// Returns the base-2 logarithm of this value.
    fn log2(self) -> Self::Output;
}

/// Base-10 logarithm.
pub trait Log10 {
    /// Result type of the base-10 logarithm.
    type Output;

    /// Returns the base-10 logarithm of this value.
    fn log10(self) -> Self::Output;
}

/// Logarithm of `self` in an arbitrary base: `log_base(self)`.
pub trait Log<Base = Self> {
    /// Result type of the logarithm operation.
    type Output;

    /// Returns the logarithm of `self` in `base`.
    fn log(self, base: Base) -> Self::Output;
}

/// `ln(1 + self)`, accurate for tiny `self`.
pub trait Ln1p {
    /// Result type of `ln(1 + self)`.
    type Output;

    /// Returns `ln(1 + self)`, retaining accuracy for values near zero.
    fn ln_1p(self) -> Self::Output;
}

/// Unbiased binary exponent, C99 `ilogb`.
/// `0` gives `i32::MIN`, `±inf` and NaN give `i32::MAX`
pub trait ILogB {
    /// Returns the unbiased exponent, including the documented special values.
    fn ilogb(self) -> i32;
}

/// `floor(log2(self))`. `ilog2` panics on 0.
pub trait ILog2: Int {
    /// Returns `Some(floor(log2(self)))`, or `None` if `self` is zero.
    fn checked_ilog2(self) -> Option<u32>;

    /// Returns `floor(log2(self))`; panics if `self` is zero.
    #[inline]
    fn ilog2(self) -> u32 {
        self.checked_ilog2()
            .expect("argument of integer logarithm must be positive")
    }
    /// Integer logarithm without validating the domain.
    ///
    /// # Safety
    /// The value must be positive.
    #[inline]
    unsafe fn unchecked_ilog2(self) -> u32
    where
        Self: BitCount,
    {
        unsafe {
            core::hint::assert_unchecked(self >= Self::ONE);
        }
        Self::BITS - 1 - self.leading_zeros()
    }
}

/// `floor(log10(self))`. `ilog10` panics on 0.
pub trait ILog10: Int {
    /// Returns `Some(floor(log10(self)))`, or `None` if `self` is zero.
    fn checked_ilog10(self) -> Option<u32>;

    /// Returns `floor(log10(self))`; panics if `self` is zero.
    #[inline]
    fn ilog10(self) -> u32 {
        self.checked_ilog10()
            .expect("argument of integer logarithm must be positive")
    }
    /// Integer logarithm without validating the domain.
    ///
    /// # Safety
    /// The value must be positive.
    unsafe fn unchecked_ilog10(self) -> u32 {
        unsafe {
            core::hint::assert_unchecked(self >= Self::ONE);
        }
        let mut n = self;
        let mut exponent = 0;
        // Construct ten using only the integer capability, including narrow types.
        let two = Self::ONE + Self::ONE;
        let ten = (two + two) * two + two;
        while n >= ten {
            n = n / ten;
            exponent += 1;
        }
        exponent
    }
}

/// `floor(log_base(self))`. `None` if `self == 0` or `base < 2`.
/// `ilog` panics in those cases.
pub trait ILog: Int {
    /// Returns `floor(log_base(self))`, or `None` for zero or a base less than 2.
    fn checked_ilog(self, base: Self) -> Option<u32>;

    /// Returns `floor(log_base(self))`; panics if `self` is zero or `base` is less than 2.
    #[inline]
    fn ilog(self, base: Self) -> u32 {
        self.checked_ilog(base)
            .expect("argument must be positive and base must be at least 2")
    }
    /// Integer logarithm without validating the domain.
    ///
    /// # Safety
    /// The value must be positive and base at least two.
    unsafe fn unchecked_ilog(self, base: Self) -> u32 {
        unsafe {
            core::hint::assert_unchecked(self >= Self::ONE && base > Self::ONE);
        }
        let mut n = self;
        let mut exponent = 0;
        while n >= base {
            n = n / base;
            exponent += 1;
        }
        exponent
    }
}

/// Connects floating logarithm traits to native methods and configurable no_std kernels.
macro_rules! impl_float_logs {
    ($ty:ty, $ln:ident, $log2:ident, $log10:ident, $log:ident, $ln1p:ident) => {
        impl Ln for $ty {
            type Output = Self;

            #[inline]
            fn ln(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::ln(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    ReliableLogApprox::$ln(self)
                }
            }
        }

        impl Log2 for $ty {
            type Output = Self;

            #[inline]
            fn log2(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::log2(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    ReliableLogApprox::$log2(self)
                }
            }
        }

        impl Log10 for $ty {
            type Output = Self;

            #[inline]
            fn log10(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::log10(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    ReliableLogApprox::$log10(self)
                }
            }
        }

        impl Log<$ty> for $ty {
            type Output = Self;

            #[inline]
            fn log(self, base: $ty) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    // Keep the trait's domain consistent with its no_std implementation.
                    if base <= 0.0 || base == 1.0 {
                        return <$ty>::NAN;
                    }
                    <$ty>::log(self, base)
                }
                #[cfg(not(feature = "std"))]
                {
                    ReliableLogApprox::$log(self, base)
                }
            }
        }

        impl Ln1p for $ty {
            type Output = Self;

            #[inline]
            fn ln_1p(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::ln_1p(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    ReliableLogApprox::$ln1p(self)
                }
            }
        }
    };
}

impl_float_logs!(f64, ln_f64, log2_f64, log10_f64, log_f64, ln_1p_f64);
impl_float_logs!(f32, ln_f32, log2_f32, log10_f32, log_f32, ln_1p_f32);

/// Implements checked integer base-two logarithms from leading-zero counts.
macro_rules! impl_ilog2 {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ILog2 for $ty {
                #[inline]
                fn checked_ilog2(self) -> Option<u32> {
                    if self == 0 {
                        None
                    } else {
                        let bits = (core::mem::size_of::<$ty>() * 8) as u32;
                        Some(bits - 1 - self.leading_zeros())
                    }
                }
            }
        )+
    };
}

impl_ilog2!(u8, u16, u32, u64, u128, usize);

/// Implements checked integer base-ten logarithms for the listed unsigned types.
macro_rules! impl_ilog10 {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ILog10 for $ty {
                #[inline]
                fn checked_ilog10(self) -> Option<u32> {
                    if self == 0 {
                        return None;
                    }

                    let mut value = self;
                    let mut exponent = 0;
                    while value >= 10 {
                        value /= 10;
                        exponent += 1;
                    }
                    Some(exponent)
                }
            }
        )+
    };
}

impl_ilog10!(u8, u16, u32, u64, u128, usize);

/// Implements checked integer logarithms with a caller-selected base.
macro_rules! impl_ilog {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ILog for $ty {
                #[inline]
                fn checked_ilog(self, base: Self) -> Option<u32> {
                    if self == 0 || base < 2 {
                        return None;
                    }

                    let mut value = self;
                    let mut exponent = 0;
                    while value >= base {
                        value /= base;
                        exponent += 1;
                    }
                    Some(exponent)
                }
            }
        )+
    };
}

impl_ilog!(u8, u16, u32, u64, u128, usize);

/// Extracts unbiased binary exponents, including subnormal and special-value cases.
macro_rules! impl_ilogb {
    ($ty:ty, $bits:ty) => {
        impl ILogB for $ty {
            #[inline]
            fn ilogb(self) -> i32 {
                let fraction_bits = <$ty as Float>::MANTISSA_BITS as u32;
                let exponent_bits = <$ty as Float>::EXPONENT_BITS as u32;
                let bias = ((1u32 << (exponent_bits - 1)) - 1) as i32;
                let one: $bits = 1;
                let storage_bits = (core::mem::size_of::<$bits>() * 8) as u32;
                let sign_mask = one << (storage_bits - 1);
                let exponent_mask = (one << exponent_bits) - one;
                let fraction_mask = (one << fraction_bits) - one;
                let bits = self.to_bits() & !sign_mask;
                let exponent = ((bits >> fraction_bits) & exponent_mask) as i32;
                let fraction = bits & fraction_mask;
                let max_exponent = (1i32 << exponent_bits) - 1;

                if exponent == max_exponent {
                    // C99 ilogb reports FP_ILOGB0 for infinities and NaNs.
                    i32::MAX
                } else if exponent == 0 {
                    if fraction == 0 {
                        i32::MIN
                    } else {
                        // Subnormals have no implicit leading 1. The highest
                        // set fraction bit determines their unbiased exponent.
                        (storage_bits - 1 - fraction.leading_zeros()) as i32 + 1
                            - fraction_bits as i32
                            - bias
                    }
                } else {
                    exponent - bias
                }
            }
        }
    };
}

impl_ilogb!(f32, u32);
impl_ilogb!(f64, u64);

/// Forwards optional half-precision natural logarithms through binary64 kernels.
#[cfg(feature = "half")]
macro_rules! impl_half_natural_logs {
    ($($ty:ty),+ $(,)?) => { $(
        impl Ln for $ty {
            type Output = Self;
            #[inline]
            fn ln(self) -> Self { <$ty>::from_f64(Ln::ln(self.to_f64())) }
        }
        impl Ln1p for $ty {
            type Output = Self;
            #[inline]
            fn ln_1p(self) -> Self { <$ty>::from_f64(Ln1p::ln_1p(self.to_f64())) }
        }
    )+ };
}
#[cfg(feature = "half")]
impl_half_natural_logs!(half::f16, half::bf16);
