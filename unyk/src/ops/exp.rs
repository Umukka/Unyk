//! Accurate exponential functions for IEEE-754 `f32` and `f64` values.

/// The natural exponential function, `e^x`.
pub trait Exp {
    /// Result type of the exponential operation.
    type Output;

    /// Returns `e` raised to `self`.
    fn exp(self) -> Self::Output;
}

/// The base-2 exponential function, `2^x`.
pub trait Exp2 {
    /// Result type of the base-2 exponential operation.
    type Output;

    /// Returns `2` raised to `self`.
    fn exp2(self) -> Self::Output;
}

/// Computes `e^x - 1` accurately when `x` is close to zero.
pub trait ExpM1 {
    /// Result type of the `e^x - 1` operation.
    type Output;

    /// Returns `e` raised to `self`, minus one.
    fn exp_m1(self) -> Self::Output;
}

#[cfg(not(feature = "std"))]
/// High part of ln(2) for exponential range reduction.
const LN_2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
#[cfg(not(feature = "std"))]
/// Low correction to ln(2) for exponential range reduction.
const LN_2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
#[cfg(not(feature = "std"))]
/// Reciprocal of ln(2) for selecting an integral binary exponent.
const INV_LN_2: f64 = 1.442_695_040_888_963_387_00;

// Coefficients 1/n! for n=2 through n=21. The range-reduced argument for exp
// has magnitude at most ln(2)/2, and exp_m1 uses this polynomial for |x| <= .5.
#[cfg(not(feature = "std"))]
/// Taylor coefficients evaluated on the reduced exponential interval.
const EXP_COEFFICIENTS: [f64; 20] = [
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5040.0,
    1.0 / 40320.0,
    1.0 / 362880.0,
    1.0 / 3_628_800.0,
    1.0 / 39_916_800.0,
    1.0 / 479_001_600.0,
    1.0 / 6_227_020_800.0,
    1.0 / 87_178_291_200.0,
    1.0 / 1_307_674_368_000.0,
    1.0 / 20_922_789_888_000.0,
    1.0 / 355_687_428_096_000.0,
    1.0 / 6_402_373_705_728_000.0,
    1.0 / 121_645_100_408_832_000.0,
    1.0 / 2_432_902_008_176_640_000.0,
    1.0 / 51_090_942_171_709_440_000.0,
];

#[inline]
#[cfg(not(feature = "std"))]
/// Evaluates the reduced-argument exponential polynomial.
fn exp_polynomial(x: f64) -> f64 {
    let mut polynomial = EXP_COEFFICIENTS[19];
    for coefficient in EXP_COEFFICIENTS[..19].iter().rev() {
        polynomial = *coefficient + x * polynomial;
    }
    polynomial
}

/// Multiplies `value` by `2^exponent`, allowing the final result to be
/// subnormal or to overflow without first constructing an unrepresentable
/// power of two.
#[inline]
pub(crate) fn scale_pow2(value: f64, exponent: i32) -> f64 {
    if exponent > 1024 {
        return f64::INFINITY;
    }
    if exponent == 1024 {
        return (value * f64::from_bits(0x7fe0_0000_0000_0000)) * 2.0;
    }
    if exponent >= -1022 {
        let scale = f64::from_bits(((exponent + 1023) as u64) << 52);
        return value * scale;
    }
    if exponent >= -1075 {
        // First scale by the smallest normal power, then by a normal power in
        // [-53, -1]. The second multiplication performs the subnormal rounding.
        let normal_scale = f64::from_bits(1u64 << 52);
        let subnormal_scale = f64::from_bits(((exponent + 2045) as u64) << 52);
        return (value * normal_scale) * subnormal_scale;
    }
    0.0
}

#[inline]
#[cfg(not(feature = "std"))]
/// Computes the no_std binary64 exponential with range reduction and overflow handling.
fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x > 710.0 {
        return f64::INFINITY;
    }
    if x < -750.0 {
        return 0.0;
    }

    // Reduce x = k*ln(2) + r, keeping |r| <= ln(2)/2. ln(2) is split so
    // subtracting k*LN_2_HI retains the low part of the reduction accurately.
    let scaled = x * INV_LN_2;
    let exponent = if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    };
    let exponent_f64 = exponent as f64;
    let reduced = (x - exponent_f64 * LN_2_HI) - exponent_f64 * LN_2_LO;

    // exp(r) = 1 + r + r^2 * (1/2! + r/3! + ...).
    let reduced_exp = 1.0 + reduced + reduced * reduced * exp_polynomial(reduced);
    scale_pow2(reduced_exp, exponent)
}

#[inline]
#[cfg(not(feature = "std"))]
/// Computes the no_std base-two exponential with integral and fractional exponent reduction.
fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY || x < -1075.0 {
        return 0.0;
    }
    if x >= 1024.0 {
        return f64::INFINITY;
    }

    // Separate the integral power of two to make exp2(n) exact for integer n.
    let exponent = if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    };
    let fraction = x - exponent as f64;
    let reduced_exp = exp_f64(fraction * LN_2_HI + fraction * LN_2_LO);
    scale_pow2(reduced_exp, exponent)
}

#[inline]
#[cfg(not(feature = "std"))]
/// Computes the no_std exponential minus one, avoiding cancellation near zero.
fn exp_m1_f64(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    if x.is_nan() {
        return x + x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }

    if x >= -0.5 && x <= 0.5 {
        return x + x * x * exp_polynomial(x);
    }
    exp_f64(x) - 1.0
}

/// Connects scalar exponential traits to native methods or no_std kernels.
macro_rules! impl_exp_traits {
    ($ty:ty, $widen:expr, $narrow:expr) => {
        impl Exp for $ty {
            type Output = Self;

            #[inline]
            fn exp(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::exp(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    let widen: fn($ty) -> f64 = $widen;
                    let narrow: fn(f64) -> $ty = $narrow;
                    narrow(exp_f64(widen(self)))
                }
            }
        }

        impl Exp2 for $ty {
            type Output = Self;

            #[inline]
            fn exp2(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::exp2(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    let widen: fn($ty) -> f64 = $widen;
                    let narrow: fn(f64) -> $ty = $narrow;
                    narrow(exp2_f64(widen(self)))
                }
            }
        }

        impl ExpM1 for $ty {
            type Output = Self;

            #[inline]
            fn exp_m1(self) -> Self::Output {
                #[cfg(feature = "std")]
                {
                    <$ty>::exp_m1(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    let widen: fn($ty) -> f64 = $widen;
                    let narrow: fn(f64) -> $ty = $narrow;
                    narrow(exp_m1_f64(widen(self)))
                }
            }
        }
    };
}

impl_exp_traits!(f64, |value: f64| value, |value: f64| value);
impl_exp_traits!(f32, |value: f32| value as f64, |value: f64| value as f32);

/// Forwards optional half-precision exponentials through the binary64 implementation.
#[cfg(feature = "half")]
macro_rules! impl_half_exp {
    ($($ty:ty),+ $(,)?) => { $(
        impl Exp for $ty {
            type Output = Self;
            #[inline]
            fn exp(self) -> Self { <$ty>::from_f64(Exp::exp(self.to_f64())) }
        }
    )+ };
}
#[cfg(feature = "half")]
impl_half_exp!(half::f16, half::bf16);
