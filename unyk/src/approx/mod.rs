//! Configurable, dependency-free scalar approximation backends for `no_std`.
//!
//! Accuracy depends on input range and scalar precision. See the package's
//! APPROXIMATIONS.md and measurements/approx-accuracy.csv for sampled errors.
//! Backend names describe polynomial budgets, not guaranteed speedups over
//! native methods. Ordinary math traits use standard methods with `std`.
//!
//! Implement the relevant parameter trait for a backend type; its typed
//! approximation methods are default-implemented from the associated constants.

use crate::ops::log::LogApproxParams;
#[cfg(feature = "half")]
use half::{bf16, f16};

/// Coefficients for the atan2 approximation:
/// `pi/4*r - r*(r - 1)*(linear + quadratic*r)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atan2ApproxParams {
    /// Constant coefficient of the correction polynomial.
    pub linear: f64,
    /// Coefficient of `r` in the correction polynomial.
    pub quadratic: f64,
}

/// Atan2 parameters with roughly 0.002 radians maximum error.
pub const ATAN2_APPROX_PRECISE: Atan2ApproxParams = Atan2ApproxParams {
    linear: 0.2447,
    quadratic: 0.0663,
};

/// Lower-cost atan2 parameters with roughly 0.01 radians maximum error.
pub const ATAN2_APPROX_COMPACT: Atan2ApproxParams = Atan2ApproxParams {
    linear: 0.28,
    quadratic: 0.0,
};

/// Parameters for the rational tanh approximation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivationApproxParams {
    /// Magnitudes at or above this value return signed one.
    pub saturation: f64,
    /// Number of numerator coefficients evaluated, in 1..=6.
    pub numerator_terms: usize,
    /// Number of denominator coefficients evaluated, in 1..=6.
    pub denominator_terms: usize,
    /// Six numerator coefficients, in ascending power order.
    pub numerator: [f64; 6],
    /// Six denominator coefficients, in ascending power order.
    pub denominator: [f64; 6],
}

/// Higher-accuracy activation parameters used by the built-in backend.
pub const ACTIVATION_APPROX_PRECISE: ActivationApproxParams = ActivationApproxParams {
    saturation: 8.0,
    numerator_terms: 6,
    denominator_terms: 6,
    numerator: [
        13_749_310_575.0,
        1_964_187_225.0,
        64_324_260.0,
        675_675.0,
        2_145.0,
        1.0,
    ],
    denominator: [
        13_749_310_575.0,
        6_547_290_750.0,
        413_513_100.0,
        7_567_560.0,
        45_045.0,
        66.0,
    ],
};

/// Compact activation parameters based on a cubic rational approximation.
pub const ACTIVATION_APPROX_COMPACT: ActivationApproxParams = ActivationApproxParams {
    saturation: 4.0,
    numerator_terms: 2,
    denominator_terms: 2,
    numerator: [27.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    denominator: [27.0, 9.0, 0.0, 0.0, 0.0, 0.0],
};

/// Coefficients and range-reduction constants for sine and cosine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SinCosApproxParams {
    /// Multiplier used to select the nearest multiple of pi/2.
    pub two_over_pi: f64,
    /// High, middle, and low parts of pi/2 used for range reduction.
    pub half_pi_parts: [f64; 3],
    /// Period used to reduce inputs too large for integer quadrant selection.
    pub period: f64,
    /// Largest input reduced by quadrant selection before period reduction.
    pub max_argument: f64,
    /// Polynomial coefficients in ascending powers of the squared reduced input.
    /// The polynomial is evaluated as `x * P(x * x)`.
    pub sine_coefficients: [f64; 8],
    /// Number of sine coefficients evaluated, in 1..=8.
    pub sine_terms: usize,
    /// Number of cosine coefficients evaluated, in 1..=9.
    pub cosine_terms: usize,
    /// Polynomial coefficients in ascending powers of the squared reduced input.
    pub cosine_coefficients: [f64; 9],
}

/// Higher-accuracy sine and cosine coefficients.
pub const SINCOS_APPROX_PRECISE: SinCosApproxParams = SinCosApproxParams {
    sine_terms: 8,
    cosine_terms: 9,
    two_over_pi: core::f64::consts::FRAC_2_PI,
    half_pi_parts: [
        1.570_796_326_734_125_6,
        6.077_100_506_303_966e-11,
        2.022_266_248_795_950_6e-21,
    ],
    period: core::f64::consts::TAU,
    max_argument: 1.0e15,
    sine_coefficients: [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362880.0,
        -1.0 / 39916800.0,
        1.0 / 6227020800.0,
        -1.0 / 1307674368000.0,
    ],
    cosine_coefficients: [
        1.0,
        -1.0 / 2.0,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40320.0,
        -1.0 / 3628800.0,
        1.0 / 479001600.0,
        -1.0 / 87178291200.0,
        1.0 / 20922789888000.0,
    ],
};

/// Reduced-degree sine and cosine polynomials; error depends on input range.
pub const SINCOS_APPROX_COMPACT: SinCosApproxParams = SinCosApproxParams {
    sine_terms: 5,
    cosine_terms: 7,
    sine_coefficients: [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362880.0,
        0.0,
        0.0,
        0.0,
    ],
    cosine_coefficients: [
        1.0,
        -1.0 / 2.0,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40320.0,
        -1.0 / 3628800.0,
        1.0 / 479001600.0,
        0.0,
        0.0,
    ],
    ..SINCOS_APPROX_PRECISE
};

/// Generates typed entry points and their scalar conversions for one approximation method.
macro_rules! define_typed_approximation_method {
    (@atan2 $name:ident, $ty:ty, $from_f64:expr) => {
        #[doc = concat!("Approximates atan2 in radians for ", stringify!($ty), ".")]
        fn $name(y: $ty, x: $ty) -> $ty {
            let from_f64: fn(f64) -> $ty = $from_f64;
            let pi = from_f64(core::f64::consts::PI);
            let half_pi = from_f64(core::f64::consts::FRAC_PI_2);
            let quarter_pi = from_f64(core::f64::consts::FRAC_PI_4);
            if x.is_nan() || y.is_nan() {
                return <$ty>::NAN;
            }
            if y == from_f64(0.0) {
                return if x.is_sign_negative() {
                    pi.copysign(y)
                } else {
                    y
                };
            }
            if x == from_f64(0.0) {
                return half_pi.copysign(y);
            }
            let ax = if x.is_sign_negative() { -x } else { x };
            let ay = if y.is_sign_negative() { -y } else { y };
            let r = if ax.is_infinite() && ay.is_infinite() {
                from_f64(1.0)
            } else {
                ax.min(ay) / ax.max(ay)
            };
            let params = Self::ATAN2_APPROX;
            let linear = from_f64(params.linear);
            let quadratic = from_f64(params.quadratic);
            let mut angle = quarter_pi * r - r * (r - from_f64(1.0)) * (linear + quadratic * r);
            if ay > ax {
                angle = half_pi - angle;
            }
            if x.is_sign_negative() {
                angle = pi - angle;
            }
            angle.copysign(y)
        }
    };
    (@tanh $name:ident, $ty:ty, $from_f64:expr) => {
        #[doc = concat!("Approximates hyperbolic tangent for ", stringify!($ty), ".")]
        fn $name(x: $ty) -> $ty {
            let from_f64: fn(f64) -> $ty = $from_f64;
            if x.is_nan() || x == from_f64(0.0) {
                return x;
            }
            let magnitude = if x.is_sign_negative() { -x } else { x };
            let params = Self::ACTIVATION_APPROX;
            if magnitude >= from_f64(params.saturation) {
                return from_f64(1.0).copysign(x);
            }
            let numerator_terms = params.numerator_terms.clamp(1, 6);
            let denominator_terms = params.denominator_terms.clamp(1, 6);
            let scale = params.numerator[..numerator_terms].iter()
                .chain(params.denominator[..denominator_terms].iter())
                .fold(0.0f64, |largest,c| largest.max(c.abs()));
            let z = magnitude * magnitude;
            let polynomial = |coefficients: &[f64]| coefficients.iter().rev()
                .fold(from_f64(0.0), |acc,c| from_f64(*c / scale) + z * acc);
            let numerator = magnitude * polynomial(&params.numerator[..numerator_terms]);
            let denominator = polynomial(&params.denominator[..denominator_terms]);
            (numerator / denominator).min(from_f64(1.0)).copysign(x)
        }
    };
    (@sigmoid $name:ident, $tanh:ident, $ty:ty, $from_f64:expr) => {
        #[doc = concat!("Approximates the logistic sigmoid for ", stringify!($ty), ".")]
        #[inline]
        fn $name(value: $ty) -> $ty {
            let from_f64: fn(f64) -> $ty = $from_f64;
            let half = from_f64(0.5);
            half * (from_f64(1.0) + Self::$tanh(half * value))
        }
    };
    (@sincos $sin_cos:ident, $sin:ident, $cos:ident, $ty:ty, $from_f64:expr,
        $to_i64:expr, $from_i64:expr, $to_f64:expr, $max_argument:expr, $reduce:expr) => {
        #[doc = concat!("Approximates sine and cosine for ", stringify!($ty), ". See APPROXIMATIONS.md for measured domains.")]
        #[inline]
        fn $sin_cos(x:$ty)->($ty,$ty) { $sin_cos::<true,true>(x,Self::SINCOS_APPROX) }
        #[doc = concat!("Approximates sine for ", stringify!($ty), ". Evaluates only the required polynomial.")]
        #[inline]
        fn $sin(x:$ty)->$ty { $sin_cos::<true,false>(x,Self::SINCOS_APPROX).0 }
        #[doc = concat!("Approximates cosine for ", stringify!($ty), ". Evaluates only the required polynomial.")]
        #[inline]
        fn $cos(x:$ty)->$ty { $sin_cos::<false,true>(x,Self::SINCOS_APPROX).1 }
    };
}

/// Generates a shared sine/cosine reduction and polynomial kernel for one scalar width.
macro_rules! define_sincos_kernel {
    (@sincos $sin_cos:ident, $sin:ident, $cos:ident, $ty:ty, $from_f64:expr,
        $to_i64:expr, $from_i64:expr, $to_f64:expr, $max_argument:expr, $reduce:expr) => {
        #[inline(always)]
        fn $sin_cos<const S: bool, const C: bool>(
            mut x: $ty,
            params: SinCosApproxParams,
        ) -> ($ty, $ty) {
            let from_f64: fn(f64) -> $ty = $from_f64;
            let to_i64: fn($ty) -> i64 = $to_i64;
            let from_i64: fn(i64) -> $ty = $from_i64;
            let to_f64: fn($ty) -> f64 = $to_f64;
            #[allow(unused_parens)]
            let reduce: fn($ty, $ty, $ty, $ty) -> $ty = $reduce;
            if !x.is_finite() {
                return (<$ty>::NAN, <$ty>::NAN);
            }
            if x == from_f64(0.0) {
                return (x, from_f64(1.0));
            }
            let max_argument = from_f64(params.max_argument.min($max_argument));
            if (if x.is_sign_negative() { -x } else { x }) > max_argument {
                x = x % from_f64(params.period);
            }
            let scaled = x * from_f64(params.two_over_pi);
            let half = from_f64(0.5);
            let quadrant = if scaled < from_f64(0.0) {
                to_i64(scaled - half)
            } else {
                to_i64(scaled + half)
            };
            let q = from_i64(quadrant);
            let hi = from_f64(params.half_pi_parts[0]);
            let middle = from_f64(params.half_pi_parts[0] - to_f64(hi) + params.half_pi_parts[1]);
            let tail = from_f64(
                (params.half_pi_parts[0] - to_f64(hi) + params.half_pi_parts[1]) - to_f64(middle)
                    + params.half_pi_parts[2],
            );
            let reduced = reduce(x, q, hi, middle) - q * tail;
            let square = reduced * reduced;
            let polynomial = |coefficients: &[f64]| {
                coefficients
                    .iter()
                    .rev()
                    .fold(from_f64(0.0), |acc, c| from_f64(*c) + square * acc)
            };
            let even = quadrant & 1 == 0;
            let sine = if (S && even) || (C && !even) {
                reduced * polynomial(&params.sine_coefficients[..params.sine_terms.clamp(1, 8)])
            } else {
                from_f64(0.0)
            };
            let cosine = if (C && even) || (S && !even) {
                polynomial(&params.cosine_coefficients[..params.cosine_terms.clamp(1, 9)])
            } else {
                from_f64(0.0)
            };
            match quadrant & 3 {
                0 => (sine, cosine),
                1 => (cosine, -sine),
                2 => (-sine, -cosine),
                _ => (-cosine, sine),
            }
        }
    };
}

define_sincos_kernel!(
    @sincos sin_cos_f64, sin_f64, cos_f64, f64,
    |value: f64| value,
    |value: f64| value as i64,
    |value: i64| value as f64,
    |value: f64| value,
    f64::INFINITY,
    (|x: f64, q: f64, hi: f64, lo: f64| x - q * hi - q * lo)
);
define_sincos_kernel!(
    @sincos sin_cos_f32, sin_f32, cos_f32, f32,
    |value: f64| value as f32,
    |value: f32| value as i64,
    |value: i64| value as f32,
    |value: f32| value as f64,
    8192.0,
    (|x: f32, q: f32, hi: f32, lo: f32| x - q * hi - q * lo)
);
#[cfg(feature = "half")]
define_sincos_kernel!(
    @sincos sin_cos_f16, sin_f16, cos_f16, f16,
    f16::from_f64,
    |value: f16| value.to_f64() as i64,
    |value: i64| f16::from_f64(value as f64),
    |value: f16| value.to_f64(),
    8192.0,
    (|x: f16, q: f16, hi: f16, lo: f16| x - q * hi - q * lo)
);
#[cfg(feature = "half")]
define_sincos_kernel!(
    @sincos sin_cos_bf16, sin_bf16, cos_bf16, bf16,
    bf16::from_f64,
    |value: bf16| value.to_f64() as i64,
    |value: i64| bf16::from_f64(value as f64),
    |value: bf16| value.to_f64(),
    8192.0,
    (|x: bf16, q: bf16, hi: bf16, lo: bf16| x - q * hi - q * lo)
);

/// Generates approximation capability traits and forwards precise/compact backend methods.
macro_rules! define_approximation_api {
    () => {
        /// Provides atan2 approximation parameters and its default implementation.
        pub trait Atan2Approximation {
            /// Parameters used by the default atan2 approximation.
            const ATAN2_APPROX: Atan2ApproxParams;

            define_typed_approximation_method!(@atan2 atan2_f64, f64, |value: f64| value);
            define_typed_approximation_method!(@atan2 atan2_f32, f32, |value: f64| value as f32);
            #[cfg(feature = "half")]
            define_typed_approximation_method!(@atan2 atan2_f16, f16, f16::from_f64);
            #[cfg(feature = "half")]
            define_typed_approximation_method!(@atan2 atan2_bf16, bf16, bf16::from_f64);
        }

        /// Provides activation approximation parameters and default implementations.
        pub trait ActivationApproximation {
            /// Parameters used by the default tanh and sigmoid approximations.
            const ACTIVATION_APPROX: ActivationApproxParams;

            define_typed_approximation_method!(@tanh tanh_f64, f64, |value: f64| value);
            define_typed_approximation_method!(@sigmoid sigmoid_f64, tanh_f64, f64, |value: f64| value);
            define_typed_approximation_method!(@tanh tanh_f32, f32, |value: f64| value as f32);
            define_typed_approximation_method!(@sigmoid sigmoid_f32, tanh_f32, f32, |value: f64| value as f32);
            #[cfg(feature = "half")]
            define_typed_approximation_method!(@tanh tanh_f16, f16, f16::from_f64);
            #[cfg(feature = "half")]
            define_typed_approximation_method!(@sigmoid sigmoid_f16, tanh_f16, f16, f16::from_f64);
            #[cfg(feature = "half")]
            define_typed_approximation_method!(@tanh tanh_bf16, bf16, bf16::from_f64);
            #[cfg(feature = "half")]
            define_typed_approximation_method!(@sigmoid sigmoid_bf16, tanh_bf16, bf16, bf16::from_f64);
        }

        /// Provides configurable sine and cosine approximation methods.
        pub trait SinCosApproximation {
            /// Approximates tangent; errors grow near its poles.

            #[inline]
            fn tan_f64(x:f64)->f64 {let (s,c)=Self::sin_cos_f64(x);s/c}
            /// Approximates tangent; errors grow near its poles.

            #[inline]
            fn tan_f32(x:f32)->f32 {let (s,c)=Self::sin_cos_f32(x);s/c}
            /// Approximates tangent; errors grow near its poles.
            #[cfg(feature="half")]
            #[inline]
            fn tan_f16(x:f16)->f16 {let (s,c)=Self::sin_cos_f16(x);s/c}
            /// Approximates tangent; errors grow near its poles.
            #[cfg(feature="half")]
            #[inline]
            fn tan_bf16(x:bf16)->bf16 {let (s,c)=Self::sin_cos_bf16(x);s/c}
            /// Parameters used by the default sine and cosine approximations.
            const SINCOS_APPROX: SinCosApproxParams;

            define_typed_approximation_method!(
                @sincos sin_cos_f64, sin_f64, cos_f64, f64,
                |value: f64| value,
                |value: f64| value as i64,
                |value: i64| value as f64,
                |value: f64| value,
                f64::INFINITY,
                (|x: f64, q: f64, hi: f64, lo: f64| x - q * hi - q * lo)
            );
            define_typed_approximation_method!(
                @sincos sin_cos_f32, sin_f32, cos_f32, f32,
                |value: f64| value as f32,
                |value: f32| value as i64,
                |value: i64| value as f32,
                |value: f32| value as f64,
                8192.0,
                (|x: f32, q: f32, hi: f32, lo: f32| x - q * hi - q * lo)
            );
            #[cfg(feature = "half")]
            define_typed_approximation_method!(
                @sincos sin_cos_f16, sin_f16, cos_f16, f16,
                f16::from_f64,
                |value: f16| value.to_f64() as i64,
                |value: i64| f16::from_f64(value as f64),
                |value: f16| value.to_f64(),
                8192.0,
                (|x: f16, q: f16, hi: f16, lo: f16| x - q * hi - q * lo)
            );
            #[cfg(feature = "half")]
            define_typed_approximation_method!(
                @sincos sin_cos_bf16, sin_bf16, cos_bf16, bf16,
                bf16::from_f64,
                |value: bf16| value.to_f64() as i64,
                |value: i64| bf16::from_f64(value as f64),
                |value: bf16| value.to_f64(),
                8192.0,
                (|x: bf16, q: bf16, hi: bf16, lo: bf16| x - q * hi - q * lo)
            );
        }
    };
}

/// Built-in precise approximation backend.
pub struct PreciseApprox;

/// Built-in compact approximation backend.
pub struct CompactApprox;

impl Atan2Approximation for PreciseApprox {
    const ATAN2_APPROX: Atan2ApproxParams = ATAN2_APPROX_PRECISE;
}

impl ActivationApproximation for PreciseApprox {
    const ACTIVATION_APPROX: ActivationApproxParams = ACTIVATION_APPROX_PRECISE;
}

impl SinCosApproximation for PreciseApprox {
    const SINCOS_APPROX: SinCosApproxParams = SINCOS_APPROX_PRECISE;
}

impl Atan2Approximation for CompactApprox {
    const ATAN2_APPROX: Atan2ApproxParams = ATAN2_APPROX_COMPACT;
}

impl ActivationApproximation for CompactApprox {
    const ACTIVATION_APPROX: ActivationApproxParams = ACTIVATION_APPROX_COMPACT;
}

impl SinCosApproximation for CompactApprox {
    const SINCOS_APPROX: SinCosApproxParams = SINCOS_APPROX_COMPACT;
}

/// Provides a selectable logarithm approximation backend.
pub trait LogApproximation {
    /// Parameters used by this logarithm backend.
    const LOG_APPROX: LogApproxParams;

    /// Approximates the natural logarithm in binary64.
    #[inline]
    fn ln_f64(value: f64) -> f64 {
        crate::ops::log::ln_with_params(value, Self::LOG_APPROX)
    }

    /// Approximates the base-2 logarithm in binary64.
    #[inline]
    fn log2_f64(value: f64) -> f64 {
        crate::ops::log::log2_with_params(value, Self::LOG_APPROX)
    }

    /// Approximates the base-10 logarithm in binary64.
    #[inline]
    fn log10_f64(value: f64) -> f64 {
        crate::ops::log::log10_with_params(value, Self::LOG_APPROX)
    }

    /// Approximates `ln(1 + value)` in binary64.
    #[inline]
    fn ln_1p_f64(value: f64) -> f64 {
        crate::ops::log::ln_1p_with_params(value, Self::LOG_APPROX)
    }

    /// Approximates the logarithm of `value` in `base` in binary64.
    #[inline]
    fn log_f64(value: f64, base: f64) -> f64 {
        crate::ops::log::log_with_params(value, base, Self::LOG_APPROX)
    }

    /// Approximates the natural logarithm in binary32.
    #[inline]
    fn ln_f32(value: f32) -> f32 {
        log32::ln(value, Self::LOG_APPROX)
    }

    /// Approximates the base-2 logarithm in binary32.
    #[inline]
    fn log2_f32(value: f32) -> f32 {
        log32::log2(value, Self::LOG_APPROX)
    }

    /// Approximates the base-10 logarithm in binary32.
    #[inline]
    fn log10_f32(value: f32) -> f32 {
        log32::log10(value, Self::LOG_APPROX)
    }

    /// Approximates `ln(1 + value)` in binary32.
    #[inline]
    fn ln_1p_f32(value: f32) -> f32 {
        log32::ln_1p(value, Self::LOG_APPROX)
    }

    /// Approximates the logarithm of `value` in `base` in binary32.
    #[inline]
    fn log_f32(value: f32, base: f32) -> f32 {
        log32::log(value, base, Self::LOG_APPROX)
    }
    /// Approximates ln in f16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn ln_f16(value: f16) -> f16 {
        f16::from_f32(Self::ln_f32(value.to_f32()))
    }
    /// Approximates log2 in f16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn log2_f16(value: f16) -> f16 {
        f16::from_f32(Self::log2_f32(value.to_f32()))
    }
    /// Approximates log10 in f16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn log10_f16(value: f16) -> f16 {
        f16::from_f32(Self::log10_f32(value.to_f32()))
    }
    /// Approximates ln_1p in f16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn ln_1p_f16(value: f16) -> f16 {
        f16::from_f32(Self::ln_1p_f32(value.to_f32()))
    }
    /// Approximates an arbitrary-base logarithm in f16.
    #[cfg(feature = "half")]
    #[inline]
    fn log_f16(value: f16, base: f16) -> f16 {
        f16::from_f32(Self::log_f32(value.to_f32(), base.to_f32()))
    }
    /// Approximates ln in bf16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn ln_bf16(value: bf16) -> bf16 {
        bf16::from_f32(Self::ln_f32(value.to_f32()))
    }
    /// Approximates log2 in bf16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn log2_bf16(value: bf16) -> bf16 {
        bf16::from_f32(Self::log2_f32(value.to_f32()))
    }
    /// Approximates log10 in bf16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn log10_bf16(value: bf16) -> bf16 {
        bf16::from_f32(Self::log10_f32(value.to_f32()))
    }
    /// Approximates ln_1p in bf16 via the binary32 backend.
    #[cfg(feature = "half")]
    #[inline]
    fn ln_1p_bf16(value: bf16) -> bf16 {
        bf16::from_f32(Self::ln_1p_f32(value.to_f32()))
    }
    /// Approximates an arbitrary-base logarithm in bf16.
    #[cfg(feature = "half")]
    #[inline]
    fn log_bf16(value: bf16, base: bf16) -> bf16 {
        bf16::from_f32(Self::log_f32(value.to_f32(), base.to_f32()))
    }
}

define_approximation_api!();

/// Polynomial coefficients for fast exponential evaluation after range reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpApproxParams {
    /// Coefficients of `expm1(r) = r * P(r)`, in ascending powers, on |r| <= ln(2)/2.
    pub coefficients: [f64; 9],
    /// Number of coefficients evaluated, in 1..=9.
    pub terms: usize,
}
/// Degree-nine Taylor approximation on the reduced interval.
pub const EXP_APPROX_PRECISE: ExpApproxParams = ExpApproxParams {
    coefficients: [
        1.0,
        0.5,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
    ],
    terms: 9,
};
/// Degree-five polynomial for a lower evaluation cost.
pub const EXP_APPROX_COMPACT: ExpApproxParams = ExpApproxParams {
    terms: 5,
    ..EXP_APPROX_PRECISE
};

/// Generates reduced-argument exponential evaluation and power-of-two rescaling.
macro_rules! exp_kernel {
    ($module:ident,$ty:ty,$scale:path) => {
        mod $module {
            use super::ExpApproxParams;
            #[inline(always)]
            fn expm1_poly(r: $ty, p: ExpApproxParams) -> $ty {
                r * p.coefficients[..p.terms.clamp(1, 9)]
                    .iter()
                    .rev()
                    .fold(0.0 as $ty, |acc, c| *c as $ty + r * acc)
            }
            #[inline(always)]
            pub(super) fn exp2(x: $ty, p: ExpApproxParams) -> $ty {
                if x.is_nan() {
                    return x;
                }
                if x >= <$ty>::MAX_EXP as $ty {
                    return <$ty>::INFINITY;
                }
                if x <= (<$ty>::MIN_EXP - <$ty>::MANTISSA_DIGITS as i32 - 1) as $ty {
                    return 0.0;
                }
                let n = (if x >= 0.0 { x + 0.5 } else { x - 0.5 }) as i32;
                let r = (x - n as $ty) * core::f64::consts::LN_2 as $ty;
                $scale(1.0 + expm1_poly(r, p), n)
            }
            #[inline(always)]
            pub(super) fn exp(x: $ty, p: ExpApproxParams) -> $ty {
                if x.is_nan() {
                    return x;
                }
                if x > 709.782712893384 as $ty {
                    return <$ty>::INFINITY;
                }
                if x < -745.1332191019412 as $ty {
                    return 0.0;
                }
                let scaled = x * core::f64::consts::LOG2_E as $ty;
                let n = (if scaled >= 0.0 {
                    scaled + 0.5
                } else {
                    scaled - 0.5
                }) as i32;
                let hi = (if core::mem::size_of::<$ty>() == 4 {
                    0.693145751953125f64
                } else {
                    6.931471803691238e-1f64
                }) as $ty;
                let lo = (core::f64::consts::LN_2 - hi as f64) as $ty;
                let r = (x - n as $ty * hi) - n as $ty * lo;
                $scale(1.0 + expm1_poly(r, p), n)
            }
            #[inline(always)]
            pub(super) fn expm1(x: $ty, p: ExpApproxParams) -> $ty {
                if x.abs() <= core::f64::consts::LN_2 as $ty * 0.5 {
                    expm1_poly(x, p)
                } else {
                    exp(x, p) - 1.0
                }
            }
        }
    };
}
// Binary32 scaling stays in binary32: no software binary64 arithmetic is
// required on embedded targets without double-precision hardware.
#[inline(always)]
/// Scales a binary32 exponential result by an integral power of two.
fn scale_exp_f32(value: f32, exponent: i32) -> f32 {
    if exponent > 127 {
        return if exponent > 128 {
            f32::INFINITY
        } else {
            (value * f32::from_bits(254u32 << 23)) * 2.0
        };
    }
    if exponent >= -126 {
        return value * f32::from_bits(((exponent + 127) as u32) << 23);
    }
    if exponent >= -150 {
        return (value * f32::MIN_POSITIVE) * f32::from_bits(((exponent + 253) as u32) << 23);
    }
    0.0
}
exp_kernel!(exp_approx_f32, f32, super::scale_exp_f32);
exp_kernel!(exp_approx_f64, f64, crate::ops::exp::scale_pow2);

/// Explicit fast exponential backend. See APPROXIMATIONS.md for measured errors.
pub trait ExpApproximation {
    /// Polynomial and evaluation length used by this backend.
    const EXP_APPROX: ExpApproxParams;
    /// Approximates e^x using binary64 arithmetic and split-ln(2) range reduction.
    #[inline]
    fn exp_f64(x: f64) -> f64 {
        exp_approx_f64::exp(x, Self::EXP_APPROX)
    }
    /// Approximates 2^x using binary64 arithmetic.
    #[inline]
    fn exp2_f64(x: f64) -> f64 {
        exp_approx_f64::exp2(x, Self::EXP_APPROX)
    }
    /// Approximates e^x-1 without cancellation near zero; preserves signed zero.
    #[inline]
    fn exp_m1_f64(x: f64) -> f64 {
        exp_approx_f64::expm1(x, Self::EXP_APPROX)
    }
    /// Approximates e^x using binary32 polynomial arithmetic.
    #[inline]
    fn exp_f32(x: f32) -> f32 {
        exp_approx_f32::exp(x, Self::EXP_APPROX)
    }
    /// Approximates 2^x using binary32 polynomial arithmetic.
    #[inline]
    fn exp2_f32(x: f32) -> f32 {
        exp_approx_f32::exp2(x, Self::EXP_APPROX)
    }
    /// Approximates e^x-1 using binary32 arithmetic, without cancellation near zero.
    #[inline]
    fn exp_m1_f32(x: f32) -> f32 {
        exp_approx_f32::expm1(x, Self::EXP_APPROX)
    }
    /// Approximates exp in f16 using the binary32 kernel.
    #[cfg(feature = "half")]
    #[inline]
    fn exp_f16(x: f16) -> f16 {
        f16::from_f32(Self::exp_f32(x.to_f32()))
    }
    /// Approximates exp2 in f16 using the binary32 kernel.
    #[cfg(feature = "half")]
    #[inline]
    fn exp2_f16(x: f16) -> f16 {
        f16::from_f32(Self::exp2_f32(x.to_f32()))
    }
    /// Approximates exp_m1 in f16 using the binary32 kernel.
    #[cfg(feature = "half")]
    #[inline]
    fn exp_m1_f16(x: f16) -> f16 {
        f16::from_f32(Self::exp_m1_f32(x.to_f32()))
    }
    /// Approximates exp in bf16 using the binary32 kernel.
    #[cfg(feature = "half")]
    #[inline]
    fn exp_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::exp_f32(x.to_f32()))
    }
    /// Approximates exp2 in bf16 using the binary32 kernel.
    #[cfg(feature = "half")]
    #[inline]
    fn exp2_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::exp2_f32(x.to_f32()))
    }
    /// Approximates exp_m1 in bf16 using the binary32 kernel.
    #[cfg(feature = "half")]
    #[inline]
    fn exp_m1_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::exp_m1_f32(x.to_f32()))
    }
}
impl ExpApproximation for PreciseApprox {
    const EXP_APPROX: ExpApproxParams = EXP_APPROX_PRECISE;
}
impl ExpApproximation for CompactApprox {
    const EXP_APPROX: ExpApproxParams = EXP_APPROX_COMPACT;
}

mod log32;

/// Iteration budget for bit-seeded reciprocal square root and cube root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootApproxParams {
    /// Reciprocal square root Newton steps, clamped to 1..=5.
    /// Cube root uses one additional refinement.
    pub iterations: u8,
}
/// Three reciprocal-square-root Newton steps.
pub const ROOT_APPROX_PRECISE: RootApproxParams = RootApproxParams { iterations: 3 };
/// One reciprocal-square-root Newton step.
pub const ROOT_APPROX_COMPACT: RootApproxParams = RootApproxParams { iterations: 1 };
mod roots;
/// Fast roots with explicit iteration budgets and defined special-value behavior.
pub trait RootApproximation {
    /// Refinement budget.
    const ROOT_APPROX: RootApproxParams;
    /// Approximates sqrt in f32; see APPROXIMATIONS.md for error measurements.
    #[inline]
    fn sqrt_f32(x: f32) -> f32 {
        roots::f32_kernel::sqrt(x, Self::ROOT_APPROX)
    }
    /// Approximates rsqrt in f32; see APPROXIMATIONS.md for error measurements.
    #[inline]
    fn rsqrt_f32(x: f32) -> f32 {
        roots::f32_kernel::rsqrt(x, Self::ROOT_APPROX)
    }
    /// Approximates cbrt in f32; see APPROXIMATIONS.md for error measurements.
    #[inline]
    fn cbrt_f32(x: f32) -> f32 {
        roots::f32_kernel::cbrt(x, Self::ROOT_APPROX)
    }
    /// Approximates the Euclidean norm, scaling to avoid intermediate overflow.
    #[inline]
    fn hypot_f32(x: f32, y: f32) -> f32 {
        roots::f32_kernel::hypot(x, y, Self::ROOT_APPROX)
    }
    /// Approximates sqrt in f64; see APPROXIMATIONS.md for error measurements.
    #[inline]
    fn sqrt_f64(x: f64) -> f64 {
        roots::f64_kernel::sqrt(x, Self::ROOT_APPROX)
    }
    /// Approximates rsqrt in f64; see APPROXIMATIONS.md for error measurements.
    #[inline]
    fn rsqrt_f64(x: f64) -> f64 {
        roots::f64_kernel::rsqrt(x, Self::ROOT_APPROX)
    }
    /// Approximates cbrt in f64; see APPROXIMATIONS.md for error measurements.
    #[inline]
    fn cbrt_f64(x: f64) -> f64 {
        roots::f64_kernel::cbrt(x, Self::ROOT_APPROX)
    }
    /// Approximates the Euclidean norm, scaling to avoid intermediate overflow.
    #[inline]
    fn hypot_f64(x: f64, y: f64) -> f64 {
        roots::f64_kernel::hypot(x, y, Self::ROOT_APPROX)
    }
    /// Approximates sqrt via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn sqrt_f16(x: f16) -> f16 {
        f16::from_f32(Self::sqrt_f32(x.to_f32()))
    }
    /// Approximates rsqrt via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn rsqrt_f16(x: f16) -> f16 {
        f16::from_f32(Self::rsqrt_f32(x.to_f32()))
    }
    /// Approximates cbrt via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn cbrt_f16(x: f16) -> f16 {
        f16::from_f32(Self::cbrt_f32(x.to_f32()))
    }
    /// Approximates hypot via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn hypot_f16(x: f16, y: f16) -> f16 {
        f16::from_f32(Self::hypot_f32(x.to_f32(), y.to_f32()))
    }
    /// Approximates sqrt via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn sqrt_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::sqrt_f32(x.to_f32()))
    }
    /// Approximates rsqrt via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn rsqrt_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::rsqrt_f32(x.to_f32()))
    }
    /// Approximates cbrt via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn cbrt_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::cbrt_f32(x.to_f32()))
    }
    /// Approximates hypot via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn hypot_bf16(x: bf16, y: bf16) -> bf16 {
        bf16::from_f32(Self::hypot_f32(x.to_f32(), y.to_f32()))
    }
}
impl RootApproximation for PreciseApprox {
    const ROOT_APPROX: RootApproxParams = ROOT_APPROX_PRECISE;
}
impl RootApproximation for CompactApprox {
    const ROOT_APPROX: RootApproxParams = ROOT_APPROX_COMPACT;
}

/// Inverse trigonometry composed from selectable atan2 and root approximations.
/// Absolute angular error is measured in radians; domain violations return NaN.
pub trait InverseTrigApproximation: Atan2Approximation + RootApproximation {
    /// Approximates atan over the real line, preserving signed zero.
    #[inline]
    fn atan_f32(x: f32) -> f32 {
        Self::atan2_f32(x, 1.0)
    }
    /// Approximates asin on [-1,1]; returns NaN outside the domain.
    #[inline]
    fn asin_f32(x: f32) -> f32 {
        if x.abs() > 1.0 {
            return f32::NAN;
        }
        Self::atan2_f32(x, Self::sqrt_f32((1.0 - x) * (1.0 + x)))
    }
    /// Approximates acos on [-1,1]; returns NaN outside the domain.
    #[inline]
    fn acos_f32(x: f32) -> f32 {
        if x.abs() > 1.0 {
            return f32::NAN;
        }
        Self::atan2_f32(Self::sqrt_f32((1.0 - x) * (1.0 + x)), x)
    }
    /// Approximates atan over the real line, preserving signed zero.
    #[inline]
    fn atan_f64(x: f64) -> f64 {
        Self::atan2_f64(x, 1.0)
    }
    /// Approximates asin on [-1,1]; returns NaN outside the domain.
    #[inline]
    fn asin_f64(x: f64) -> f64 {
        if x.abs() > 1.0 {
            return f64::NAN;
        }
        Self::atan2_f64(x, Self::sqrt_f64((1.0 - x) * (1.0 + x)))
    }
    /// Approximates acos on [-1,1]; returns NaN outside the domain.
    #[inline]
    fn acos_f64(x: f64) -> f64 {
        if x.abs() > 1.0 {
            return f64::NAN;
        }
        Self::atan2_f64(Self::sqrt_f64((1.0 - x) * (1.0 + x)), x)
    }
    /// Approximates atan via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn atan_f16(x: f16) -> f16 {
        f16::from_f32(Self::atan_f32(x.to_f32()))
    }
    /// Approximates asin via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn asin_f16(x: f16) -> f16 {
        f16::from_f32(Self::asin_f32(x.to_f32()))
    }
    /// Approximates acos via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn acos_f16(x: f16) -> f16 {
        f16::from_f32(Self::acos_f32(x.to_f32()))
    }
    /// Approximates atan via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn atan_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::atan_f32(x.to_f32()))
    }
    /// Approximates asin via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn asin_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::asin_f32(x.to_f32()))
    }
    /// Approximates acos via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn acos_bf16(x: bf16) -> bf16 {
        bf16::from_f32(Self::acos_f32(x.to_f32()))
    }
}
impl InverseTrigApproximation for PreciseApprox {}
impl InverseTrigApproximation for CompactApprox {}

mod power;
/// Real powers composed from the selected logarithm and exponential backends.
/// Relative error grows with the exponent and proximity to range boundaries.
pub trait PowerApproximation: LogApproximation + ExpApproximation {
    /// Approximates x^y, preserving zero/infinity signs for odd integer exponents.
    /// Negative finite bases with noninteger exponents return NaN.
    #[inline]
    fn pow_f32(x: f32, y: f32) -> f32 {
        power::pow_f32(x, y, Self::ln_f32, Self::exp_f32)
    }
    /// Approximates x^y, preserving zero/infinity signs for odd integer exponents.
    /// Negative finite bases with noninteger exponents return NaN.
    #[inline]
    fn pow_f64(x: f64, y: f64) -> f64 {
        power::pow_f64(x, y, Self::ln_f64, Self::exp_f64)
    }
    /// Approximates x^y via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn pow_f16(x: f16, y: f16) -> f16 {
        f16::from_f32(Self::pow_f32(x.to_f32(), y.to_f32()))
    }
    /// Approximates x^y via binary32.
    #[cfg(feature = "half")]
    #[inline]
    fn pow_bf16(x: bf16, y: bf16) -> bf16 {
        bf16::from_f32(Self::pow_f32(x.to_f32(), y.to_f32()))
    }
}
impl PowerApproximation for PreciseApprox {}
impl PowerApproximation for CompactApprox {}
