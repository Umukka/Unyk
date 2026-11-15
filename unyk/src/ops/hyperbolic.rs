//! Hyperbolic functions and their inverses.

#[cfg(not(feature = "std"))]
use crate::ops::{
    exp::{Exp, ExpM1},
    log::{Ln, Ln1p},
    sqrt::sqrtf64,
};

/// The hyperbolic sine operation.
pub trait Sinh {
    /// Result type of the operation.
    type Output;
    /// Returns the hyperbolic sine of this value, preserving signed zero and infinity.
    fn sinh(self) -> Self::Output;
}

/// The hyperbolic cosine operation.
pub trait Cosh {
    /// Result type of the operation.
    type Output;
    /// Returns the hyperbolic cosine of this value.
    fn cosh(self) -> Self::Output;
}

/// The hyperbolic tangent operation.
pub trait Tanh {
    /// Result type of the operation.
    type Output;
    /// Returns the hyperbolic tangent of this value.
    /// Preserves signed zero and returns ±1 for the corresponding infinity.
    fn tanh(self) -> Self::Output;
}

/// The inverse hyperbolic sine operation.
pub trait Asinh {
    /// Result type of the operation.
    type Output;
    /// Returns the inverse hyperbolic sine of this value, preserving signed zero and infinity.
    fn asinh(self) -> Self::Output;
}

/// The inverse hyperbolic cosine operation.
pub trait Acosh {
    /// Result type of the operation.
    type Output;
    /// Returns the inverse hyperbolic cosine of this value.
    /// Returns NaN below one, zero at one, and positive infinity at positive infinity.
    fn acosh(self) -> Self::Output;
}

/// The inverse hyperbolic tangent operation.
pub trait Atanh {
    /// Result type of the operation.
    type Output;
    /// Returns the inverse hyperbolic tangent of this value.
    /// Preserves signed zero, returns signed infinity at ±1, and NaN outside [-1, 1].
    fn atanh(self) -> Self::Output;
}

// All local kernels evaluate in binary64; binary32 inputs are widened exactly.
#[cfg(not(feature = "std"))]
#[inline]
/// Evaluates exp(a)/2 with exponent splitting to delay overflow.
fn half_exp(a: f64) -> f64 {
    if a < 709.0 {
        0.5 * Exp::exp(a)
    } else {
        // exp(a) can overflow even though exp(a)/2 is representable.
        let half = Exp::exp(0.5 * a);
        (0.5 * half) * half
    }
}

#[cfg(not(feature = "std"))]
/// Computes no_std binary64 hyperbolic sine using exponential range partitions.
fn sinh_f64(x: f64) -> f64 {
    let a = x.abs();
    if a < 3.725290298461914e-9 || !x.is_finite() {
        return x;
    }
    let result = if a < 1.0 {
        let t = ExpM1::exp_m1(a);
        0.5 * (t + t / (1.0 + t))
    } else if a < 22.0 {
        let e = Exp::exp(a);
        0.5 * (e - 1.0 / e)
    } else {
        half_exp(a)
    };
    result.copysign(x)
}

#[cfg(not(feature = "std"))]
#[inline]
/// Computes no_std binary64 hyperbolic cosine with overflow-aware exponential scaling.
fn cosh_f64(x: f64) -> f64 {
    let a = x.abs();
    if a < 0.5 {
        let t = ExpM1::exp_m1(a);
        1.0 + t * t / (2.0 * (1.0 + t))
    } else if a < 22.0 {
        let e = Exp::exp(a);
        0.5 * (e + 1.0 / e)
    } else {
        half_exp(a)
    }
}

#[cfg(not(feature = "std"))]
#[inline]
/// Computes no_std binary64 hyperbolic tangent, saturating large finite magnitudes.
fn tanh_f64(x: f64) -> f64 {
    let a = x.abs();
    if a < 3.725290298461914e-9 || x.is_nan() {
        return x;
    }
    if a > 20.0 {
        return 1.0f64.copysign(x);
    }
    let t = ExpM1::exp_m1(2.0 * a);
    (t / (t + 2.0)).copysign(x)
}

#[cfg(not(feature = "std"))]
/// Computes inverse hyperbolic sine using stable magnitude-dependent logarithm formulas.
fn asinh_f64(x: f64) -> f64 {
    let a = x.abs();
    if a < 3.725290298461914e-9 || !x.is_finite() {
        return x;
    }
    let result = if a > 268435456.0 {
        Ln::ln(a) + core::f64::consts::LN_2
    } else {
        Ln1p::ln_1p(a + a * a / (1.0 + sqrtf64(1.0 + a * a)))
    };
    result.copysign(x)
}

#[cfg(not(feature = "std"))]
#[inline]
/// Computes inverse hyperbolic cosine while avoiding cancellation near one.
fn acosh_f64(x: f64) -> f64 {
    if x < 1.0 {
        return f64::NAN;
    }
    if x > 268435456.0 {
        return Ln::ln(x) + core::f64::consts::LN_2;
    }
    let t = x - 1.0;
    Ln1p::ln_1p(t + sqrtf64(t * (x + 1.0)))
}

#[cfg(not(feature = "std"))]
/// Computes inverse hyperbolic tangent with its real-domain boundary handling.
fn atanh_f64(x: f64) -> f64 {
    let a = x.abs();
    if a > 1.0 {
        return f64::NAN;
    }
    if a == 1.0 {
        return f64::INFINITY.copysign(x);
    }
    if a < 3.725290298461914e-9 {
        return x;
    }
    let argument = if a < 0.5 {
        2.0 * a + 2.0 * a * a / (1.0 - a)
    } else {
        2.0 * a / (1.0 - a)
    };
    (0.5 * Ln1p::ln_1p(argument)).copysign(x)
}

/// Connects scalar hyperbolic operations to native methods or reduced exponential formulas.
macro_rules! impl_hyperbolic {
    ($trait:ident, $method:ident, $kernel:ident) => {
        impl_hyperbolic!(@type f32, $trait, $method, $kernel);
        impl_hyperbolic!(@type f64, $trait, $method, $kernel);
    };
    (@type $ty:ty, $trait:ident, $method:ident, $kernel:ident) => {
        impl $trait for $ty {
            type Output = Self;
            #[inline]
            fn $method(self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::$method(self) }
                #[cfg(not(feature = "std"))]
                { $kernel(self as f64) as $ty }
            }
        }
    };
}
impl_hyperbolic!(Sinh, sinh, sinh_f64);
impl_hyperbolic!(Cosh, cosh, cosh_f64);
impl_hyperbolic!(Tanh, tanh, tanh_f64);
impl_hyperbolic!(Asinh, asinh, asinh_f64);
impl_hyperbolic!(Acosh, acosh, acosh_f64);
// Normalize the sign before the std call: some Rust versions implement
// atanh(x) directly with log1p(2x/(1-x)), which loses accuracy near -1.
/// Implements the inverse hyperbolic tangent with domain and special-value handling.
macro_rules! impl_atanh {
    ($($ty:ty),+ $(,)?) => {$(
        impl Atanh for $ty {
            type Output = Self;
            #[inline]
            fn atanh(self) -> Self {
                #[cfg(feature = "std")]
                { (self.abs() as f64).atanh().copysign(self as f64) as $ty }
                #[cfg(not(feature = "std"))]
                { atanh_f64(self as f64) as $ty }
            }
        }
    )+};
}
impl_atanh!(f32, f64);
