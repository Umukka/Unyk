//! Cube roots and scaled Euclidean norms.

#[cfg(not(feature = "std"))]
use crate::ops::{exp::scale_pow2, mul_add::MulAdd, sqrt::sqrtf64};

/// Cube-root capability, including negative real inputs.
pub trait Cbrt {
    /// Result of the cube-root operation.
    type Output;
    /// Returns the real cube root, preserving signed zero and infinity.
    fn cbrt(self) -> Self::Output;
}

/// Euclidean norm of two scalar values.
pub trait Hypot<Rhs = Self> {
    /// Result of the norm operation.
    type Output;
    /// Computes `sqrt(self² + other²)` without intermediate overflow or underflow.
    /// Infinity takes precedence over NaN.
    fn hypot(self, other: Rhs) -> Self::Output;
}

#[cfg(not(feature = "std"))]
/// Computes a real cube root using exponent reduction and Newton refinement.
fn cbrt_f64(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let mut a = x.abs();
    let mut adjustment = 0;
    if a < f64::MIN_POSITIVE {
        a *= 18014398509481984.0; // 2^54, exact normalization.
        adjustment = -54;
    }
    let bits = a.to_bits();
    let exponent = ((bits >> 52) as i32 - 1023) + adjustment;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let q = exponent.div_euclid(3);
    let remainder = exponent.rem_euclid(3);
    let reduced = mantissa * (1u32 << remainder) as f64;
    // The reduced argument is in [1, 8), keeping all refinement arithmetic normal.
    let mut root = 1.5;
    for _ in 0..8 {
        root = (2.0 * root + reduced / (root * root)) / 3.0;
    }
    // Compensate the rounded square when evaluating the final cubic residual.
    let square = root * root;
    let square_error = MulAdd::mul_add(root, root, -square);
    let residual = MulAdd::mul_add(-root, square, reduced) - root * square_error;
    root += residual / (3.0 * square);
    scale_pow2(root, q).copysign(x)
}

#[cfg(not(feature = "std"))]
/// Computes a scaled Euclidean norm, giving infinity precedence over NaN.
fn hypot_f64(x: f64, y: f64) -> f64 {
    let mut a = x.abs();
    let mut b = y.abs();
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    if a.is_nan() || b.is_nan() {
        return x + y;
    }
    if a < b {
        core::mem::swap(&mut a, &mut b);
    }
    if a == 0.0 {
        return 0.0;
    }
    let mut adjustment = 0;
    if a < f64::MIN_POSITIVE {
        a *= 18014398509481984.0;
        b *= 18014398509481984.0;
        adjustment = -54;
    }
    let exponent = (a.to_bits() >> 52) as i32 - 1023;
    a = scale_pow2(a, -exponent);
    b = scale_pow2(b, -exponent);
    let aa = a * a;
    let bb = b * b;
    let sum = aa + bb;
    let error = (aa - sum) + bb + MulAdd::mul_add(a, a, -aa) + MulAdd::mul_add(b, b, -bb);
    let root = sqrtf64(sum);
    let correction = (MulAdd::mul_add(-root, root, sum) + error) / (2.0 * root);
    scale_pow2(root + correction, exponent + adjustment)
}

/// Connects scalar root and hypotenuse capabilities to native methods or scaled kernels.
macro_rules! impl_roots {
    ($($ty:ty),+ $(,)?) => {$(
        impl Cbrt for $ty {
            type Output = Self;
            #[inline]
            fn cbrt(self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::cbrt(self) }
                #[cfg(not(feature = "std"))]
                { cbrt_f64(self as f64) as $ty }
            }
        }
        impl Hypot for $ty {
            type Output = Self;
            #[inline]
            fn hypot(self, other: Self) -> Self {
                #[cfg(feature = "std")]
                { <$ty>::hypot(self, other) }
                #[cfg(not(feature = "std"))]
                { hypot_f64(self as f64, other as f64) as $ty }
            }
        }
    )+};
}
impl_roots!(f32, f64);
