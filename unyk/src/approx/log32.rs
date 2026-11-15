//! Binary32 logarithm reduction and polynomial evaluation for approximation backends.

use crate::ops::log::LogApproxParams;
#[inline(always)]
/// Evaluates the reduced atanh series using binary32 arithmetic.
fn series(s: f32, p: LogApproxParams) -> f32 {
    let z = s * s;
    let terms = p.series_terms.clamp(1, p.atanh_coefficients.len());
    let polynomial = p.atanh_coefficients[..terms]
        .iter()
        .rev()
        .fold(0.0f32, |a, c| *c as f32 + z * a);
    2.0 * s * (1.0 + z * polynomial)
}
#[inline(always)]
/// Extracts the exponent and computes the logarithm of a normalized positive significand.
fn parts(x: f32, p: LogApproxParams) -> (f32, f32) {
    let bits = x.to_bits();
    let field = (bits >> 23) & 255;
    let fraction = bits & 0x7fffff;
    let (mut exponent, fraction) = if field == 0 {
        let high = 31 - fraction.leading_zeros();
        (high as i32 - 149, (fraction << (23 - high)) & 0x7fffff)
    } else {
        (field as i32 - 127, fraction)
    };
    let mut m = f32::from_bits((127 << 23) | fraction);
    if m >= core::f32::consts::SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    (exponent as f32, series((m - 1.0) / (m + 1.0), p))
}
#[inline(always)]
/// Evaluates the binary32 natural logarithm with split range-reduction constants.
pub(super) fn ln(x: f32, p: LogApproxParams) -> f32 {
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x < 0.0 {
        return f32::NAN;
    }
    if !x.is_finite() {
        return x;
    }
    let (n, m) = parts(x, p);
    // Coarse high part keeps n*hi exact. The parameter split is folded at compile time.
    let hi = f32::from_bits((p.ln_2_parts[0] as f32).to_bits() & !255);
    let lo = ((p.ln_2_parts[0] - hi as f64) + p.ln_2_parts[1]) as f32;
    n * hi + (m + n * lo)
}
#[inline(always)]
/// Evaluates the binary32 base-two logarithm with selected parameters.
pub(super) fn log2(x: f32, p: LogApproxParams) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return ln(x, p);
    }
    let (n, m) = parts(x, p);
    n + m * (p.inv_ln_2_parts[0] as f32 + p.inv_ln_2_parts[1] as f32)
}
#[inline(always)]
/// Evaluates the binary32 base-ten logarithm with selected parameters.
pub(super) fn log10(x: f32, p: LogApproxParams) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return ln(x, p);
    }
    let (n, m) = parts(x, p);
    let hi = f32::from_bits((p.log10_2_parts[0] as f32).to_bits() & !255);
    let lo = ((p.log10_2_parts[0] - hi as f64) + p.log10_2_parts[1]) as f32;
    n * hi + (m * p.inv_ln_10 as f32 + n * lo)
}
#[inline(always)]
/// Evaluates the binary32 logarithm of one plus the input with cancellation correction.
pub(super) fn ln_1p(x: f32, p: LogApproxParams) -> f32 {
    if x == 0.0 || x.abs() < 0.5 * f32::EPSILON {
        return x;
    }
    if x == -1.0 {
        return f32::NEG_INFINITY;
    }
    if x < -1.0 {
        return f32::NAN;
    }
    if !x.is_finite() {
        return x;
    }
    if (-0.5..=0.5).contains(&x) {
        return series(x / (2.0 + x), p);
    }
    let u = 1.0 + x;
    let correction = if x > 0.0 {
        1.0 - (u - x)
    } else {
        x - (u - 1.0)
    };
    ln(u, p) + correction / u
}
#[inline(always)]
/// Evaluates a binary32 logarithm in a supplied base.
pub(super) fn log(x: f32, base: f32, p: LogApproxParams) -> f32 {
    if base <= 0.0 || base == 1.0 {
        return f32::NAN;
    }
    ln(x, p) / ln(base, p)
}
