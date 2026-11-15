//! Principal branches, extreme finite components, and scalar capability composition.
use unyk::{
    num::{Complex, Complex32, Complex64, Float},
    ops::{
        abs::Abs,
        exp::Exp,
        log::{Ln, Ln1p},
        pow::Pow,
        sqrt::Sqrt,
        trig::{Atan2, SinCos},
    },
};
fn close(actual: f64, expected: f64, relative: f64, absolute: f64) {
    assert!(
        (actual - expected).abs() <= absolute + relative * expected.abs(),
        "actual={actual:e}, expected={expected:e}"
    );
}

#[test]
fn square_roots_recover_cartesian_values_and_principal_signs() {
    for z in [
        Complex64::new(3.0, 4.0),
        Complex64::new(3.0, -4.0),
        Complex64::new(-3.0, 4.0),
        Complex64::new(-3.0, -4.0),
        Complex64::new(0.0, 2.0),
    ] {
        let root = z.sqrt();
        let square = root * root;
        assert!(root.re >= 0.0);
        assert_eq!(root.im.is_sign_negative(), z.im.is_sign_negative());
        close(square.re, z.re, 2e-14, 2e-14);
        close(square.im, z.im, 2e-14, 2e-14);
    }
    let root = Complex64::new(3.0, 4.0).sqrt();
    close(root.re, 2.0, 2e-15, 0.0);
    close(root.im, 1.0, 2e-15, 0.0);
}
#[test]
fn square_roots_retain_subnormal_inputs_and_large_finite_components() {
    for scale in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-200,
        1.0,
        1e200,
        f64::MAX,
    ] {
        for sign in [-1.0, 1.0] {
            let root = Complex64::new(sign * scale, scale).sqrt();
            assert!(root.is_finite());
            // Compare after scaling, so the test itself neither overflows a
            // squared root nor rounds a tiny source product to zero.
            let normalized = root / libm::sqrt(scale);
            let square = normalized * normalized;
            close(square.re, sign, 4e-14, 0.0);
            close(square.im, 1.0, 4e-14, 0.0);
        }
    }
}
#[test]
fn square_root_branch_cut_and_zero_signs_are_explicit() {
    for imaginary in [0.0f64, -0.0] {
        let root = Complex64::new(-4.0, imaginary).sqrt();
        assert_eq!(root.re.to_bits(), 0.0f64.to_bits());
        assert_eq!(
            root.im,
            if imaginary.is_sign_negative() {
                -2.0
            } else {
                2.0
            }
        );
        let root = Complex64::new(4.0, imaginary).sqrt();
        assert_eq!(root.re, 2.0);
        assert_eq!(root.im.to_bits(), imaginary.to_bits());
        for real in [0.0, -0.0] {
            let root = Complex64::new(real, imaginary).sqrt();
            assert_eq!(root.re.to_bits(), 0.0f64.to_bits());
            assert_eq!(root.im.to_bits(), imaginary.to_bits());
        }
    }
}
#[test]
fn square_root_prioritizes_infinite_components_over_nan_magnitudes() {
    for imaginary in [f64::INFINITY, f64::NEG_INFINITY] {
        let root = Complex64::new(f64::NAN, imaginary).sqrt();
        assert_eq!(root.re, f64::INFINITY);
        assert_eq!(root.im, imaginary);
    }
    for imaginary in [1.0f64, -1.0, 0.0, -0.0] {
        let positive = Complex64::new(f64::INFINITY, imaginary).sqrt();
        assert_eq!(positive.re, f64::INFINITY);
        assert_eq!(positive.im, 0.0);
        assert_eq!(positive.im.is_sign_negative(), imaginary.is_sign_negative());
        let negative = Complex64::new(f64::NEG_INFINITY, imaginary).sqrt();
        assert_eq!(negative.re.to_bits(), 0.0f64.to_bits());
        assert!(negative.im.is_infinite());
        assert_eq!(negative.im.is_sign_negative(), imaginary.is_sign_negative());
    }
    let root = Complex64::new(f64::INFINITY, f64::NAN).sqrt();
    assert_eq!(root.re, f64::INFINITY);
    assert!(root.im.is_nan());
    let root = Complex64::new(f64::NEG_INFINITY, f64::NAN).sqrt();
    assert!(root.re.is_nan());
    assert!(root.im.is_infinite());
    let root = Complex64::new(f64::NAN, 1.0).sqrt();
    assert!(root.re.is_nan() && root.im.is_nan());
}
#[test]
fn exp_and_ln_round_trip_away_from_branch_boundaries() {
    for real in [-20.0f64, -1.0, -1e-12, 0.0, 1.0, 20.0] {
        for imaginary in [-3.0f64, -0.1, 0.1, 3.0] {
            let z = Complex64::new(real, imaginary);
            let e = z.exp();
            close(e.re, libm::exp(real) * libm::cos(imaginary), 3e-13, 1e-300);
            close(e.im, libm::exp(real) * libm::sin(imaginary), 3e-13, 1e-300);
            let recovered = e.ln();
            close(recovered.re, real, 3e-12, 3e-14);
            close(recovered.im, imaginary, 3e-13, 3e-14);
        }
    }
}
#[test]
fn exp_preserves_small_finite_components_despite_real_overflow() {
    for (real, imaginary) in [
        (710.0, 1e-308),
        (1000.0, 1e-300),
        (1450.0, f64::from_bits(1)),
    ] {
        let value = Complex64::new(real, imaginary).exp();
        assert_eq!(value.re, f64::INFINITY);
        assert!(value.im.is_finite() && value.im > 0.0);
        // sin(y) is indistinguishable from y at these magnitudes. A logarithmic
        // reference avoids overflowing exp(real) in the expected calculation.
        let expected = libm::exp(real + libm::log(imaginary));
        close(value.im, expected, 4e-12, 0.0);
    }
}
#[test]
fn exp_handles_signed_zero_and_nonfinite_arguments() {
    for real in [1000.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for imaginary in [0.0f64, -0.0] {
            let result = Complex64::new(real, imaginary).exp();
            assert_eq!(result.im.to_bits(), imaginary.to_bits());
            if real.is_nan() {
                assert!(result.re.is_nan());
            }
        }
    }
    let negative = Complex64::new(f64::NEG_INFINITY, -1.0).exp();
    assert_eq!(negative.re.to_bits(), 0.0f64.to_bits());
    assert_eq!(negative.im.to_bits(), (-0.0f64).to_bits());
    assert_eq!(
        Complex64::new(f64::NEG_INFINITY, f64::INFINITY).exp(),
        Complex64::ZERO
    );
    let infinite = Complex64::new(f64::INFINITY, f64::NAN).exp();
    assert_eq!(infinite.re, f64::INFINITY);
    assert!(infinite.im.is_nan());
    let invalid = Complex64::new(1.0, f64::INFINITY).exp();
    assert!(invalid.re.is_nan() && invalid.im.is_nan());
}
#[test]
fn logarithm_avoids_magnitude_overflow_and_underflow() {
    for scale in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-200,
        1.0,
        1e200,
        f64::MAX,
    ] {
        let value = Complex64::new(scale, scale).ln();
        assert!(value.is_finite());
        close(
            value.re,
            libm::log(scale) + 0.5 * libm::log(2.0),
            3e-14,
            3e-14,
        );
        close(value.im, core::f64::consts::FRAC_PI_4, 3e-14, 0.0);
    }
    let tiny = Complex64::new(1.0, 1e-8).ln();
    close(tiny.re, 0.5 * libm::log1p(1e-16), 1e-14, 0.0);
}
#[test]
fn logarithm_respects_signed_branch_cuts_and_special_values() {
    for imaginary in [0.0f64, -0.0] {
        let negative = Complex64::new(-1.0, imaginary).ln();
        assert_eq!(negative.re, 0.0);
        assert_eq!(
            negative.im,
            if imaginary.is_sign_negative() {
                -core::f64::consts::PI
            } else {
                core::f64::consts::PI
            }
        );
        for real in [0.0f64, -0.0] {
            let zero = Complex64::new(real, imaginary).ln();
            assert_eq!(zero.re, f64::NEG_INFINITY);
            assert_eq!(zero.im.to_bits(), libm::atan2(imaginary, real).to_bits());
        }
    }
    let mixed = Complex64::new(f64::INFINITY, f64::NAN).ln();
    assert_eq!(mixed.re, f64::INFINITY);
    assert!(mixed.im.is_nan());
    let invalid = Complex64::new(f64::NAN, 1.0).ln();
    assert!(invalid.re.is_nan() && invalid.im.is_nan());
}
#[test]
fn signed_powers_support_minimum_exponent_and_invert_before_squaring() {
    let z = Complex64::new(2.0, 1.0);
    for exponent in 0..=12 {
        let mut repeated = Complex64::ONE;
        for _ in 0..exponent {
            repeated *= z;
        }
        let actual = z.powi(exponent);
        close(actual.re, repeated.re, 1e-14, 1e-14);
        close(actual.im, repeated.im, 1e-14, 1e-14);
        if exponent > 0 {
            let expected = repeated.reciprocal();
            let actual = z.powi(-exponent);
            close(actual.re, expected.re, 1e-13, 1e-30);
            close(actual.im, expected.im, 1e-13, 1e-30);
        }
    }
    assert_eq!(Complex64::I.powi(i32::MIN), Complex64::ONE);
    assert_eq!(Complex64::I.powi(-1), -Complex64::I);
    assert_eq!(Complex64::ZERO.powi(0), Complex64::ONE);
    close(Complex64::from_real(1e200).powi(-1).re, 1e-200, 1e-14, 0.0);
    let exceptional = Complex64::new(f64::INFINITY, -0.0).powi(1);
    assert_eq!(exceptional.re, f64::INFINITY);
    assert_eq!(exceptional.im.to_bits(), (-0.0f64).to_bits());
}
#[test]
fn operation_traits_use_only_their_documented_scalar_capabilities() {
    fn root<T: Float + Abs + Sqrt<Output = T>>(z: Complex<T>) -> Complex<T> {
        Sqrt::sqrt(z)
    }
    fn exponential<T: Float + Exp<Output = T> + SinCos<Output = T>>(z: Complex<T>) -> Complex<T> {
        Exp::exp(z)
    }
    fn logarithm<T: Float + Abs + Ln<Output = T> + Ln1p<Output = T> + Atan2<Output = T>>(
        z: Complex<T>,
    ) -> Complex<T> {
        Ln::ln(z)
    }
    let root = root(Complex32::new(3.0, 4.0));
    assert!((root.re - 2.0).abs() < 2e-6);
    assert!((root.im - 1.0).abs() < 2e-6);
    assert_eq!(exponential(Complex32::ZERO), Complex32::ONE);
    assert_eq!(logarithm(Complex32::ONE), Complex32::ZERO);
    assert_eq!(Pow::pow(Complex32::I, -1i32), -Complex32::I);
}
#[cfg(feature = "half")]
#[test]
fn half_formats_support_complex_transcendentals() {
    macro_rules! check {
        ($ty:ty) => {{
            let z = Complex::<$ty>::new(<$ty>::from_f32(3.0), <$ty>::from_f32(4.0));
            let root = z.sqrt();
            assert!((root.re.to_f32() - 2.0).abs() < 0.03);
            assert!((root.im.to_f32() - 1.0).abs() < 0.03);
            assert_eq!(Complex::<$ty>::ONE.ln(), Complex::ZERO);
            assert_eq!(Complex::<$ty>::ZERO.exp(), Complex::ONE);
            assert_eq!(Complex::<$ty>::I.powi(-1), -Complex::I);
            let large = Complex::<$ty>::new(<$ty>::MAX, <$ty>::MAX);
            assert!(large.sqrt().is_finite());
            assert!(large.ln().is_finite());
        }};
    }
    check!(unyk::num::f16);
    check!(unyk::num::bf16);
}
