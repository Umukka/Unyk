//! Scalar kernels compared against a separately compiled libm reference.
use unyk::ops::{
    exp::{Exp, Exp2, ExpM1},
    hyperbolic::{Acosh, Asinh, Atanh, Cosh, Sinh, Tanh},
    log::{Ln, Ln1p, Log2, Log10},
    mul_add::MulAdd,
    pow::Pow,
    root::{Cbrt, Hypot},
    special::{Erf, Erfc, Gamma},
    sqrt::Sqrt,
    trig::{Atan2, Cos, Sin, SinCos},
};
fn near(actual: f64, expected: f64, tolerance: f64) {
    if expected.is_infinite() {
        assert_eq!(actual, expected);
        return;
    }
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual={actual:e}, reference={expected:e}"
    );
}
#[test]
fn exp_and_log_kernels_cover_reduced_intervals_and_cancellation() {
    for i in -128..=128 {
        let x = i as f64 / 8.0;
        near(Exp::exp(x), libm::exp(x), 2e-13);
        near(Exp2::exp2(x), libm::exp2(x), 2e-13);
        near(ExpM1::exp_m1(x), libm::expm1(x), 2e-13);
        let positive = libm::exp(x);
        near(Ln::ln(positive), libm::log(positive), 2e-13);
        near(Log2::log2(positive), libm::log2(positive), 2e-13);
        near(Log10::log10(positive), libm::log10(positive), 2e-13);
    }
    for x in [-1e-16, -1e-12, 1e-16, 1e-12] {
        near(ExpM1::exp_m1(x), libm::expm1(x), x.abs() * 1e-14);
        near(Ln1p::ln_1p(x), libm::log1p(x), x.abs() * 1e-14);
    }
    assert_eq!(Ln::ln(0.0f64), f64::NEG_INFINITY);
    assert!(Ln::ln(-1.0f64).is_nan());
}
#[test]
fn trig_reduction_and_paired_evaluation_cover_quadrants_and_large_arguments() {
    for x in [
        -1e100,
        -1e20,
        -100.0,
        -core::f64::consts::PI,
        -0.0,
        0.0,
        1e-20,
        1.0,
        100.0,
        1e20,
        1e100,
    ] {
        near(Sin::sin(x), libm::sin(x), 3e-14);
        near(Cos::cos(x), libm::cos(x), 3e-14);
        let (s, c) = SinCos::sin_cos(x);
        near(s, libm::sin(x), 3e-14);
        near(c, libm::cos(x), 3e-14);
    }
    for y in [-2.0f64, -0.0, 0.0, 2.0] {
        for x in [-2.0f64, -0.0, 0.0, 2.0] {
            assert_eq!(Atan2::atan2(y, x).to_bits(), libm::atan2(y, x).to_bits());
        }
    }
    assert!(Sin::sin(f64::INFINITY).is_nan());
}
#[test]
fn roots_hypot_and_powers_handle_subnormal_and_extreme_inputs() {
    for x in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-200,
        0.25,
        2.0,
        1e200,
        f64::MAX,
    ] {
        assert_eq!(Sqrt::sqrt(x).to_bits(), libm::sqrt(x).to_bits());
        near(Cbrt::cbrt(x), libm::cbrt(x), 3e-14);
        near(Hypot::hypot(x, x), libm::hypot(x, x), 3e-14);
    }
    assert_eq!(Sqrt::sqrt(-0.0f64).to_bits(), (-0.0f64).to_bits());
    assert!(Sqrt::sqrt(-1.0f64).is_nan());
    assert_eq!(Hypot::hypot(f64::NAN, f64::INFINITY), f64::INFINITY);
    assert_eq!(Pow::pow(-2.0f64, 3i32), -8.0);
    near(Pow::pow(4.0f64, 0.5f64), 2.0, 2e-14);
}
#[test]
fn fused_multiply_add_has_only_one_rounding() {
    for (x, y, z) in [
        (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
        (f64::MAX, 2.0, -f64::MAX),
        (f64::MIN_POSITIVE, 0.5, -f64::from_bits(1)),
        (1e200, 1e-200, -1.0),
        (-0.0, 1.0, -0.0),
    ] {
        assert_eq!(
            MulAdd::mul_add(x, y, z).to_bits(),
            libm::fma(x, y, z).to_bits(),
            "{x:e} * {y:e} + {z:e}"
        );
    }
    for (x, y, z) in [
        (1.0f32 + f32::EPSILON, 1.0 - f32::EPSILON, -1.0),
        (f32::MAX, 2.0, -f32::MAX),
        (f32::MIN_POSITIVE, 0.5, -f32::from_bits(1)),
    ] {
        assert_eq!(
            MulAdd::mul_add(x, y, z).to_bits(),
            libm::fmaf(x, y, z).to_bits()
        );
    }
}
#[test]
fn hyperbolic_and_special_functions_agree_with_references() {
    for x in [-10.0f64, -1.0, -1e-10, 0.0, 1e-10, 1.0, 10.0] {
        near(Sinh::sinh(x), libm::sinh(x), 3e-13);
        near(Cosh::cosh(x), libm::cosh(x), 3e-13);
        near(Tanh::tanh(x), libm::tanh(x), 3e-13);
        near(Asinh::asinh(x), libm::asinh(x), 3e-13);
        near(Erf::erf(x), libm::erf(x), 3e-13);
        near(Erfc::erfc(x), libm::erfc(x), 3e-13);
    }
    for x in [1.0f64, 1.001, 2.0, 1000.0] {
        near(Acosh::acosh(x), libm::acosh(x), 3e-13);
    }
    for x in [-0.99f64, -0.1, 0.0, 0.1, 0.99] {
        near(Atanh::atanh(x), libm::atanh(x), 3e-13);
    }
    for x in [-3.5f64, -0.5, 0.5, 1.0, 2.5, 10.0] {
        near(Gamma::gamma(x), libm::tgamma(x), 3e-13);
    }
}
