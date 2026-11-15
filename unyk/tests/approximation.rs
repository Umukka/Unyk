//! Accuracy budgets and special values for the selectable approximation backends.
use unyk::approx::{
    ActivationApproximation, Atan2Approximation, CompactApprox, ExpApproximation, LogApproximation,
    PreciseApprox, RootApproximation, SinCosApproximation,
};
#[test]
fn precise_trig_and_log_stay_within_their_intended_accuracy_range() {
    for i in -200..=200 {
        let x = i as f64 / 10.0;
        let (s, c) = PreciseApprox::sin_cos_f64(x);
        assert!((s - libm::sin(x)).abs() < 1e-8);
        assert!((c - libm::cos(x)).abs() < 1e-8);
        let positive = libm::exp(x / 4.0);
        assert!((PreciseApprox::ln_f64(positive) - libm::log(positive)).abs() < 1e-9);
        let angle = PreciseApprox::atan2_f64(x, 1.0);
        assert!((angle - libm::atan2(x, 1.0)).abs() < 0.002);
    }
}
#[test]
fn compact_backends_are_bounded_and_preserve_special_values() {
    for i in -100..=100 {
        let x = i as f64 / 10.0;
        assert!((CompactApprox::sin_f64(x) - libm::sin(x)).abs() < 0.005);
        assert!((-1.0..=1.0).contains(&CompactApprox::tanh_f64(x)));
        assert!((0.0..=1.0).contains(&CompactApprox::sigmoid_f64(x)));
        assert!((PreciseApprox::exp_f64(x) - libm::exp(x)).abs() < 1e-8 * libm::exp(x).max(1.0));
    }
    assert_eq!(PreciseApprox::ln_f64(0.0), f64::NEG_INFINITY);
    assert!(PreciseApprox::ln_f64(-1.0).is_nan());
    assert!(CompactApprox::sin_f64(f64::INFINITY).is_nan());
    assert_eq!(CompactApprox::sqrt_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(PreciseApprox::tanh_f64(f64::INFINITY), 1.0);
}
