//! Run with --release; this reports numerical error, not execution time.
use unyk::approx::{
    ActivationApproximation, Atan2Approximation, CompactApprox, ExpApproximation,
    InverseTrigApproximation, LogApproximation, PowerApproximation, PreciseApprox,
    RootApproximation, SinCosApproximation,
};
/// Emits maximum absolute and relative errors over a uniformly sampled interval.
fn report(
    backend: &str,
    ty: &str,
    name: &str,
    lo: f64,
    hi: f64,
    round: fn(f64) -> f64,
    approx: impl Fn(f64) -> f64,
    reference: impl Fn(f64) -> f64,
) {
    let (mut absolute, mut relative) = (0.0f64, 0.0f64);
    for i in 0..=20000 {
        let x = round(lo + (hi - lo) * i as f64 / 20000.0);
        let expected = reference(x);
        let actual = approx(x);
        assert!(actual.is_finite(), "{backend}/{ty}/{name}({x}) = {actual}");
        let error = (actual - expected).abs();
        absolute = absolute.max(error);
        if expected != 0.0 {
            relative = relative.max(error / expected.abs());
        }
    }
    println!("{backend},{ty},{name},{lo},{hi},20001,{absolute:.8e},{relative:.8e}");
}
/// Reports all supported approximation families for one selected backend.
fn backend<
    A: SinCosApproximation
        + ActivationApproximation
        + Atan2Approximation
        + LogApproximation
        + ExpApproximation
        + RootApproximation
        + InverseTrigApproximation
        + PowerApproximation,
>(
    name: &str,
) {
    /// Reports matching binary64 and binary32 kernels against one reference function.
    macro_rules! row {
        ($label:expr,$method:ident,$method32:ident,$reference:expr,$lo:expr,$hi:expr) => {
            report(name, "f64", $label, $lo, $hi, |x| x, A::$method, $reference);
            report(
                name,
                "f32",
                $label,
                $lo,
                $hi,
                |x| x as f32 as f64,
                |x| A::$method32(x as f32) as f64,
                $reference,
            );
        };
    }
    for bound in [core::f64::consts::PI, 100.0, 10000.0, 1e6, 1e12] {
        row!("sin", sin_f64, sin_f32, libm::sin, -bound, bound);
        row!("cos", cos_f64, cos_f32, libm::cos, -bound, bound);
    }
    row!("atan2_y_x1", atan1, atan1f, libm::atan, -10.0, 10.0);
    row!("tanh", tanh_f64, tanh_f32, libm::tanh, -8.0, 8.0);
    row!(
        "sigmoid",
        sigmoid_f64,
        sigmoid_f32,
        |x: f64| 1.0 / (1.0 + libm::exp(-x)),
        -16.0,
        16.0
    );
    row!("ln", ln_f64, ln_f32, libm::log, 0.001, 100.0);
    row!("log2", log2_f64, log2_f32, libm::log2, 0.001, 100.0);
    row!("log10", log10_f64, log10_f32, libm::log10, 0.001, 100.0);
    row!("ln_1p", ln_1p_f64, ln_1p_f32, libm::log1p, -0.9, 1.0);
    row!("exp", exp_f64, exp_f32, libm::exp, -80.0, 80.0);
    row!("exp2", exp2_f64, exp2_f32, libm::exp2, -120.0, 120.0);
    row!("exp_m1", exp_m1_f64, exp_m1_f32, libm::expm1, -0.3, 0.3);
    row!("sqrt", sqrt_f64, sqrt_f32, libm::sqrt, 0.001, 100.0);
    row!(
        "rsqrt",
        rsqrt_f64,
        rsqrt_f32,
        |x: f64| 1.0 / libm::sqrt(x),
        0.001,
        100.0
    );
    row!("cbrt", cbrt_f64, cbrt_f32, libm::cbrt, -100.0, 100.0);
    row!("atan", atan_f64, atan_f32, libm::atan, -10.0, 10.0);
    row!("asin", asin_f64, asin_f32, libm::asin, -1.0, 1.0);
    row!("acos", acos_f64, acos_f32, libm::acos, -1.0, 1.0);
    row!("tan", tan_f64, tan_f32, libm::tan, -1.4, 1.4);
    report(
        name,
        "f64",
        "pow_y2.5",
        0.1,
        10.0,
        |x| x,
        |x| A::pow_f64(x, 2.5),
        |x| libm::pow(x, 2.5),
    );
    report(
        name,
        "f32",
        "pow_y2.5",
        0.1,
        10.0,
        |x| x as f32 as f64,
        |x| A::pow_f32(x as f32, 2.5) as f64,
        |x| libm::pow(x, 2.5),
    );
    #[cfg(feature = "half")]
    {
        use unyk::num::{bf16, f16};
        report(
            name,
            "f16",
            "ln",
            0.01,
            10.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::ln_f16(f16::from_f64(x)).to_f64(),
            libm::log,
        );
        report(
            name,
            "bf16",
            "ln",
            0.01,
            10.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::ln_bf16(bf16::from_f64(x)).to_f64(),
            libm::log,
        );
        report(
            name,
            "f16",
            "exp",
            -8.0,
            8.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::exp_f16(f16::from_f64(x)).to_f64(),
            libm::exp,
        );
        report(
            name,
            "bf16",
            "exp",
            -8.0,
            8.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::exp_bf16(bf16::from_f64(x)).to_f64(),
            libm::exp,
        );
        report(
            name,
            "f16",
            "sin",
            -3.141592653589793,
            3.141592653589793,
            |x| f16::from_f64(x).to_f64(),
            |x| A::sin_f16(f16::from_f64(x)).to_f64(),
            libm::sin,
        );
        report(
            name,
            "f16",
            "cos",
            -3.141592653589793,
            3.141592653589793,
            |x| f16::from_f64(x).to_f64(),
            |x| A::cos_f16(f16::from_f64(x)).to_f64(),
            libm::cos,
        );
        report(
            name,
            "f16",
            "tanh",
            -8.0,
            8.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::tanh_f16(f16::from_f64(x)).to_f64(),
            libm::tanh,
        );
        report(
            name,
            "f16",
            "sigmoid",
            -8.0,
            8.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::sigmoid_f16(f16::from_f64(x)).to_f64(),
            |x: f64| 1.0 / (1.0 + libm::exp(-x)),
        );
        report(
            name,
            "f16",
            "log2",
            0.01,
            10.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::log2_f16(f16::from_f64(x)).to_f64(),
            libm::log2,
        );
        report(
            name,
            "f16",
            "log10",
            0.01,
            10.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::log10_f16(f16::from_f64(x)).to_f64(),
            libm::log10,
        );
        report(
            name,
            "f16",
            "ln_1p",
            -0.5,
            0.5,
            |x| f16::from_f64(x).to_f64(),
            |x| A::ln_1p_f16(f16::from_f64(x)).to_f64(),
            libm::log1p,
        );
        report(
            name,
            "f16",
            "exp2",
            -8.0,
            8.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::exp2_f16(f16::from_f64(x)).to_f64(),
            libm::exp2,
        );
        report(
            name,
            "f16",
            "exp_m1",
            -0.3,
            0.3,
            |x| f16::from_f64(x).to_f64(),
            |x| A::exp_m1_f16(f16::from_f64(x)).to_f64(),
            libm::expm1,
        );
        report(
            name,
            "f16",
            "atan2_y_x1",
            -10.0,
            10.0,
            |x| f16::from_f64(x).to_f64(),
            |x| A::atan2_f16(f16::from_f64(x), f16::ONE).to_f64(),
            libm::atan,
        );
        report(
            name,
            "bf16",
            "sin",
            -3.141592653589793,
            3.141592653589793,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::sin_bf16(bf16::from_f64(x)).to_f64(),
            libm::sin,
        );
        report(
            name,
            "bf16",
            "cos",
            -3.141592653589793,
            3.141592653589793,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::cos_bf16(bf16::from_f64(x)).to_f64(),
            libm::cos,
        );
        report(
            name,
            "bf16",
            "tanh",
            -8.0,
            8.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::tanh_bf16(bf16::from_f64(x)).to_f64(),
            libm::tanh,
        );
        report(
            name,
            "bf16",
            "sigmoid",
            -8.0,
            8.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::sigmoid_bf16(bf16::from_f64(x)).to_f64(),
            |x: f64| 1.0 / (1.0 + libm::exp(-x)),
        );
        report(
            name,
            "bf16",
            "log2",
            0.01,
            10.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::log2_bf16(bf16::from_f64(x)).to_f64(),
            libm::log2,
        );
        report(
            name,
            "bf16",
            "log10",
            0.01,
            10.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::log10_bf16(bf16::from_f64(x)).to_f64(),
            libm::log10,
        );
        report(
            name,
            "bf16",
            "ln_1p",
            -0.5,
            0.5,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::ln_1p_bf16(bf16::from_f64(x)).to_f64(),
            libm::log1p,
        );
        report(
            name,
            "bf16",
            "exp2",
            -8.0,
            8.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::exp2_bf16(bf16::from_f64(x)).to_f64(),
            libm::exp2,
        );
        report(
            name,
            "bf16",
            "exp_m1",
            -0.3,
            0.3,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::exp_m1_bf16(bf16::from_f64(x)).to_f64(),
            libm::expm1,
        );
        report(
            name,
            "bf16",
            "atan2_y_x1",
            -10.0,
            10.0,
            |x| bf16::from_f64(x).to_f64(),
            |x| A::atan2_bf16(bf16::from_f64(x), bf16::ONE).to_f64(),
            libm::atan,
        );
    }
}
// Adapt the binary atan2 API for the report's unary input grid.
trait ReportBackend: Atan2Approximation {
    fn atan1(x: f64) -> f64 {
        Self::atan2_f64(x, 1.0)
    }
    fn atan1f(x: f32) -> f32 {
        Self::atan2_f32(x, 1.0)
    }
}
impl<T: Atan2Approximation> ReportBackend for T {}
/// Prints CSV accuracy measurements for the precise and compact backends.
fn main() {
    println!("backend,type,operation,min,max,samples,max_absolute_error,max_relative_error");
    backend::<PreciseApprox>("precise");
    backend::<CompactApprox>("compact");
}
