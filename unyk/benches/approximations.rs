//! Criterion comparisons of native, reference, precise, and compact scalar operations.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::{hint::black_box, time::Duration};
use unyk::approx::{
    ActivationApproximation, Atan2Approximation, CompactApprox as C, ExpApproximation,
    InverseTrigApproximation, LogApproximation, PowerApproximation, PreciseApprox as P,
    RootApproximation, SinCosApproximation,
};
use unyk::ops::exp::Exp;
use unyk::ops::exp::Exp2;
use unyk::ops::exp::ExpM1;
use unyk::ops::hyperbolic::Tanh;
use unyk::ops::log::Ln;
use unyk::ops::pow::Pow;
use unyk::ops::root::Cbrt;
use unyk::ops::sqrt::Sqrt;
use unyk::ops::trig::Asin;
use unyk::ops::trig::Atan2;
use unyk::ops::trig::Cos;
use unyk::ops::trig::Sin;
use unyk::ops::trig::SinCos;
/// Registers identical input batches for timing native, reference, and approximation backends.
fn benchmarks(c: &mut Criterion) {
    /// Builds one unary-operation benchmark group over a fixed input interval.
    macro_rules! unary {
        ($name:expr,$ty:ty,$lo:expr,$hi:expr,$native:expr,$libm:expr,$precise:expr,$compact:expr,$standard:expr) => {{
            let inputs: [$ty; 256] =
                std::array::from_fn(|i| $lo + ($hi - $lo) * (i as $ty) / 255.0);
            let mut group = c.benchmark_group($name);
            group.throughput(Throughput::Elements(256));
            group
                .nresamples(10_000)
                .sample_size(20)
                .warm_up_time(Duration::from_millis(100))
                .measurement_time(Duration::from_millis(250));
            /// Runs one backend over the precomputed inputs with optimizer barriers.
            macro_rules! run {
                ($label:expr,$f:expr) => {
                    group.bench_function($label, |b| {
                        b.iter(|| {
                            for &x in black_box(&inputs) {
                                black_box(($f)(black_box(x)));
                            }
                        })
                    });
                };
            }
            run!("native", $native);
            run!("unyk", $standard);
            run!("libm", $libm);
            run!("precise", $precise);
            run!("compact", $compact);
            group.finish();
        }};
    }
    unary!(
        "sin/f64",
        f64,
        -100.0,
        100.0,
        f64::sin,
        libm::sin,
        P::sin_f64,
        C::sin_f64,
        Sin::sin
    );
    unary!(
        "sin/f32",
        f32,
        -100.0,
        100.0,
        f32::sin,
        libm::sinf,
        P::sin_f32,
        C::sin_f32,
        Sin::sin
    );
    unary!(
        "cos/f64",
        f64,
        -100.0,
        100.0,
        f64::cos,
        libm::cos,
        P::cos_f64,
        C::cos_f64,
        Cos::cos
    );
    unary!(
        "sin_cos/f64",
        f64,
        -100.0,
        100.0,
        f64::sin_cos,
        libm::sincos,
        P::sin_cos_f64,
        C::sin_cos_f64,
        SinCos::sin_cos
    );
    unary!(
        "tanh/f64",
        f64,
        -8.0,
        8.0,
        f64::tanh,
        libm::tanh,
        P::tanh_f64,
        C::tanh_f64,
        Tanh::tanh
    );
    unary!(
        "atan2/f64",
        f64,
        -10.0,
        10.0,
        |x: f64| x.atan2(1.0),
        |x| libm::atan2(x, 1.0),
        |x| P::atan2_f64(x, 1.0),
        |x| C::atan2_f64(x, 1.0),
        |x: f64| Atan2::atan2(x, 1.0)
    );
    unary!(
        "ln/f64",
        f64,
        0.01,
        100.0,
        f64::ln,
        libm::log,
        P::ln_f64,
        C::ln_f64,
        Ln::ln
    );
    unary!(
        "ln/f32",
        f32,
        0.01,
        100.0,
        f32::ln,
        libm::logf,
        P::ln_f32,
        C::ln_f32,
        Ln::ln
    );
    unary!(
        "exp/f64",
        f64,
        -10.0,
        10.0,
        f64::exp,
        libm::exp,
        P::exp_f64,
        C::exp_f64,
        Exp::exp
    );
    unary!(
        "exp/f32",
        f32,
        -10.0,
        10.0,
        f32::exp,
        libm::expf,
        P::exp_f32,
        C::exp_f32,
        Exp::exp
    );
    unary!(
        "exp2/f64",
        f64,
        -10.0,
        10.0,
        f64::exp2,
        libm::exp2,
        P::exp2_f64,
        C::exp2_f64,
        Exp2::exp2
    );
    unary!(
        "exp_m1/f64",
        f64,
        -0.3,
        0.3,
        f64::exp_m1,
        libm::expm1,
        P::exp_m1_f64,
        C::exp_m1_f64,
        ExpM1::exp_m1
    );
    unary!(
        "sqrt/f32",
        f32,
        0.001,
        100.0,
        f32::sqrt,
        libm::sqrtf,
        P::sqrt_f32,
        C::sqrt_f32,
        Sqrt::sqrt
    );
    unary!(
        "cbrt/f32",
        f32,
        -100.0,
        100.0,
        f32::cbrt,
        libm::cbrtf,
        P::cbrt_f32,
        C::cbrt_f32,
        Cbrt::cbrt
    );
    unary!(
        "asin/f32",
        f32,
        -1.0,
        1.0,
        f32::asin,
        libm::asinf,
        P::asin_f32,
        C::asin_f32,
        Asin::asin
    );
    unary!(
        "pow/f32",
        f32,
        0.1,
        10.0,
        |x: f32| x.powf(2.5),
        |x| libm::powf(x, 2.5),
        |x| P::pow_f32(x, 2.5),
        |x| C::pow_f32(x, 2.5),
        |x| Pow::pow(x, 2.5f32)
    );
}
criterion_group!(benches, benchmarks);
criterion_main!(benches);
