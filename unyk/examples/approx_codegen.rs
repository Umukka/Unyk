//! Emit assembly to inspect standalone versus joint polynomial evaluation.
use unyk::approx::{CompactApprox as C, PreciseApprox as P, SinCosApproximation};
/// Standalone precise sine symbol for generated-assembly inspection.
#[unsafe(no_mangle)]
pub extern "C" fn approx_precise_sin(x: f64) -> f64 {
    P::sin_f64(x)
}
/// Standalone compact sine symbol for generated-assembly inspection.
#[unsafe(no_mangle)]
pub extern "C" fn approx_compact_sin(x: f64) -> f64 {
    C::sin_f64(x)
}
/// Joint precise sine/cosine symbol exposing shared argument reduction.
#[unsafe(no_mangle)]
pub extern "C" fn approx_precise_sin_cos(x: f64, out: &mut [f64; 2]) {
    let (s, c) = P::sin_cos_f64(x);
    *out = [s, c];
}
/// Keeps the inspection symbols live by evaluating opaque sample inputs.
fn main() {
    let x = std::hint::black_box(0.5);
    let mut out = [0.0; 2];
    std::hint::black_box(approx_precise_sin(x));
    std::hint::black_box(approx_compact_sin(x));
    approx_precise_sin_cos(x, &mut out);
    std::hint::black_box(out);
}
