//! Bare-metal wrappers for assembly inspection or a target cycle-counter harness.
#![no_std]
use unyk::approx::{
    CompactApprox as C, ExpApproximation, LogApproximation, PowerApproximation, PreciseApprox as P,
    RootApproximation,
};
/// Emits named no_std entry points for target assembly inspection and cycle timing.
macro_rules! unary {
    ($name:ident,$backend:ty,$method:ident) => {
        #[doc = concat!("Assembly inspection entry point for `", stringify!($method), "`.")]
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(x: f32) -> f32 {
            <$backend>::$method(x)
        }
    };
}
unary!(precise_ln_f32, P, ln_f32);
unary!(compact_ln_f32, C, ln_f32);
unary!(precise_exp_f32, P, exp_f32);
unary!(compact_exp_f32, C, exp_f32);
unary!(precise_rsqrt_f32, P, rsqrt_f32);
unary!(compact_rsqrt_f32, C, rsqrt_f32);
/// Exposes compact binary32 exponentiation for target assembly inspection.
#[unsafe(no_mangle)]
pub extern "C" fn compact_pow_f32(x: f32, y: f32) -> f32 {
    C::pow_f32(x, y)
}
