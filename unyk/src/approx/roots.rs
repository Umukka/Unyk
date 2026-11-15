//! Iterative root and hypotenuse kernels for configurable approximation backends.

use super::RootApproxParams;
/// Generates scalar root and hypotenuse approximation kernels from iteration parameters.
macro_rules! kernels {
    ($module:ident,$ty:ty,$bits:ty,$fraction:literal,$bias:literal,$magic:expr,$normalize:expr,$rsqrt_scale:expr,$cbrt_scale:expr) => {
        pub(super) mod $module {
            use super::RootApproxParams;
            #[inline(always)]
            pub(in super::super) fn rsqrt(mut x: $ty, p: RootApproxParams) -> $ty {
                if x == 0.0 {
                    return 1.0 / x;
                }
                if x < 0.0 {
                    return <$ty>::NAN;
                }
                if x.is_nan() {
                    return x;
                }
                if x.is_infinite() {
                    return 0.0;
                }
                let tiny = x < <$ty>::MIN_POSITIVE;
                if tiny {
                    x *= $normalize;
                }
                let mut y = <$ty>::from_bits(($magic as $bits) - (x.to_bits() >> 1));
                for _ in 0..p.iterations.clamp(1, 5) {
                    y *= 1.5 - (x * y) * (0.5 * y);
                }
                if tiny { y * $rsqrt_scale } else { y }
            }
            #[inline(always)]
            pub(in super::super) fn sqrt(x: $ty, p: RootApproxParams) -> $ty {
                if x == 0.0 || x == <$ty>::INFINITY {
                    return x;
                }
                x * rsqrt(x, p)
            }
            #[inline(always)]
            pub(in super::super) fn cbrt(x: $ty, p: RootApproxParams) -> $ty {
                if x == 0.0 || !x.is_finite() {
                    return x;
                }
                let mut a = x.abs();
                let tiny = a < <$ty>::MIN_POSITIVE;
                if tiny {
                    a *= $normalize;
                }
                let offset = ((($bias as $bits) << $fraction) * 2) / 3;
                let mut y = <$ty>::from_bits(a.to_bits() / 3 + offset);
                for _ in 0..(p.iterations.clamp(1, 5) + 1) {
                    y = (2.0 * y + a / (y * y)) / 3.0;
                }
                if tiny {
                    y /= $cbrt_scale;
                }
                y.copysign(x)
            }
            #[inline(always)]
            pub(in super::super) fn hypot(x: $ty, y: $ty, p: RootApproxParams) -> $ty {
                if x.is_infinite() || y.is_infinite() {
                    return <$ty>::INFINITY;
                }
                if x.is_nan() || y.is_nan() {
                    return <$ty>::NAN;
                }
                let scale = x.abs().max(y.abs());
                if scale == 0.0 {
                    return 0.0;
                }
                let a = x / scale;
                let b = y / scale;
                sqrt(a * a + b * b, p) * scale
            }
        }
    };
}
kernels!(
    f32_kernel,
    f32,
    u32,
    23,
    127,
    0x5f375a86u32,
    16777216.0,
    4096.0,
    256.0
);
kernels!(
    f64_kernel,
    f64,
    u64,
    52,
    1023,
    0x5fe6eb50c7b537a9u64,
    18014398509481984.0,
    134217728.0,
    262144.0
);
