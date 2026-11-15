//! Fused floating-point multiply-add and wrapping integer multiply-add.

/// Fused multiply-add: `self * a + b`.
///
/// For floats the result is computed with a single rounding (true FMA).
/// For integers the operation wraps on overflow.
pub trait MulAdd<A = Self, B = Self> {
    /// Result type of the multiply-add operation.
    type Output;

    /// Computes `self * a + b` according to the implementation's overflow and rounding behavior.
    fn mul_add(self, a: A, b: B) -> Self::Output;
}

/// Integers: `self * a + b` with wrapping semantics.
macro_rules! impl_mul_add_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl MulAdd for $t {
                type Output = Self;

                #[inline]
                fn mul_add(self, a: Self, b: Self) -> Self::Output {
                    self.wrapping_mul(a).wrapping_add(b)
                }
            }
        )*
    };
}

/// Floats: `impl_mul_add_float!(f32 => fma_f32, f64 => fma_f64)`.
macro_rules! impl_mul_add_float {
    ($($t:ty => $fma:ident),* $(,)?) => {
        $(
            impl MulAdd for $t {
                type Output = Self;

                #[inline]
                fn mul_add(self, a: Self, b: Self) -> Self::Output {
                    #[cfg(feature = "std")]
                    {
                        <$t>::mul_add(self, a, b)
                    }
                    #[cfg(not(feature = "std"))]
                    {
                        $fma(self, a, b)
                    }
                }
            }
        )*
    };
}

impl_mul_add_int!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
impl_mul_add_float!(f32 => fma_f32, f64 => fma_f64);

// ---------------------------------------------------------------------------
// f32
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
#[inline]
#[cfg(not(feature = "std"))]
fn fma_f32(x: f32, y: f32, z: f32) -> f32 {
    use core::arch::x86_64::{_mm_cvtss_f32, _mm_fmadd_ss, _mm_set_ss};
    // SAFETY: the `fma` target feature is enabled at compile time.
    #[allow(unused_unsafe)]
    unsafe {
        _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(x), _mm_set_ss(y), _mm_set_ss(z)))
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
#[inline]
#[cfg(not(feature = "std"))]
/// Computes a software binary32 fused multiply-add with one final rounding.
fn fma_f32(x: f32, y: f32, z: f32) -> f32 {
    fma_f32_soft(x, y, z)
}

/// Software `f32` fma.
///
/// The product of two `f32` is exact in `f64` (24 + 24 <= 53 bits) and cannot
/// overflow or underflow there. Adding `z` in `f64` may round, and rounding
/// that result again to `f32` could double-round. To avoid it, the `f64` sum is
/// rounded *to odd* (using the exact TwoSum error), which keeps enough
/// information for the final round-to-nearest-even to be correct.
#[inline]
#[cfg(not(feature = "std"))]
pub(crate) fn fma_f32_soft(x: f32, y: f32, z: f32) -> f32 {
    let p = x as f64 * y as f64; // exact
    let c = z as f64;
    let mut s = p + c;

    if !s.is_finite() {
        // Inf/NaN inputs (an exact finite sum cannot overflow f64 here).
        return s as f32;
    }

    // Exact rounding error of `p + c` (Knuth TwoSum).
    let bb = s - p;
    let err = (p - (s - bb)) + (c - bb);

    if err != 0.0 {
        let bits = s.to_bits();
        if bits & 1 == 0 {
            // Make the last bit odd, moving towards the true value.
            let magnitude_up = (err > 0.0) == (s > 0.0);
            s = f64::from_bits(if magnitude_up { bits + 1 } else { bits - 1 });
        }
    }

    s as f32 // round to nearest even
}

// ---------------------------------------------------------------------------
// f64
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
#[inline]
#[cfg(not(feature = "std"))]
fn fma_f64(x: f64, y: f64, z: f64) -> f64 {
    use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
    // SAFETY: the `fma` target feature is enabled at compile time.
    #[allow(unused_unsafe)]
    unsafe {
        _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(x), _mm_set_sd(y), _mm_set_sd(z)))
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "fma")))]
#[inline]
#[cfg(not(feature = "std"))]
/// Computes a software binary64 fused multiply-add using exact product decomposition.
fn fma_f64(x: f64, y: f64, z: f64) -> f64 {
    fma_f64_soft(x, y, z)
}

#[cfg(not(feature = "std"))]
/// Binary64 sign-bit mask used by the software fused multiply-add implementation.
const F64_SIGN: u64 = 1 << 63;
#[cfg(not(feature = "std"))]
/// Stored binary64 fraction mask used for exact product decomposition.
const F64_FRAC: u64 = (1 << 52) - 1;

/// Splits a non-zero finite `f64` into `(negative, mant, exp)` with
/// `|v| = mant * 2^exp` and `mant` an integer of at most 53 bits.
#[inline]
#[cfg(not(feature = "std"))]
fn decompose(v: f64) -> (bool, u64, i32) {
    let bits = v.to_bits();
    let biased = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & F64_FRAC;
    let neg = bits & F64_SIGN != 0;
    if biased == 0 {
        (neg, frac, -1074)
    } else {
        (neg, frac | (1 << 52), biased - 1075)
    }
}

/// Software `f64` fma using exact 128-bit integer arithmetic.
///
/// Both `x*y` (<= 106 bits) and `z` (<= 53 bits) are normalised so their top
/// bit sits at bit 126 of a `u128`. The smaller one is aligned to the larger
/// with a sticky flag for shifted-out bits, the two are added or subtracted
/// exactly, and the result is rounded once (nearest-even, with subnormals).
#[cfg(not(feature = "std"))]
pub(crate) fn fma_f64_soft(x: f64, y: f64, z: f64) -> f64 {
    // Non-finite factors: ordinary arithmetic gives the right NaN/Inf result.
    if !x.is_finite() || !y.is_finite() {
        return x * y + z;
    }
    // Finite factors but non-finite addend: the exact product is finite, so
    // the result is `z` (plain `x * y` could overflow to the opposite Inf).
    if !z.is_finite() {
        return z;
    }
    // Exactly zero product: the sum is `z` (with IEEE signed-zero rules).
    if x == 0.0 || y == 0.0 {
        return x * y + z;
    }
    // Zero addend, non-zero product: the exact value is the product, so one
    // rounding is all there is. Do not add `z`: an underflowed `-0` plus `+0`
    // would wrongly flip to `+0`.
    if z == 0.0 {
        return x * y;
    }

    let (sx, mx, ex) = decompose(x);
    let (sy, my, ey) = decompose(y);
    let (sz, mz, ez) = decompose(z);

    // Normalise product and addend to have their MSB at bit 126.
    let mut mp = mx as u128 * my as u128;
    let sp = sx ^ sy;
    let mut ep = ex + ey;
    let k = mp.leading_zeros() - 1;
    mp <<= k;
    ep -= k as i32;

    let mut mc = mz as u128;
    let mut ec = ez;
    let k = mc.leading_zeros() - 1;
    mc <<= k;
    ec -= k as i32;

    // Order by magnitude: (big_m, big_e, big_s) >= (small_*).
    let product_is_big = ep > ec || (ep == ec && mp >= mc);
    let ((bm, be, bs), (sm, se, ss)) = if product_is_big {
        ((mp, ep, sp), (mc, ec, sz))
    } else {
        ((mc, ec, sz), (mp, ep, sp))
    };

    // Align the smaller operand, collecting a sticky flag.
    let d = (be - se) as u32;
    let (aligned, mut sticky) = if d == 0 {
        (sm, false)
    } else if d >= 128 {
        (0u128, true) // `sm` is non-zero
    } else {
        (sm >> d, sm & ((1u128 << d) - 1) != 0)
    };

    // Exact add / subtract.
    let neg = bs;
    let r = if bs == ss {
        bm + aligned // < 2^128, no overflow
    } else {
        // true = bm - (aligned + frac), frac in (0, 1) when sticky is set
        let r = bm - aligned - sticky as u128;
        if r == 0 && !sticky {
            return 0.0; // exact cancellation gives +0 in round-to-nearest
        }
        r
    };
    if r == 0 {
        // Only possible if sticky is set and everything else cancelled, which
        // cannot happen (shown by the alignment analysis), but stay safe.
        sticky = false;
        let _ = sticky;
        return 0.0;
    }

    // Round to f64. Value is (r + frac) * 2^be with frac in [0,1) iff sticky.
    let msb = 127 - r.leading_zeros() as i32;
    let top_exp = msb + be; // value lies in [2^top_exp, 2^(top_exp+1))
    let q = core::cmp::max(top_exp - 52, -1074); // exponent of result LSB
    let shift = q - be;

    let (mut m, round, st) = if shift <= 0 {
        // Exact (sticky is necessarily false here).
        ((r << ((-shift) as u32)) as u64, false, false)
    } else if shift >= 129 {
        (0u64, false, true)
    } else {
        let sh = shift as u32;
        let m = if sh >= 128 { 0u64 } else { (r >> sh) as u64 };
        let round = (r >> (sh - 1)) & 1 == 1;
        let low = r & ((1u128 << (sh - 1)) - 1);
        (m, round, low != 0 || sticky)
    };

    if round && (st || m & 1 == 1) {
        m += 1;
    }

    // `m` carries the implicit bit for normal results, so adding it to
    // (q + 1074) << 52 yields the biased exponent q + 1075. A carry into
    // bit 53 bumps the exponent, and subnormal -> normal works the same way.
    let bits = (((q + 1074) as u64) << 52) + m;
    let bits = if bits >= 0x7FF0_0000_0000_0000 {
        0x7FF0_0000_0000_0000 // overflow -> infinity
    } else {
        bits
    };

    f64::from_bits(bits | if neg { F64_SIGN } else { 0 })
}
