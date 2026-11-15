//! Exact finite binary32/binary64 product accumulation for projection/reflection.
use crate::{
    num::{float::Float, int::ZeroableInt, wide::Wide},
    ops::{WrappingShl, WrappingSub, bits::BitCount, sign::Signed},
};

// Binary64 products span at most 4196 bits; 68 words also cover usize::BITS
// additional carry bits from every element of an addressable vector.
/// Accumulator word count covering binary64 products and carry from an addressable vector.
const WORDS: usize = 68;
/// Collects a float representation into a machine word. Callers use at most 64 bits.
fn bits_to_u64<B: ZeroableInt>(mut bits: B) -> u64
where
    B: WrappingSub<Output = B> + BitCount,
{
    let mut out = 0;
    while bits != B::ZERO {
        let i = bits.trailing_zeros();
        out |= 1u64 << i;
        bits = bits & bits.wrapping_sub(B::ONE);
    }
    out
}
/// Builds the destination representation from low-order bits; callers supply a fitting value.
fn bits_from_u64<B: ZeroableInt>(mut bits: u64) -> B
where
    B: WrappingShl<u32, Output = B>,
{
    let mut out = B::ZERO;
    while bits != 0 {
        let i = bits.trailing_zeros();
        out = out | B::ONE.wrapping_shl(i);
        bits &= bits - 1;
    }
    out
}
/// Returns `(negative, integer_significand, binary_exponent)` for a finite IEEE binary value.
fn unpack<T: Float>(x: T) -> (bool, u64, i32)
where
    T: Signed,
    T::Bits: WrappingSub<Output = T::Bits> + BitCount,
{
    let m = T::MANTISSA_BITS;
    let e = T::EXPONENT_BITS;
    let bias = (1i32 << (e - 1)) - 1;
    let bits = bits_to_u64(x.to_bits());
    let field = (bits >> m) & ((1u64 << e) - 1);
    let fraction = bits & ((1u64 << m) - 1);
    (
        x.sign(),
        if field == 0 {
            fraction
        } else {
            fraction | (1u64 << m)
        },
        if field == 0 {
            1 - bias - m as i32
        } else {
            field as i32 - bias - m as i32
        },
    )
}
// Two's-complement accumulation needs only one buffer. The supported product
// range plus all addressable vector elements fits strictly below its sign bit.
/// Adds or subtracts one shifted word, propagating carry through the signed accumulator.
fn accumulate_word(acc: &mut Wide<u64, WORDS>, mut index: usize, mut word: u64, negative: bool) {
    while word != 0 && index < WORDS {
        let (value, carry) = if negative {
            acc.0[index].overflowing_sub(word)
        } else {
            acc.0[index].overflowing_add(word)
        };
        acc.0[index] = value;
        word = carry as u64;
        index += 1;
    }
}
/// Adds a signed 128-bit product at a bit offset from the common minimum exponent.
fn accumulate(acc: &mut Wide<u64, WORDS>, value: u128, shift: usize, negative: bool) {
    let index = shift / 64;
    let offset = shift % 64;
    for i in 0..2 {
        let word = (value >> (64 * i)) as u64;
        accumulate_word(acc, index + i, word << offset, negative);
        if offset != 0 {
            accumulate_word(acc, index + i + 1, word >> (64 - offset), negative);
        }
    }
}
/// Accumulates finite products exactly and returns a rounded dot value and power-of-two scale.
/// The represented result is `dot * scale`; scaling preserves headroom for projection.
/// Inputs must be finite IEEE binary formats with at most 52 fraction and 11 exponent bits.
pub(crate) fn projection_dot<T: Float, const N: usize>(a: &[T; N], b: &[T; N]) -> (T, T)
where
    T::Bits: WrappingShl<u32, Output = T::Bits> + WrappingSub<Output = T::Bits> + BitCount,
    T: Signed,
{
    assert!(
        T::MANTISSA_BITS <= 52 && T::EXPONENT_BITS <= 11,
        "unsupported projection float format"
    );
    let m = T::MANTISSA_BITS;
    let bias = (1i32 << (T::EXPONENT_BITS - 1)) - 1;
    let base = 2 * (1 - bias - m as i32);
    let mut mag = Wide::<u64, WORDS>::ZERO;
    for i in 0..N {
        let (sa, ma, ea) = unpack(a[i]);
        let (sb, mb, eb) = unpack(b[i]);
        accumulate(
            &mut mag,
            (ma as u128) * (mb as u128),
            (ea + eb - base) as usize,
            sa != sb,
        );
    }
    let neg = mag.0[WORDS - 1] >> 63 != 0;
    if neg {
        for word in &mut mag.0 {
            *word = !*word;
        }
        accumulate_word(&mut mag, 0, 1, false);
    }
    if mag.is_zero() {
        return (T::ZERO, T::ONE);
    }
    let high = mag.bits() - 1;
    let actual_exp = high as i32 + base;
    // Leave one exponent bit of headroom for rounding; the scale is an exact
    // power of two. Unit direction components bound it by the vector length.
    let scale_exp = (actual_exp - (T::MAX_EXP - 1) + 1).max(0);
    let mut exponent = actual_exp - scale_exp;
    let min_exp = 1 - bias;
    let shift = if exponent < min_exp {
        (min_exp - m as i32 - base + scale_exp) as usize
    } else {
        high.saturating_sub(m)
    };
    let mut sig = 0u64;
    for i in 0..=m {
        if mag.bit(shift + i) {
            sig |= 1u64 << i;
        }
    }
    if shift > 0 && mag.bit(shift - 1) {
        let sticky = (0..shift - 1).any(|i| mag.bit(i));
        if sticky || sig & 1 != 0 {
            sig += 1;
        }
    }
    let raw = if exponent < min_exp {
        sig
    } else {
        if sig == (1u64 << (m + 1)) {
            sig >>= 1;
            exponent += 1;
        }
        (((exponent + bias) as u64) << m) | (sig & ((1u64 << m) - 1))
    };
    let sign = if neg {
        1u64 << (m + T::EXPONENT_BITS)
    } else {
        0
    };
    let dot = T::from_bits(bits_from_u64(raw | sign));
    let scale = T::from_bits(bits_from_u64(((scale_exp + bias) as u64) << m));
    (dot, scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancellation_retains_low_products_independently_of_order() {
        let a = [f64::MAX, 1.0, -f64::MAX];
        let b = [0.5; 3];
        assert_eq!(projection_dot(&a, &b), (0.5, 1.0));
        assert_eq!(projection_dot(&[a[0], a[2], a[1]], &b), (0.5, 1.0));
    }
    #[test]
    fn subnormal_products_accumulate_before_rounding() {
        let tiny = f64::from_bits(1);
        assert_eq!(projection_dot(&[tiny, tiny], &[0.5, 0.5]), (tiny, 1.0));
        assert_eq!(projection_dot(&[tiny], &[0.5]), (0.0, 1.0));
    }
    #[test]
    fn final_rounding_uses_ties_to_even() {
        assert_eq!(
            projection_dot(&[1.0, f64::EPSILON / 2.0], &[1.0, 1.0]),
            (1.0, 1.0)
        );
        assert_eq!(
            projection_dot(&[1.0 + f64::EPSILON, f64::EPSILON / 2.0], &[1.0, 1.0]),
            (1.0 + 2.0 * f64::EPSILON, 1.0)
        );
    }
    #[test]
    fn oversized_dot_is_returned_with_finite_headroom() {
        let (dot, scale) = projection_dot(
            &[f64::MAX, f64::MAX],
            &[core::f64::consts::FRAC_1_SQRT_2; 2],
        );
        assert!(dot.is_finite() && scale >= 2.0);
        assert!((dot / f64::MAX * scale - core::f64::consts::SQRT_2).abs() < 1e-15);
    }
}
