//! Exact magnitude conversion helpers shared by integer time representations.

use crate::{
    num::{int::ZeroableInt, wide::Wide as WideStorage},
    ops::{WrappingNeg, WrappingShl, WrappingShr},
};

/// Converts an integer to `(negative, magnitude)`; returns `None` for widths above 128 bits.
pub(crate) fn magnitude<T: ZeroableInt>(x: T) -> Option<(bool, u128)>
where
    T: WrappingNeg<Output = T> + WrappingShr<u32, Output = T>,
{
    if T::BITS > 128 {
        return None;
    }
    let negative = x < T::ZERO;
    let bits = if negative { x.wrapping_neg() } else { x };
    let mut value = 0u128;
    for i in 0..T::BITS {
        if bits.wrapping_shr(i) & T::ONE != T::ZERO {
            value |= 1u128 << i;
        }
    }
    Some((negative, value))
}
/// Reconstructs an integer from sign and magnitude, returning `None` if the value does not fit.
pub(crate) fn integer<T: ZeroableInt>(negative: bool, value: u128) -> Option<T>
where
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T>,
{
    if T::BITS > 128 {
        return None;
    }
    let signed = T::MIN < T::ZERO;
    let max = if signed {
        (1u128 << (T::BITS - 1)) - 1
    } else {
        u128::MAX >> (128 - T::BITS)
    };
    let limit = if signed && negative { max + 1 } else { max };
    if value > limit || (negative && !signed && value != 0) {
        return None;
    }
    let mut result = T::ZERO;
    for i in 0..T::BITS {
        if (value >> i) & 1 != 0 {
            result = result | T::ONE.wrapping_shl(i);
        }
    }
    Some(if negative {
        result.wrapping_neg()
    } else {
        result
    })
}
// Shared 256-bit storage retains the full product of u128 values.
/// Shared 256-bit intermediate for exact time magnitude arithmetic.
pub(crate) type Wide = WideStorage<u128, 2>;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_magnitudes_cover_the_full_i128_range() {
        for value in [i128::MIN, i128::MIN + 1, -1, 0, 1, i128::MAX] {
            let (negative, mag) = magnitude(value).unwrap();
            assert_eq!(mag, value.unsigned_abs());
            assert_eq!(integer::<i128>(negative, mag), Some(value));
        }
        assert_eq!(integer::<i128>(false, 1u128 << 127), None);
        assert_eq!(integer::<u128>(true, 1), None);
        assert_eq!(integer::<u128>(false, u128::MAX), Some(u128::MAX));
    }
}
