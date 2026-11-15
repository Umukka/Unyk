//! Fixed-size unsigned arithmetic with a selectable unsigned zeroable word type.
use crate::{
    num::int::ZeroableInt,
    ops::{
        CheckedMul, OverflowingAdd, OverflowingSub, WrappingShl, WrappingShr, WrappingSub,
        bits::BitCount,
    },
};

use core::cmp::Ordering;
/// An unsigned integer stored in N little-endian words of type W.
/// Arithmetic intermediates use W's operations, without widening every word to
/// u128. Overflow outside the selected storage capacity panics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wide<W: ZeroableInt<ZeroableUnsigned = W>, const N: usize>(pub(crate) [W; N]);
impl<W: ZeroableInt<ZeroableUnsigned = W>, const N: usize> Wide<W, N> {
    /// The all-zero value.
    pub const ZERO: Self = Self([W::ZERO; N]);
    /// Constructs from one word; panics for nonzero input with zero capacity.
    #[inline]
    pub fn from_word(value: W) -> Self {
        assert!(N > 0 || value == W::ZERO, "wide storage too narrow");
        let mut out = Self::ZERO;
        if N > 0 {
            out.0[0] = value;
        }
        out
    }
    /// Returns None if the value exceeds one word.
    #[inline]
    pub fn to_word(self) -> Option<W> {
        if self.0.iter().skip(1).any(|&x| x != W::ZERO) {
            None
        } else {
            Some(self.0.first().copied().unwrap_or(W::ZERO))
        }
    }
    /// Constructs from u128, panicking if storage cannot hold the value.
    pub fn from_u128(mut value: u128) -> Self
    where
        W: WrappingShl<u32, Output = W>,
    {
        let mut out = Self::ZERO;
        while value != 0 {
            let i = value.trailing_zeros() as usize;
            assert!(i / (W::BITS as usize) < N, "wide storage too narrow");
            out.0[i / W::BITS as usize] |= W::ONE.wrapping_shl((i % W::BITS as usize) as u32);
            value &= value - 1;
        }
        out
    }
    /// Returns None if this value exceeds u128.
    pub fn to_u128(self) -> Option<u128>
    where
        W: WrappingSub<Output = W> + BitCount,
    {
        let mut out = 0;
        for (i, &word) in self.0.iter().enumerate() {
            let mut word = word;
            while word != W::ZERO {
                let bit = word.trailing_zeros() as usize;
                let position = i * W::BITS as usize + bit;
                if position >= 128 {
                    return None;
                }
                out |= 1u128 << position;
                word = word & word.wrapping_sub(W::ONE);
            }
        }
        Some(out)
    }
    /// Returns whether every word is zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|&x| x == W::ZERO)
    }
    /// Computes the full a*b+c. Requires at least two words of storage.
    #[inline]
    pub fn product_add(a: W, b: W, c: W) -> Self
    where
        W: CheckedMul<Output = W>
            + WrappingShl<u32, Output = W>
            + WrappingShr<u32, Output = W>
            + WrappingSub<Output = W>
            + BitCount
            + OverflowingAdd<Output = W>,
    {
        assert!(N >= 2, "wide product requires two words");
        let mut out = Self::product(a, b);
        out.add_shifted(c, 0);
        out
    }
    /// Returns quotient and remainder, or None for a zero divisor.
    #[inline]
    pub fn checked_div_rem(self, divisor: Self) -> Option<(Self, Self)>
    where
        W: WrappingShl<u32, Output = W>
            + OverflowingSub<Output = W>
            + WrappingShr<u32, Output = W>
            + BitCount
            + OverflowingAdd<Output = W>,
    {
        if divisor.is_zero() {
            None
        } else {
            Some(self.div_rem(divisor))
        }
    }
    /// Returns a one-word quotient and full remainder, or None for zero division
    /// or an unrepresentable quotient.
    #[inline]
    pub fn checked_div_rem_word(self, divisor: Self) -> Option<(W, Self)>
    where
        W: WrappingShl<u32, Output = W>
            + OverflowingSub<Output = W>
            + WrappingShr<u32, Output = W>
            + BitCount
            + OverflowingAdd<Output = W>,
    {
        let (q, r) = self.checked_div_rem(divisor)?;
        Some((q.to_word()?, r))
    }
    /// Returns a u128 quotient and full remainder, or None on zero division or overflow.
    #[inline]
    pub fn checked_div_rem_u128(self, divisor: Self) -> Option<(u128, Self)>
    where
        W: WrappingSub<Output = W>
            + BitCount
            + WrappingShl<u32, Output = W>
            + OverflowingSub<Output = W>
            + WrappingShr<u32, Output = W>
            + OverflowingAdd<Output = W>,
    {
        let (q, r) = self.checked_div_rem(divisor)?;
        Some((q.to_u128()?, r))
    }
    /// Returns the significant bit length; zero has length zero.
    pub(crate) fn bits(&self) -> usize
    where
        W: BitCount,
    {
        for i in (0..N).rev() {
            if self.0[i] != W::ZERO {
                return i * W::BITS as usize + (W::BITS - self.0[i].leading_zeros()) as usize;
            }
        }
        0
    }
    /// Tests a bit; indices above the stored width return `false`.
    #[inline]
    pub fn bit(&self, i: usize) -> bool
    where
        W: WrappingShl<u32, Output = W>,
    {
        i / (W::BITS as usize) < N
            && self.0[i / W::BITS as usize] & W::ONE.wrapping_shl((i % W::BITS as usize) as u32)
                != W::ZERO
    }
    /// Adds a word at a word offset, propagating carry. Panics if carry exceeds storage.
    fn add_word(&mut self, mut i: usize, mut value: W)
    where
        W: OverflowingAdd<Output = W>,
    {
        while value != W::ZERO {
            let (v, c) = self.0[i].overflowing_add(value);
            self.0[i] = v;
            value = if c { W::ONE } else { W::ZERO };
            i += 1;
        }
    }
    /// Adds `value << shift`, panicking if a nonzero result would exceed storage.
    pub(crate) fn add_shifted(&mut self, value: W, shift: usize)
    where
        W: WrappingShl<u32, Output = W> + WrappingShr<u32, Output = W> + OverflowingAdd<Output = W>,
    {
        if value == W::ZERO {
            return;
        }
        let word = shift / W::BITS as usize;
        let offset = (shift % W::BITS as usize) as u32;
        self.add_word(word, value.wrapping_shl(offset));
        if offset != 0 {
            let high = value.wrapping_shr(W::BITS - offset);
            if high != W::ZERO {
                self.add_word(word + 1, high);
            }
        }
    }
    /// Computes an exact two-word product; requires at least two storage words.
    pub(crate) fn product(a: W, b: W) -> Self
    where
        W: CheckedMul<Output = W>
            + WrappingShr<u32, Output = W>
            + WrappingSub<Output = W>
            + BitCount
            + WrappingShl<u32, Output = W>
            + OverflowingAdd<Output = W>,
    {
        if let Some(value) = a.checked_mul(b) {
            return Self::from_word(value);
        }
        assert!(N >= 2, "wide product requires two words");
        let mut out = Self::ZERO;
        // Half-word products fit in a word. Odd-width custom types retain the
        // general bit-by-bit path; all primitive unsigned widths are even.
        if W::BITS % 2 == 0 {
            let half = W::BITS / 2;
            let mask = W::MAX.wrapping_shr(half);
            let al = a & mask;
            let ah = a.wrapping_shr(half);
            let bl = b & mask;
            let bh = b.wrapping_shr(half);
            out.add_shifted(al * bl, 0);
            out.add_shifted(al * bh, half as usize);
            out.add_shifted(ah * bl, half as usize);
            out.add_shifted(ah * bh, W::BITS as usize);
        } else {
            let mut bits = b;
            while bits != W::ZERO {
                let i = bits.trailing_zeros();
                out.add_shifted(a, i as usize);
                bits = bits & bits.wrapping_sub(W::ONE);
            }
        }
        out
    }
    /// Adds equal-width values, panicking if carry exceeds storage.
    pub fn add(mut self, other: Self) -> Self
    where
        W: OverflowingAdd<Output = W>,
    {
        for i in 0..N {
            if other.0[i] != W::ZERO {
                self.add_word(i, other.0[i]);
            }
        }
        self
    }
    /// Subtracts equal-width values, panicking if the result would be negative.
    pub(crate) fn sub(mut self, other: Self) -> Self
    where
        W: OverflowingSub<Output = W>,
    {
        assert!(self >= other, "wide subtraction underflow");
        let mut borrow = false;
        for i in 0..N {
            let (v, a) = self.0[i].overflowing_sub(other.0[i]);
            let (v, b) = v.overflowing_sub(if borrow { W::ONE } else { W::ZERO });
            self.0[i] = v;
            borrow = a || b;
        }
        self
    }
    /// Shifts the whole value right by one bit, filling the top bit with zero.
    fn shr_one(&mut self)
    where
        W: WrappingShl<u32, Output = W> + WrappingShr<u32, Output = W>,
    {
        for i in 0..N {
            self.0[i] = self.0[i].wrapping_shr(1)
                | if i + 1 < N {
                    self.0[i + 1].wrapping_shl(W::BITS - 1)
                } else {
                    W::ZERO
                };
        }
    }
    /// Shifts left, panicking if a nonzero shifted word exceeds storage.
    fn shl(self, count: usize) -> Self
    where
        W: WrappingShl<u32, Output = W> + WrappingShr<u32, Output = W> + OverflowingAdd<Output = W>,
    {
        let mut out = Self::ZERO;
        for i in 0..N {
            out.add_shifted(self.0[i], i * W::BITS as usize + count);
        }
        out
    }
    /// Computes unsigned quotient and remainder by shifted subtraction. Panics for a zero divisor.
    pub(crate) fn div_rem(self, divisor: Self) -> (Self, Self)
    where
        W: WrappingShl<u32, Output = W>
            + OverflowingSub<Output = W>
            + WrappingShr<u32, Output = W>
            + BitCount
            + OverflowingAdd<Output = W>,
    {
        assert!(!divisor.is_zero(), "wide division by zero");
        if let (Some(a), Some(b)) = (self.to_word(), divisor.to_word()) {
            return (Self::from_word(a / b), Self::from_word(a % b));
        }
        if self < divisor {
            return (Self::ZERO, self);
        }
        let shift = self.bits() - divisor.bits();
        let mut d = divisor.shl(shift);
        let mut rem = self;
        let mut q = Self::ZERO;
        for i in (0..=shift).rev() {
            if rem >= d {
                rem = rem.sub(d);
                q.0[i / W::BITS as usize] |= W::ONE.wrapping_shl((i % W::BITS as usize) as u32);
            }
            d.shr_one();
        }
        (q, rem)
    }
    /// Computes the Euclidean greatest common divisor; two zeros produce zero.
    pub fn gcd(mut self, mut other: Self) -> Self
    where
        W: WrappingShl<u32, Output = W>
            + OverflowingSub<Output = W>
            + WrappingShr<u32, Output = W>
            + BitCount
            + OverflowingAdd<Output = W>,
    {
        while !other.is_zero() {
            let r = self.div_rem(other).1;
            self = other;
            other = r;
        }
        self
    }
}
impl<W: ZeroableInt<ZeroableUnsigned = W>, const N: usize> Ord for Wide<W, N> {
    fn cmp(&self, rhs: &Self) -> Ordering {
        for i in (0..N).rev() {
            match self.0[i].cmp(&rhs.0[i]) {
                Ordering::Equal => {}
                order => return order,
            }
        }
        Ordering::Equal
    }
}
impl<W: ZeroableInt<ZeroableUnsigned = W>, const N: usize> PartialOrd for Wide<W, N> {
    #[inline]
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn word_carries_borrows_and_bit_boundaries() {
        let all = Wide::<u8, 4>::from_u128(0x00ff_ffff);
        assert_eq!(all.add(Wide::from_word(1)).to_u128(), Some(0x0100_0000));
        assert_eq!(
            Wide::<u8, 4>::from_u128(0x0100_0000).sub(Wide::from_word(1)),
            all
        );
        assert_eq!(all.bits(), 24);
        assert!(all.bit(23));
        assert!(!all.bit(24));
        assert!(!all.bit(1000));
        assert_eq!(Wide::<u8, 4>::from_word(1).shl(24).to_u128(), Some(1 << 24));
        assert_eq!(
            Wide::<u8, 4>::from_u128(84)
                .gcd(Wide::from_u128(30))
                .to_u128(),
            Some(6)
        );
    }
    #[test]
    fn multiword_division_matches_native_reference_for_seeded_values() {
        let mut seed = 7u32;
        for _ in 0..1000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let a = seed;
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let b = seed | 1;
            let (q, r) = Wide::<u8, 4>::from_u128(a as u128).div_rem(Wide::from_u128(b as u128));
            assert_eq!(q.to_u128(), Some((a / b) as u128));
            assert_eq!(r.to_u128(), Some((a % b) as u128));
        }
    }
    #[test]
    #[should_panic]
    fn carry_past_storage_is_rejected() {
        let _ = Wide::<u8, 1>::from_word(255).add(Wide::from_word(1));
    }
    #[test]
    #[should_panic]
    fn subtraction_below_zero_is_rejected() {
        let _ = Wide::<u8, 1>::ZERO.sub(Wide::from_word(1));
    }
    #[test]
    fn zero_capacity_and_values_above_u128() {
        assert!(Wide::<u8, 0>::ZERO.is_zero());
        assert_eq!(Wide::<u8, 0>::ZERO.bits(), 0);
        let mut value = Wide::<u64, 3>::ZERO;
        value.0[2] = 1;
        assert_eq!(value.to_u128(), None);
        assert_eq!(value.to_word(), None);
    }
}
