//! Bit queries, funnel shifts, gather/scatter, and polynomial arithmetic.

/// Set-bit positions and isolated bit patterns, using the two's-complement representation.
pub trait BitPositions: Sized {
    /// Position of the most significant set bit, or None for zero.
    fn highest_one(self) -> Option<u32>;
    /// Position of the least significant set bit, or None for zero.
    fn lowest_one(self) -> Option<u32>;
    /// Keeps only the most significant set bit; zero maps to zero.
    fn isolate_highest_one(self) -> Self;
    /// Keeps only the least significant set bit; zero maps to zero.
    fn isolate_lowest_one(self) -> Self;
    /// Number of bits through the highest set bit; zero has width zero.
    fn bit_width(self) -> u32;
}
/// Shifts that accept counts beyond the word width.
/// Nonzero implementations panic if the shifted representation is zero.
pub trait UnboundedShift: Sized {
    /// Shifts left, returning zero for out-of-range counts.
    fn unbounded_shl(self, count: u32) -> Self;
    /// Shifts right, returning zero for out-of-range unsigned counts;
    /// signed values retain sign fill (minus one for negative operands).
    fn unbounded_shr(self, count: u32) -> Self;
}
/// Shifts a concatenated pair of unsigned words.
pub trait FunnelShift: Sized {
    /// Shifts self:right left, returning its high word. Zero count returns self.
    /// Panics if count is at least the word width.
    fn funnel_shl(self, right: Self, count: u32) -> Self;
    /// Shifts self:right right, returning its low word. Zero count returns right.
    /// Panics if count is at least the word width.
    fn funnel_shr(self, right: Self, count: u32) -> Self;
    /// Performs a left funnel shift without checking the count.
    ///
    /// # Safety
    /// count must be strictly less than the word width.
    /// For nonzero implementations, the resulting value must also be nonzero.
    unsafe fn unchecked_funnel_shl(self, right: Self, count: u32) -> Self;
    /// Performs a right funnel shift without checking the count.
    ///
    /// # Safety
    /// count must be strictly less than the word width.
    /// For nonzero implementations, the resulting value must also be nonzero.
    unsafe fn unchecked_funnel_shr(self, right: Self, count: u32) -> Self;
}
/// Gathers and scatters unsigned bits in increasing bit-position order.
pub trait BitGatherScatter: Sized {
    /// Packs bits selected by mask into consecutive low bits.
    fn extract_bits(self, mask: Self) -> Self;
    /// Scatters consecutive low bits into the set positions of mask.
    fn deposit_bits(self, mask: Self) -> Self;
}
/// Polynomial multiplication over GF(2), where addition is XOR.
pub trait CarrylessMul: Sized {
    /// High representation word; it can contain zero even for nonzero operands.
    type High;
    /// Returns the low word of the polynomial product.
    fn carryless_mul(self, rhs: Self) -> Self;
    /// Returns (low, high) words of the full polynomial product.
    fn widening_carryless_mul(self, rhs: Self) -> (Self, Self::High);
    /// Returns the full polynomial product with carry XORed into its low word.
    fn carrying_carryless_mul(self, rhs: Self, carry: Self) -> (Self, Self::High);
}
/// Implements bit positions, shifts, bit gather/scatter, and carryless multiplication for integer pairs.
macro_rules! impl_positions {
    ($(($s:ty,$u:ty)),+ $(,)?) => {
        $(
impl BitPositions for $s {
    #[inline]
    fn highest_one(self) -> Option<u32> { if self == 0 { None } else { Some(<$s>::BITS - 1 - self.leading_zeros()) } }
    #[inline]
    fn lowest_one(self) -> Option<u32> { if self == 0 { None } else { Some(self.trailing_zeros()) } }
    #[inline]
    fn isolate_highest_one(self) -> Self {
        if self == 0 { 0 } else { (1 as $u).wrapping_shl(<$s>::BITS - 1 - self.leading_zeros()) as Self }
    }
    #[inline]
    fn isolate_lowest_one(self) -> Self { ((self as $u) & (self as $u).wrapping_neg()) as Self }
    #[inline]
    fn bit_width(self) -> u32 { <$s>::BITS - self.leading_zeros() }
}
impl UnboundedShift for $s {
    #[inline]
    fn unbounded_shl(self, count: u32) -> Self { <$s>::unbounded_shl(self,count) }
    #[inline]
    fn unbounded_shr(self, count: u32) -> Self { <$s>::unbounded_shr(self,count) }
}
impl BitPositions for $u {
    #[inline]
    fn highest_one(self) -> Option<u32> { if self == 0 { None } else { Some(<$u>::BITS - 1 - self.leading_zeros()) } }
    #[inline]
    fn lowest_one(self) -> Option<u32> { if self == 0 { None } else { Some(self.trailing_zeros()) } }
    #[inline]
    fn isolate_highest_one(self) -> Self {
        if self == 0 { 0 } else { (1 as $u).wrapping_shl(<$u>::BITS - 1 - self.leading_zeros()) as Self }
    }
    #[inline]
    fn isolate_lowest_one(self) -> Self { ((self as $u) & (self as $u).wrapping_neg()) as Self }
    #[inline]
    fn bit_width(self) -> u32 { <$u>::BITS - self.leading_zeros() }
}
impl UnboundedShift for $u {
    #[inline]
    fn unbounded_shl(self, count: u32) -> Self { <$u>::unbounded_shl(self,count) }
    #[inline]
    fn unbounded_shr(self, count: u32) -> Self { <$u>::unbounded_shr(self,count) }
}
impl FunnelShift for $u {
    #[inline]
    fn funnel_shl(self, right: Self, count: u32) -> Self {
        assert!(count < <$u>::BITS, "invalid funnel shift count");
        // SAFETY: validated above.
        unsafe { <Self as FunnelShift>::unchecked_funnel_shl(self,right,count) }
    }
    #[inline]
    fn funnel_shr(self, right: Self, count: u32) -> Self {
        assert!(count < <$u>::BITS, "invalid funnel shift count");
        // SAFETY: validated above.
        unsafe { <Self as FunnelShift>::unchecked_funnel_shr(self,right,count) }
    }
    #[inline]
    unsafe fn unchecked_funnel_shl(self, right: Self, count: u32) -> Self {
        // SAFETY: caller guarantees an in-range count.
        unsafe { core::hint::assert_unchecked(count < <$u>::BITS); }
        if count == 0 { self } else { (self << count) | (right >> (<$u>::BITS-count)) }
    }
    #[inline]
    unsafe fn unchecked_funnel_shr(self, right: Self, count: u32) -> Self {
        // SAFETY: caller guarantees an in-range count.
        unsafe { core::hint::assert_unchecked(count < <$u>::BITS); }
        if count == 0 { right } else { (right >> count) | (self << (<$u>::BITS-count)) }
    }
}
impl BitGatherScatter for $u {
    fn extract_bits(self, mut mask: Self) -> Self {
        let mut result = 0;
        let mut position = 0;
        while mask != 0 {
            let bit = mask & mask.wrapping_neg();
            if self & bit != 0 { result |= (1 as Self) << position; }
            position += 1;
            mask &= mask - 1;
        }
        result
    }
    fn deposit_bits(mut self, mut mask: Self) -> Self {
        let mut result = 0;
        while mask != 0 {
            let bit = mask & mask.wrapping_neg();
            if self & 1 != 0 { result |= bit; }
            self >>= 1;
            mask &= mask - 1;
        }
        result
    }
}
impl CarrylessMul for $u {
    type High=Self;
    #[inline]
    fn carryless_mul(self, rhs: Self) -> Self { <Self as CarrylessMul>::widening_carryless_mul(self,rhs).0 }
    fn widening_carryless_mul(self, rhs: Self) -> (Self,Self) {
        let (mut low, mut high) = (0,0);
        for i in 0..<$u>::BITS {
            if (rhs >> i) & 1 != 0 {
                low ^= self << i;
                if i != 0 { high ^= self >> (<$u>::BITS-i); }
            }
        }
        (low,high)
    }
    #[inline]
    fn carrying_carryless_mul(self, rhs: Self, carry: Self) -> (Self,Self) {
        let (low, high) = <Self as CarrylessMul>::widening_carryless_mul(self,rhs);
        (low ^ carry,high)
    }
}
)+
    };
}
impl_positions!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize)
);

/// Counts set/unset bits and their consecutive runs in the integer representation.
pub trait BitCount {
    /// Counts set bits.
    fn count_ones(self) -> u32;
    /// Counts unset bits.
    fn count_zeros(self) -> u32;
    /// Counts consecutive set bits from the most significant end.
    fn leading_ones(self) -> u32;
    /// Counts consecutive unset bits from the most significant end.
    fn leading_zeros(self) -> u32;
    /// Counts consecutive set bits from the least significant end.
    fn trailing_ones(self) -> u32;
    /// Counts consecutive unset bits from the least significant end.
    fn trailing_zeros(self) -> u32;
}
/// Circular rotations of the integer bit representation.
pub trait BitRotate: Sized {
    /// Rotates left, reducing the count modulo the bit width.
    fn rotate_left(self, count: u32) -> Self;
    /// Rotates right, reducing the count modulo the bit width.
    fn rotate_right(self, count: u32) -> Self;
}
/// Reverses the order of all bits.
pub trait BitReverse: Sized {
    /// Returns the reversed bit representation.
    fn reverse_bits(self) -> Self;
}
/// Reverses byte order without changing the order of bits within each byte.
pub trait ByteSwap: Sized {
    /// Returns the byte-swapped representation.
    fn swap_bytes(self) -> Self;
}

/// Forwards counting, rotating, reversing, and byte swapping to integer primitives.
macro_rules! impl_bit_ops {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl BitCount for $ty {
                #[inline]
                fn count_ones(self) -> u32 { <$ty>::count_ones(self) }
                #[inline]
                fn count_zeros(self) -> u32 { <$ty>::count_zeros(self) }
                #[inline]
                fn leading_ones(self) -> u32 { <$ty>::leading_ones(self) }
                #[inline]
                fn leading_zeros(self) -> u32 { <$ty>::leading_zeros(self) }
                #[inline]
                fn trailing_ones(self) -> u32 { <$ty>::trailing_ones(self) }
                #[inline]
                fn trailing_zeros(self) -> u32 { <$ty>::trailing_zeros(self) }
            }

            impl BitRotate for $ty {
                #[inline]
                fn rotate_left(self, count: u32) -> Self { <$ty>::rotate_left(self, count) }
                #[inline]
                fn rotate_right(self, count: u32) -> Self { <$ty>::rotate_right(self, count) }
            }

            impl BitReverse for $ty {
                #[inline]
                fn reverse_bits(self) -> Self { <$ty>::reverse_bits(self) }
            }

            impl ByteSwap for $ty {
                #[inline]
                fn swap_bytes(self) -> Self { <$ty>::swap_bytes(self) }
            }
        )+
    };
}

impl_bit_ops!(
    i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, isize, usize
);
