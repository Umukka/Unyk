//! Bit-representation identities and polynomial arithmetic across integer widths.
use unyk::ops::bits::{
    BitCount, BitGatherScatter, BitPositions, BitReverse, BitRotate, ByteSwap, CarrylessMul,
    FunnelShift, UnboundedShift,
};

#[test]
fn all_u8_masks_preserve_gather_scatter_order() {
    for value in 0u8..=255 {
        for mask in 0u8..=255 {
            let packed = BitGatherScatter::extract_bits(value, mask);
            assert_eq!(BitGatherScatter::deposit_bits(packed, mask), value & mask);
            let n = mask.count_ones();
            let low_mask = if n == 8 { 255 } else { ((1u16 << n) - 1) as u8 };
            assert_eq!(
                BitGatherScatter::extract_bits(BitGatherScatter::deposit_bits(value, mask), mask),
                value & low_mask
            );
        }
    }
}
#[test]
fn carryless_product_matches_independent_polynomial_convolution() {
    for a in 0u8..=255 {
        for b in 0u8..=255 {
            let mut expected = 0u16;
            for i in 0..8 {
                for j in 0..8 {
                    if (a >> i) & 1 != 0 && (b >> j) & 1 != 0 {
                        expected ^= 1 << (i + j);
                    }
                }
            }
            let (low, high) = CarrylessMul::widening_carryless_mul(a, b);
            assert_eq!(u16::from(low) | (u16::from(high) << 8), expected);
            assert_eq!(CarrylessMul::carryless_mul(a, b), expected as u8);
            assert_eq!(
                CarrylessMul::carrying_carryless_mul(a, b, 0xa5),
                (low ^ 0xa5, high)
            );
        }
    }
}
#[test]
fn funnel_shifts_match_a_concatenated_double_word() {
    for high in [0u8, 1, 0x81, 0xff] {
        for low in [0u8, 1, 0x55, 0xff] {
            let pair = (u16::from(high) << 8) | u16::from(low);
            for count in 0..8 {
                let left = ((pair << count) >> 8) as u8;
                let right = (pair >> count) as u8;
                assert_eq!(FunnelShift::funnel_shl(high, low, count), left);
                assert_eq!(FunnelShift::funnel_shr(high, low, count), right);
                // SAFETY: counts are strictly below the primitive word width.
                unsafe {
                    assert_eq!(FunnelShift::unchecked_funnel_shl(high, low, count), left);
                    assert_eq!(FunnelShift::unchecked_funnel_shr(high, low, count), right);
                }
            }
        }
    }
    assert!(std::panic::catch_unwind(|| FunnelShift::funnel_shl(1u8, 2, 8)).is_err());
}
macro_rules! width_test {
    ($name:ident, $unsigned:ty, $signed:ty) => {
        #[test]
        fn $name() {
            let width = <$unsigned>::BITS;
            for value in [0, 1, 3, <$unsigned>::MAX / 3, <$unsigned>::MAX] {
                assert_eq!(BitCount::count_ones(value), value.count_ones());
                assert_eq!(BitCount::count_zeros(value), value.count_zeros());
                assert_eq!(BitCount::leading_ones(value), value.leading_ones());
                assert_eq!(BitCount::leading_zeros(value), value.leading_zeros());
                assert_eq!(BitCount::trailing_ones(value), value.trailing_ones());
                assert_eq!(BitCount::trailing_zeros(value), value.trailing_zeros());
                assert_eq!(
                    BitReverse::reverse_bits(BitReverse::reverse_bits(value)),
                    value
                );
                assert_eq!(ByteSwap::swap_bytes(ByteSwap::swap_bytes(value)), value);
                for count in [0, 1, width - 1, width, width + 1, u32::MAX] {
                    assert_eq!(
                        BitRotate::rotate_left(value, count),
                        value.rotate_left(count)
                    );
                    assert_eq!(
                        BitRotate::rotate_right(value, count),
                        value.rotate_right(count)
                    );
                    assert_eq!(
                        UnboundedShift::unbounded_shl(value, count),
                        value.checked_shl(count).unwrap_or(0)
                    );
                }
                assert_eq!(
                    BitPositions::highest_one(value),
                    (value != 0).then(|| width - 1 - value.leading_zeros())
                );
                assert_eq!(
                    BitPositions::lowest_one(value),
                    (value != 0).then(|| value.trailing_zeros())
                );
                assert_eq!(
                    BitPositions::bit_width(value),
                    width - value.leading_zeros()
                );
                assert!(BitPositions::isolate_highest_one(value).count_ones() <= 1);
                assert_eq!(
                    BitPositions::isolate_lowest_one(value),
                    value & value.wrapping_neg()
                );
                let signed = value as $signed;
                assert_eq!(BitCount::count_ones(signed), value.count_ones());
                assert_eq!(
                    BitReverse::reverse_bits(signed),
                    value.reverse_bits() as $signed
                );
                assert_eq!(ByteSwap::swap_bytes(signed), value.swap_bytes() as $signed);
            }
            assert_eq!(UnboundedShift::unbounded_shr(-1 as $signed, width), -1);
            assert_eq!(UnboundedShift::unbounded_shr(1 as $signed, width), 0);
        }
    };
}
width_test!(bits8, u8, i8);
width_test!(bits16, u16, i16);
width_test!(bits32, u32, i32);
width_test!(bits64, u64, i64);
width_test!(bits128, u128, i128);
width_test!(bits_pointer, usize, isize);
