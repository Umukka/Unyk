//! Overflow-policy boundaries, mixed signedness, and nonzero invariants.
use unyk::{
    num::{NonZero, ZeroableInt},
    ops::cast::Truncate,
    ops::{
        BorrowingSub, CarryingAdd, CheckedAdd, CheckedDiv, CheckedDivExact, CheckedLcm, CheckedMul,
        CheckedNeg, CheckedSub, DivCeil, DivFloor, Gcd, OverflowingAdd, SaturatingAdd, StrictAdd,
        WideningMul, WrappingAdd,
    },
};
#[test]
fn signed_i8_policies_match_a_widened_oracle_exhaustively() {
    for a in i8::MIN..=i8::MAX {
        for b in i8::MIN..=i8::MAX {
            let sum = i16::from(a) + i16::from(b);
            let fits = (-128..=127).contains(&sum);
            assert_eq!(CheckedAdd::checked_add(a, b), fits.then_some(sum as i8));
            assert_eq!(WrappingAdd::wrapping_add(a, b), sum as i8);
            assert_eq!(
                SaturatingAdd::saturating_add(a, b),
                sum.clamp(-128, 127) as i8
            );
            assert_eq!(OverflowingAdd::overflowing_add(a, b), (sum as i8, !fits));
            let difference = i16::from(a) - i16::from(b);
            assert_eq!(CheckedSub::checked_sub(a, b), i8::try_from(difference).ok());
            let product = i16::from(a) * i16::from(b);
            assert_eq!(CheckedMul::checked_mul(a, b), i8::try_from(product).ok());
            if b != 0 && !(a == i8::MIN && b == -1) {
                let q = i16::from(a) / i16::from(b);
                let r = i16::from(a) % i16::from(b);
                let floor = q - i16::from(r != 0 && (a < 0) != (b < 0));
                let ceil = q + i16::from(r != 0 && (a < 0) == (b < 0));
                assert_eq!(DivFloor::div_floor(a, b), floor as i8);
                assert_eq!(DivCeil::div_ceil(a, b), ceil as i8);
                assert_eq!(
                    CheckedDivExact::checked_div_exact(a, b),
                    (r == 0).then_some(q as i8)
                );
            }
        }
    }
}
#[test]
fn invalid_division_and_strict_overflow_are_explicit() {
    assert_eq!(CheckedDiv::checked_div(1i8, 0), None);
    assert_eq!(CheckedDiv::checked_div(i8::MIN, -1), None);
    assert_eq!(CheckedNeg::checked_neg(i8::MIN), None);
    assert!(std::panic::catch_unwind(|| StrictAdd::strict_add(i8::MAX, 1i8)).is_err());
}
#[test]
fn mixed_sign_carries_and_extended_products() {
    assert_eq!(CheckedAdd::checked_add(-1i8, 255u8), None);
    assert_eq!(CheckedAdd::checked_add(-128i8, 128u8), Some(0));
    assert_eq!(CheckedAdd::checked_add(0u8, -1i8), None);
    assert_eq!(CarryingAdd::carrying_add(255u8, 0u8, true), (0, true));
    assert_eq!(BorrowingSub::borrowing_sub(0u8, 0u8, true), (255, true));
    for a in [0u64, 1, u64::MAX / 2, u64::MAX] {
        for b in [0u64, 1, 13, u64::MAX] {
            let (low, high) = WideningMul::widening_mul(a, b);
            assert_eq!(
                u128::from(low) | (u128::from(high) << 64),
                u128::from(a) * u128::from(b)
            );
        }
    }
    assert_eq!(Gcd::gcd(0u32, 0), 0);
    assert_eq!(Gcd::gcd(54u32, 24), 6);
    assert_eq!(CheckedLcm::checked_lcm(u8::MAX, 2), None);
}
#[test]
fn truncation_preserves_low_bits_but_checked_conversion_preserves_values() {
    for value in [-32768i16, -129, -128, -1, 0, 127, 128, 32767] {
        assert_eq!(Truncate::<i8>::truncate(value), value as i8);
        assert_eq!(
            Truncate::<i8>::checked_truncate(value),
            i8::try_from(value).ok()
        );
    }
    assert_eq!(Truncate::<usize>::checked_truncate(u128::MAX), None);
    assert_eq!(Truncate::<u8>::truncate(0x1234usize), 0x34);
}
#[test]
fn nonzero_operations_reject_zero_and_overflow_without_breaking_the_invariant() {
    assert!(NonZero::<i32>::try_from(0).is_err());
    let a = NonZero::<i32>::try_from(7).unwrap();
    let b = NonZero::<i32>::try_from(-7).unwrap();
    assert_eq!(CheckedAdd::checked_add(a, b), None);
    assert_eq!(CheckedSub::checked_sub(a, a), None);
    assert!(std::panic::catch_unwind(|| a + b).is_err());
    let max = NonZero::<i32>::try_from(i32::MAX).unwrap();
    assert_eq!(CheckedAdd::checked_add(max, a), None);
    assert_eq!((a * a).get(), 49);
    assert_eq!(7i32.make_nonzero().unwrap().get(), 7);
    assert_eq!(0i32.make_nonzero(), None);
    assert_eq!(
        core::mem::size_of::<Option<NonZero<u64>>>(),
        core::mem::size_of::<u64>()
    );
}
