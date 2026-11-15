//! Individually selectable arithmetic operations and overflow policies.
//!
//! Nonzero implementations preserve their invariant: checked operations return
//! None for zero results, unchecked operations require nonzero results, and
//! other operations panic if their primary result would be zero. Carry flags
//! and auxiliary words are allowed to be zero.
//!
//! # Integer policies
//!
//! * `Checked*` returns `None` for overflow or invalid operands.
//! * `Strict*` checks overflow in every build and panics on failure.
//! * `Wrapping*` preserves low representation bits on arithmetic overflow.
//! * `Saturating*` clamps arithmetic overflow to the result type's bounds.
//! * `Overflowing*` returns a wrapped value and an overflow flag.
//! * `Unchecked*` requires the corresponding checked operation to succeed.
//!
//! Wrapping does not make division by zero or inexact exact-division valid.
//! Integer shift policies validate or mask the shift count, rather than checking
//! whether significant value bits are discarded.

use crate::{
    num::identity::{AdditiveIdentity, MultiplicativeIdentity},
    ops::{bits::BitPositions, cmp::Midpoint},
};

/// Greatest common divisor of two unsigned integers.
///
/// The result is nonzero when either input is nonzero; `gcd(0, 0)` is zero.
pub trait Gcd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the greatest common divisor using the Euclidean algorithm.
    fn gcd(self, rhs: Rhs) -> Self::Output;
}

/// Least common multiple, returning `None` when the result does not fit.
pub trait CheckedLcm<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the least common multiple without overflowing.
    fn checked_lcm(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Least common multiple, panicking when the result does not fit.
pub trait Lcm<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the least common multiple.
    fn lcm(self, rhs: Rhs) -> Self::Output;
}
/// Computes self + rhs + carry, returning the low result and overflow flag.
/// Signed results report signed overflow; unsigned results report range overflow.
pub trait CarryingAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self + rhs + carry`, returning the low result and an overflow flag.
    fn carrying_add(self, rhs: Rhs, carry: bool) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self + rhs`, returning `None` on overflow or invalid operands.
    fn checked_add(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self + rhs`, panicking on overflow or invalid operands.
    fn strict_add(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_add must return Some for these operands.
pub trait UncheckedAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_add(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
pub trait WrappingAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self + rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_add(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result clamped to the result type bounds on overflow.
pub trait SaturatingAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self + rhs`, clamping arithmetic overflow to the result bounds.
    fn saturating_add(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
pub trait OverflowingAdd<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self + rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_add(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Computes self - rhs - borrow, returning the low result and overflow flag.
pub trait BorrowingSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self - rhs - borrow`, returning the low result and an overflow flag.
    fn borrowing_sub(self, rhs: Rhs, borrow: bool) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self - rhs`, returning `None` on overflow or invalid operands.
    fn checked_sub(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self - rhs`, panicking on overflow or invalid operands.
    fn strict_sub(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_sub must return Some for these operands.
pub trait UncheckedSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_sub(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
pub trait WrappingSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self - rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_sub(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result clamped to the result type bounds on overflow.
pub trait SaturatingSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self - rhs`, clamping arithmetic overflow to the result bounds.
    fn saturating_sub(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
pub trait OverflowingSub<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self - rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_sub(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedMul<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self * rhs`, returning `None` on overflow or invalid operands.
    fn checked_mul(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictMul<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self * rhs`, panicking on overflow or invalid operands.
    fn strict_mul(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_mul must return Some for these operands.
pub trait UncheckedMul<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_mul(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
pub trait WrappingMul<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self * rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_mul(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result clamped to the result type bounds on overflow.
pub trait SaturatingMul<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self * rhs`, clamping arithmetic overflow to the result bounds.
    fn saturating_mul(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
pub trait OverflowingMul<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self * rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_mul(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedDiv<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self / rhs`, returning `None` on overflow or invalid operands.
    fn checked_div(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictDiv<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self / rhs`, panicking on overflow or invalid operands.
    fn strict_div(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_div must return Some for these operands.
pub trait UncheckedDiv<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_div(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
/// A zero divisor panics.
pub trait WrappingDiv<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self / rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_div(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result clamped to the result type bounds on overflow.
/// A zero divisor panics.
pub trait SaturatingDiv<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self / rhs`, clamping arithmetic overflow to the result bounds.
    fn saturating_div(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
/// A zero divisor panics.
pub trait OverflowingDiv<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self / rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_div(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedRem<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self % rhs`, returning `None` on overflow or invalid operands.
    fn checked_rem(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictRem<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self % rhs`, panicking on overflow or invalid operands.
    fn strict_rem(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_rem must return Some for these operands.
pub trait UncheckedRem<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_rem(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
/// A zero divisor panics.
pub trait WrappingRem<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self % rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_rem(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
/// A zero divisor panics.
pub trait OverflowingRem<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self % rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_rem(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
/// Only the shift count is checked; discarded bits are allowed.
pub trait CheckedShl<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Shifts by `rhs`, returning `None` for an out-of-range count.
    /// Discarded value bits do not cause failure; nonzero wrappers also reject zero results.
    fn checked_shl(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictShl<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Shifts by `rhs`, panicking for an out-of-range count in every build.
    /// Nonzero wrappers also panic if the shifted result is zero.
    fn strict_shl(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_shl must return Some for these operands.
pub trait UncheckedShl<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_shl(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
/// The shift count is reduced modulo the word width.
pub trait WrappingShl<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Shifts by `rhs` reduced modulo the representation width.
    /// Nonzero wrappers still reject a zero result.
    fn wrapping_shl(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
/// The flag reports an out-of-range count, not discarded bits.
pub trait OverflowingShl<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Returns the shift with a masked count and a flag indicating an out-of-range count.
    /// The flag does not report discarded value bits.
    fn overflowing_shl(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
/// Only the shift count is checked; discarded bits are allowed.
pub trait CheckedShr<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Shifts by `rhs`, returning `None` for an out-of-range count.
    /// Discarded value bits do not cause failure; nonzero wrappers also reject zero results.
    fn checked_shr(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictShr<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Shifts by `rhs`, panicking for an out-of-range count in every build.
    /// Nonzero wrappers also panic if the shifted result is zero.
    fn strict_shr(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_shr must return Some for these operands.
pub trait UncheckedShr<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_shr(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
/// The shift count is reduced modulo the word width.
pub trait WrappingShr<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Shifts by `rhs` reduced modulo the representation width.
    /// Nonzero wrappers still reject a zero result.
    fn wrapping_shr(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
/// The flag reports an out-of-range count, not discarded bits.
pub trait OverflowingShr<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Returns the shift with a masked count and a flag indicating an out-of-range count.
    /// The flag does not report discarded value bits.
    fn overflowing_shr(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedPow<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self` raised to `rhs`, returning `None` on overflow or invalid operands.
    fn checked_pow(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictPow<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self` raised to `rhs`, panicking on overflow or invalid operands.
    fn strict_pow(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_pow must return Some for these operands.
pub trait UncheckedPow<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_pow(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
pub trait WrappingPow<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self` raised to `rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_pow(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result clamped to the result type bounds on overflow.
pub trait SaturatingPow<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self` raised to `rhs`, clamping arithmetic overflow to the result bounds.
    fn saturating_pow(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
pub trait OverflowingPow<Rhs = u32>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `self` raised to `rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_pow(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedNeg: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `-self`, returning `None` on overflow or invalid operands.
    fn checked_neg(self) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictNeg: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `-self`, panicking on overflow or invalid operands.
    fn strict_neg(self) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_neg must return Some for these operands.
pub trait UncheckedNeg: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_neg(self) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
pub trait WrappingNeg: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `-self`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_neg(self) -> Self::Output;
}

/// Returns the result clamped to the result type bounds on overflow.
pub trait SaturatingNeg: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `-self`, clamping arithmetic overflow to the result bounds.
    fn saturating_neg(self) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
pub trait OverflowingNeg: Sized {
    /// Result of this operation.
    type Output;
    /// Computes `-self`, returning the wrapped result and an overflow flag.
    fn overflowing_neg(self) -> (Self::Output, bool);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedDivEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the Euclidean quotient of `self` and `rhs`, returning `None` on overflow or invalid operands.
    fn checked_div_euclid(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictDivEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the Euclidean quotient of `self` and `rhs`, panicking on overflow or invalid operands.
    fn strict_div_euclid(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_div_euclid must return Some for these operands.
pub trait UncheckedDivEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_div_euclid(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
/// A zero divisor panics.
pub trait WrappingDivEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the Euclidean quotient of `self` and `rhs`, wrapping arithmetic overflow according to the result representation.
    fn wrapping_div_euclid(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
/// A zero divisor panics.
pub trait OverflowingDivEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the Euclidean quotient of `self` and `rhs`, returning the wrapped result and an overflow flag.
    fn overflowing_div_euclid(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Euclidean quotient and remainder without checking validity.
///
/// # Safety
/// The divisor must be nonzero and signed MIN/-1 must be excluded.
pub trait UncheckedDivRemEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_div_rem_euclid(self, rhs: Rhs) -> (Self::Output, Self::Output);
}

/// Returns None on overflow or invalid operands.
pub trait CheckedRemEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the nonnegative Euclidean remainder, returning `None` on overflow or invalid operands.
    fn checked_rem_euclid(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Performs the operation, panicking on invalid operands or overflow in every build.
pub trait StrictRemEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the nonnegative Euclidean remainder, panicking on overflow or invalid operands.
    fn strict_rem_euclid(self, rhs: Rhs) -> Self::Output;
}

/// Performs the operation with caller-verified validity.
///
/// # Safety
/// checked_rem_euclid must return Some for these operands.
pub trait UncheckedRemEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_rem_euclid(self, rhs: Rhs) -> Self::Output;
}

/// Returns the result with modular wrapping on arithmetic overflow.
/// A zero divisor panics.
pub trait WrappingRemEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the nonnegative Euclidean remainder, wrapping arithmetic overflow according to the result representation.
    fn wrapping_rem_euclid(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped result and a flag indicating overflow.
/// A zero divisor panics.
pub trait OverflowingRemEuclid<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the nonnegative Euclidean remainder, returning the wrapped result and an overflow flag.
    fn overflowing_rem_euclid(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Returns None for a zero divisor or an unrepresentable quotient.
pub trait CheckedDivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward negative infinity, returning `None` on overflow or invalid operands.
    fn checked_div_floor(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Divides, panicking on invalid operands or overflow in every build.
pub trait DivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward negative infinity, using the operation's validity and overflow rules.
    fn div_floor(self, rhs: Rhs) -> Self::Output;
}

/// Divides with mandatory overflow and validity checks.
pub trait StrictDivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward negative infinity, panicking on overflow or invalid operands.
    fn strict_div_floor(self, rhs: Rhs) -> Self::Output;
}

/// Divides with caller-verified validity.
///
/// # Safety
/// checked_div_floor must return Some.
pub trait UncheckedDivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_div_floor(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped quotient and an overflow flag. Zero divisors and
/// inexact exact-division operands panic; they are not arithmetic overflow.
pub trait OverflowingDivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward negative infinity, returning the wrapped result and an overflow flag.
    fn overflowing_div_floor(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Wraps quotient overflow; invalid divisors and inexact division panic.
pub trait WrappingDivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward negative infinity, wrapping arithmetic overflow according to the result representation.
    fn wrapping_div_floor(self, rhs: Rhs) -> Self::Output;
}

/// Saturates quotient overflow; invalid divisors and inexact division panic.
pub trait SaturatingDivFloor<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward negative infinity, clamping arithmetic overflow to the result bounds.
    fn saturating_div_floor(self, rhs: Rhs) -> Self::Output;
}

/// Returns None for a zero divisor or an unrepresentable quotient.
pub trait CheckedDivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward positive infinity, returning `None` on overflow or invalid operands.
    fn checked_div_ceil(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Divides, panicking on invalid operands or overflow in every build.
pub trait DivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward positive infinity, using the operation's validity and overflow rules.
    fn div_ceil(self, rhs: Rhs) -> Self::Output;
}

/// Divides with mandatory overflow and validity checks.
pub trait StrictDivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward positive infinity, panicking on overflow or invalid operands.
    fn strict_div_ceil(self, rhs: Rhs) -> Self::Output;
}

/// Divides with caller-verified validity.
///
/// # Safety
/// checked_div_ceil must return Some.
pub trait UncheckedDivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_div_ceil(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped quotient and an overflow flag. Zero divisors and
/// inexact exact-division operands panic; they are not arithmetic overflow.
pub trait OverflowingDivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward positive infinity, returning the wrapped result and an overflow flag.
    fn overflowing_div_ceil(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Wraps quotient overflow; invalid divisors and inexact division panic.
pub trait WrappingDivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward positive infinity, wrapping arithmetic overflow according to the result representation.
    fn wrapping_div_ceil(self, rhs: Rhs) -> Self::Output;
}

/// Saturates quotient overflow; invalid divisors and inexact division panic.
pub trait SaturatingDivCeil<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient rounded toward positive infinity, clamping arithmetic overflow to the result bounds.
    fn saturating_div_ceil(self, rhs: Rhs) -> Self::Output;
}

/// Returns None for a zero divisor, overflow, or an inexact exact-division result.
pub trait CheckedDivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient only when division has no remainder, returning `None` on overflow or invalid operands.
    fn checked_div_exact(self, rhs: Rhs) -> Option<Self::Output>;
}

/// Divides, panicking on invalid operands or overflow in every build.
pub trait DivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient only when division has no remainder, using the operation's validity and overflow rules.
    fn div_exact(self, rhs: Rhs) -> Self::Output;
}

/// Divides with mandatory overflow and validity checks.
pub trait StrictDivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient only when division has no remainder, panicking on overflow or invalid operands.
    fn strict_div_exact(self, rhs: Rhs) -> Self::Output;
}

/// Divides with caller-verified validity.
///
/// # Safety
/// checked_div_exact must return Some, including exactness when required.
pub trait UncheckedDivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Performs this operation without validating its domain.
    ///
    /// # Safety
    /// The corresponding checked operation must succeed, including the
    /// nonzero-result requirement for nonzero implementations.
    unsafe fn unchecked_div_exact(self, rhs: Rhs) -> Self::Output;
}

/// Returns the wrapped quotient and an overflow flag. Zero divisors and
/// inexact exact-division operands panic; they are not arithmetic overflow.
pub trait OverflowingDivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient only when division has no remainder, returning the wrapped result and an overflow flag.
    fn overflowing_div_exact(self, rhs: Rhs) -> (Self::Output, bool);
}

/// Wraps quotient overflow; invalid divisors and inexact division panic.
pub trait WrappingDivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient only when division has no remainder, wrapping arithmetic overflow according to the result representation.
    fn wrapping_div_exact(self, rhs: Rhs) -> Self::Output;
}

/// Saturates quotient overflow; invalid divisors and inexact division panic.
pub trait SaturatingDivExact<Rhs = Self>: Sized {
    /// Result of this operation.
    type Output;
    /// Computes the quotient only when division has no remainder, clamping arithmetic overflow to the result bounds.
    fn saturating_div_exact(self, rhs: Rhs) -> Self::Output;
}
/// Clamps negation overflow to the appropriate primitive result bound.
macro_rules! saturating_neg_impl {
    ($ty:ty, $value:expr) => {
        if <$ty>::MIN == 0 {
            0
        } else {
            <$ty>::checked_neg($value).unwrap_or(<$ty>::MAX)
        }
    };
}
/// Implements same-signedness arithmetic policies for primitive signed/unsigned pairs.
macro_rules! impl_integer_ops { ($(($signed:ty,$unsigned:ty)),+ $(,)?) => {$(impl CarryingAdd<$signed> for $signed { type Output=Self;
#[inline]
fn carrying_add(self, rhs: Self, carry: bool) -> (Self, bool) {
            let (a, x) = self.overflowing_add(rhs);
            let (a, y) = a.overflowing_add(carry as Self);
            (a, if <$signed>::MIN == 0 { x | y } else { x != y })
        }
}
impl CheckedAdd<$signed> for $signed { type Output=Self;
#[inline]
fn checked_add(self, rhs: Self) -> Option<Self> {
            <$signed>::checked_add(self, rhs)
        }
}
impl StrictAdd<$signed> for $signed { type Output=Self;
#[inline]
fn strict_add(self, rhs: Self) -> Self {
        self.checked_add(rhs).expect("strict integer add failed")
    }
}
impl UncheckedAdd<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_add(self, rhs: Self) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$signed>::unchecked_add(self, rhs) }
        }
}
impl WrappingAdd<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_add(self, rhs: Self) -> Self {
            <$signed>::wrapping_add(self, rhs)
        }
}
impl SaturatingAdd<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_add(self, rhs: Self) -> Self {
            <$signed>::saturating_add(self, rhs)
        }
}
impl OverflowingAdd<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_add(self, rhs: Self) -> (Self, bool) {
            <$signed>::overflowing_add(self, rhs)
        }
}
impl BorrowingSub<$signed> for $signed { type Output=Self;
#[inline]
fn borrowing_sub(self, rhs: Self, borrow: bool) -> (Self, bool) {
            let (a, x) = self.overflowing_sub(rhs);
            let (a, y) = a.overflowing_sub(borrow as Self);
            (a, if <$signed>::MIN == 0 { x | y } else { x != y })
        }
}
impl CheckedSub<$signed> for $signed { type Output=Self;
#[inline]
fn checked_sub(self, rhs: Self) -> Option<Self> {
            <$signed>::checked_sub(self, rhs)
        }
}
impl StrictSub<$signed> for $signed { type Output=Self;
#[inline]
fn strict_sub(self, rhs: Self) -> Self {
        self.checked_sub(rhs).expect("strict integer sub failed")
    }
}
impl UncheckedSub<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_sub(self, rhs: Self) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$signed>::unchecked_sub(self, rhs) }
        }
}
impl WrappingSub<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_sub(self, rhs: Self) -> Self {
            <$signed>::wrapping_sub(self, rhs)
        }
}
impl SaturatingSub<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_sub(self, rhs: Self) -> Self {
            <$signed>::saturating_sub(self, rhs)
        }
}
impl OverflowingSub<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_sub(self, rhs: Self) -> (Self, bool) {
            <$signed>::overflowing_sub(self, rhs)
        }
}
impl CheckedMul<$signed> for $signed { type Output=Self;
#[inline]
fn checked_mul(self, rhs: Self) -> Option<Self> {
                    <$signed>::checked_mul(self, rhs)
                }
}
impl StrictMul<$signed> for $signed { type Output=Self;
#[inline]
fn strict_mul(self, rhs: Self) -> Self {
        self.checked_mul(rhs).expect("strict integer mul failed")
    }
}
impl UncheckedMul<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_mul(self, rhs: Self) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$signed>::unchecked_mul(self, rhs) }
        }
}
impl WrappingMul<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_mul(self, rhs: Self) -> Self {
                    <$signed>::wrapping_mul(self, rhs)
                }
}
impl SaturatingMul<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_mul(self, rhs: Self) -> Self {
                    <$signed>::saturating_mul(self, rhs)
                }
}
impl OverflowingMul<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_mul(self, rhs: Self) -> (Self, bool) {
                    <$signed>::overflowing_mul(self, rhs)
                }
}
impl CheckedDiv<$signed> for $signed { type Output=Self;
#[inline]
fn checked_div(self, rhs: Self) -> Option<Self> {
            <$signed>::checked_div(self, rhs)
        }
}
impl StrictDiv<$signed> for $signed { type Output=Self;
#[inline]
fn strict_div(self, rhs: Self) -> Self {
        self.checked_div(rhs).expect("strict integer div failed")
    }
}
impl UncheckedDiv<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_div(self, rhs: Self) -> Self {
            // SAFETY: excludes zero divisors and signed MIN/-1 overflow.
            unsafe {
                core::hint::assert_unchecked(
                    rhs != 0 && !(<$signed>::MIN != 0 && self == <$signed>::MIN && rhs == (-1i8 as $signed)),
                );
            }
            self / rhs
        }
}
impl WrappingDiv<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_div(self, rhs: Self) -> Self {
            <$signed>::wrapping_div(self, rhs)
        }
}
impl SaturatingDiv<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_div(self, rhs: Self) -> Self {
            <$signed>::saturating_div(self, rhs)
        }
}
impl OverflowingDiv<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_div(self, rhs: Self) -> (Self, bool) {
            <$signed>::overflowing_div(self, rhs)
        }
}
impl CheckedRem<$signed> for $signed { type Output=Self;
#[inline]
fn checked_rem(self, rhs: Self) -> Option<Self> {
            <$signed>::checked_rem(self, rhs)
        }
}
impl StrictRem<$signed> for $signed { type Output=Self;
#[inline]
fn strict_rem(self, rhs: Self) -> Self {
        self.checked_rem(rhs).expect("strict integer rem failed")
    }
}
impl UncheckedRem<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_rem(self, rhs: Self) -> Self {
            // SAFETY: excludes zero divisors and signed MIN/-1 overflow.
            unsafe {
                core::hint::assert_unchecked(
                    rhs != 0 && !(<$signed>::MIN != 0 && self == <$signed>::MIN && rhs == (-1i8 as $signed)),
                );
            }
            self % rhs
        }
}
impl WrappingRem<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_rem(self, rhs: Self) -> Self {
            <$signed>::wrapping_rem(self, rhs)
        }
}
impl OverflowingRem<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_rem(self, rhs: Self) -> (Self, bool) {
            <$signed>::overflowing_rem(self, rhs)
        }
}
impl CheckedShl<u32> for $signed { type Output=Self;
#[inline]
fn checked_shl(self, rhs: u32) -> Option<Self> {
            <$signed>::checked_shl(self, rhs)
        }
}
impl StrictShl<u32> for $signed { type Output=Self;
#[inline]
fn strict_shl(self, rhs: u32) -> Self {
        self.checked_shl(rhs).expect("strict integer shl failed")
    }
}
impl UncheckedShl<u32> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_shl(self, rhs: u32) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$signed>::unchecked_shl(self, rhs) }
        }
}
impl WrappingShl<u32> for $signed { type Output=Self;
#[inline]
fn wrapping_shl(self, rhs: u32) -> Self {
            <$signed>::wrapping_shl(self, rhs)
        }
}
impl OverflowingShl<u32> for $signed { type Output=Self;
#[inline]
fn overflowing_shl(self, rhs: u32) -> (Self, bool) {
            <$signed>::overflowing_shl(self, rhs)
        }
}
impl CheckedShr<u32> for $signed { type Output=Self;
#[inline]
fn checked_shr(self, rhs: u32) -> Option<Self> {
            <$signed>::checked_shr(self, rhs)
        }
}
impl StrictShr<u32> for $signed { type Output=Self;
#[inline]
fn strict_shr(self, rhs: u32) -> Self {
        self.checked_shr(rhs).expect("strict integer shr failed")
    }
}
impl UncheckedShr<u32> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_shr(self, rhs: u32) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$signed>::unchecked_shr(self, rhs) }
        }
}
impl WrappingShr<u32> for $signed { type Output=Self;
#[inline]
fn wrapping_shr(self, rhs: u32) -> Self {
            <$signed>::wrapping_shr(self, rhs)
        }
}
impl OverflowingShr<u32> for $signed { type Output=Self;
#[inline]
fn overflowing_shr(self, rhs: u32) -> (Self, bool) {
            <$signed>::overflowing_shr(self, rhs)
        }
}
impl CheckedPow<u32> for $signed { type Output=Self;
#[inline]
fn checked_pow(self, rhs: u32) -> Option<Self> {
            <$signed>::checked_pow(self, rhs)
        }
}
impl StrictPow<u32> for $signed { type Output=Self;
#[inline]
fn strict_pow(self, rhs: u32) -> Self {
        self.checked_pow(rhs).expect("strict integer pow failed")
    }
}
impl UncheckedPow<u32> for $signed { type Output=Self;
unsafe fn unchecked_pow(self, mut rhs: u32) -> Self {
        let mut base = self;
        let mut result = Self::ONE;
        while rhs != 0 {
            if rhs & 1 != 0 {
                result = unsafe { result.unchecked_mul(base) };
            }
            rhs >>= 1;
            if rhs != 0 {
                base = unsafe { base.unchecked_mul(base) };
            }
        }
        result
    }
}
impl WrappingPow<u32> for $signed { type Output=Self;
#[inline]
fn wrapping_pow(self, rhs: u32) -> Self {
            <$signed>::wrapping_pow(self, rhs)
        }
}
impl SaturatingPow<u32> for $signed { type Output=Self;
#[inline]
fn saturating_pow(self, rhs: u32) -> Self {
            <$signed>::saturating_pow(self, rhs)
        }
}
impl OverflowingPow<u32> for $signed { type Output=Self;
#[inline]
fn overflowing_pow(self, rhs: u32) -> (Self, bool) {
            <$signed>::overflowing_pow(self, rhs)
        }
}
impl CheckedNeg for $signed { type Output=Self;
#[inline]
fn checked_neg(self) -> Option<Self> {
            <$signed>::checked_neg(self)
        }
}
impl StrictNeg for $signed { type Output=Self;
#[inline]
fn strict_neg(self) -> Self {
        self.checked_neg().expect("strict integer neg failed")
    }
}
impl UncheckedNeg for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_neg(self) -> Self {
            // SAFETY: signed MIN and unsigned nonzero values are excluded.
            unsafe {
                core::hint::assert_unchecked(if <$signed>::MIN == 0 {
                    self == 0
                } else {
                    self != <$signed>::MIN
                });
            }
            self.wrapping_neg()
        }
}
impl WrappingNeg for $signed { type Output=Self;
#[inline]
fn wrapping_neg(self) -> Self {
            <$signed>::wrapping_neg(self)
        }
}
impl SaturatingNeg for $signed { type Output=Self;
#[inline]
fn saturating_neg(self) -> Self {
            saturating_neg_impl!($signed, self)
        }
}
impl OverflowingNeg for $signed { type Output=Self;
#[inline]
fn overflowing_neg(self) -> (Self, bool) {
            <$signed>::overflowing_neg(self)
        }
}
impl CheckedDivEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn checked_div_euclid(self, rhs: Self) -> Option<Self> {
            <$signed>::checked_div_euclid(self, rhs)
        }
}
impl StrictDivEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn strict_div_euclid(self, rhs: Self) -> Self {
        self.checked_div_euclid(rhs)
            .expect("strict integer div_euclid failed")
    }
}
impl UncheckedDivEuclid<$signed> for $signed { type Output=Self;
unsafe fn unchecked_div_euclid(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        let r = unsafe { self.unchecked_rem(rhs) };
        if r < Self::ZERO {
            if rhs > Self::ZERO {
                unsafe { q.unchecked_sub(Self::ONE) }
            } else {
                unsafe { q.unchecked_add(Self::ONE) }
            }
        } else {
            q
        }
    }
}
impl WrappingDivEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_div_euclid(self, rhs: Self) -> Self {
            <$signed>::wrapping_div_euclid(self, rhs)
        }
}
impl OverflowingDivEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_div_euclid(self, rhs: Self) -> (Self, bool) {
            <$signed>::overflowing_div_euclid(self, rhs)
        }
}
impl UncheckedDivRemEuclid<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_div_rem_euclid(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                self.unchecked_div_euclid(rhs),
                self.unchecked_rem_euclid(rhs),
            )
        }
    }
}
impl CheckedRemEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn checked_rem_euclid(self, rhs: Self) -> Option<Self> {
            <$signed>::checked_rem_euclid(self, rhs)
        }
}
impl StrictRemEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn strict_rem_euclid(self, rhs: Self) -> Self {
        self.checked_rem_euclid(rhs)
            .expect("strict integer rem_euclid failed")
    }
}
impl UncheckedRemEuclid<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_rem_euclid(self, rhs: Self) -> Self {
        let r = unsafe { self.unchecked_rem(rhs) };
        if r < Self::ZERO {
            if rhs > Self::ZERO {
                r.wrapping_add(rhs)
            } else {
                r.wrapping_sub(rhs)
            }
        } else {
            r
        }
    }
}
impl WrappingRemEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_rem_euclid(self, rhs: Self) -> Self {
            <$signed>::wrapping_rem_euclid(self, rhs)
        }
}
impl OverflowingRemEuclid<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_rem_euclid(self, rhs: Self) -> (Self, bool) {
            <$signed>::overflowing_rem_euclid(self, rhs)
        }
}
impl CheckedDivFloor<$signed> for $signed { type Output=Self;
#[inline]
fn checked_div_floor(self, rhs: Self) -> Option<Self> {
                    let q = self.checked_div(rhs)?;
                    let r = self % rhs;
                    Some(if r != 0 && (self < 0) != (rhs < 0) {
                        q - 1
                    } else {
                        q
                    })
                }
}
impl DivFloor<$signed> for $signed { type Output=Self;
#[inline]
fn div_floor(self, rhs: Self) -> Self {
        self.strict_div_floor(rhs)
    }
}
impl StrictDivFloor<$signed> for $signed { type Output=Self;
#[inline]
fn strict_div_floor(self, rhs: Self) -> Self {
        CheckedDivFloor::checked_div_floor(self,rhs)
            .expect("invalid integer division")
    }
}
impl UncheckedDivFloor<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_div_floor(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        let r = unsafe { self.unchecked_rem(rhs) };
        if r != Self::ZERO && (self < Self::ZERO) != (rhs < Self::ZERO) {
            unsafe { q.unchecked_sub(Self::ONE) }
        } else {
            q
        }
    }
}
impl OverflowingDivFloor<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_div_floor(self, rhs: Self) -> (Self, bool) {
                    assert!(rhs != 0, "division by zero");
                    if self == <$signed>::MIN && rhs == -1 {
                        return (self, true);
                    }
                    (
                        <Self as CheckedDivFloor>::checked_div_floor(self, rhs).expect("inexact integer division"),
                        false,
                    )
                }
}
impl WrappingDivFloor<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_div_floor(self, rhs: Self) -> Self {
        OverflowingDivFloor::overflowing_div_floor(self,rhs).0
    }
}
impl SaturatingDivFloor<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_div_floor(self, rhs: Self) -> Self {
                    let (q, overflow) = <Self as OverflowingDivFloor>::overflowing_div_floor(self, rhs);
                    if overflow {
                        <$signed>::MAX
                    } else {
                        q
                    }
                }
}
impl CheckedDivCeil<$signed> for $signed { type Output=Self;
#[inline]
fn checked_div_ceil(self, rhs: Self) -> Option<Self> {
                    let q = self.checked_div(rhs)?;
                    let r = self % rhs;
                    Some(if r != 0 && (self < 0) == (rhs < 0) {
                        q + 1
                    } else {
                        q
                    })
                }
}
impl DivCeil<$signed> for $signed { type Output=Self;
#[inline]
fn div_ceil(self, rhs: Self) -> Self {
        self.strict_div_ceil(rhs)
    }
}
impl StrictDivCeil<$signed> for $signed { type Output=Self;
#[inline]
fn strict_div_ceil(self, rhs: Self) -> Self {
        CheckedDivCeil::checked_div_ceil(self,rhs)
            .expect("invalid integer division")
    }
}
impl UncheckedDivCeil<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_div_ceil(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        let r = unsafe { self.unchecked_rem(rhs) };
        if r != Self::ZERO && (self < Self::ZERO) == (rhs < Self::ZERO) {
            unsafe { q.unchecked_add(Self::ONE) }
        } else {
            q
        }
    }
}
impl OverflowingDivCeil<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_div_ceil(self, rhs: Self) -> (Self, bool) {
                    assert!(rhs != 0, "division by zero");
                    if self == <$signed>::MIN && rhs == -1 {
                        return (self, true);
                    }
                    (
                        <Self as CheckedDivCeil>::checked_div_ceil(self, rhs).expect("inexact integer division"),
                        false,
                    )
                }
}
impl WrappingDivCeil<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_div_ceil(self, rhs: Self) -> Self {
        OverflowingDivCeil::overflowing_div_ceil(self,rhs).0
    }
}
impl SaturatingDivCeil<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_div_ceil(self, rhs: Self) -> Self {
                    let (q, overflow) = <Self as OverflowingDivCeil>::overflowing_div_ceil(self, rhs);
                    if overflow {
                        <$signed>::MAX
                    } else {
                        q
                    }
                }
}
impl CheckedDivExact<$signed> for $signed { type Output=Self;
#[inline]
fn checked_div_exact(self, rhs: Self) -> Option<Self> {
                    let q = self.checked_div(rhs)?;
                    let r = self % rhs;
                    if r == 0 { Some(q) } else { None }
                }
}
impl DivExact<$signed> for $signed { type Output=Self;
#[inline]
fn div_exact(self, rhs: Self) -> Self {
        self.strict_div_exact(rhs)
    }
}
impl StrictDivExact<$signed> for $signed { type Output=Self;
#[inline]
fn strict_div_exact(self, rhs: Self) -> Self {
        CheckedDivExact::checked_div_exact(self,rhs)
            .expect("invalid integer division")
    }
}
impl UncheckedDivExact<$signed> for $signed { type Output=Self;
#[inline]
unsafe fn unchecked_div_exact(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        unsafe {
            core::hint::assert_unchecked(self.unchecked_rem(rhs) == Self::ZERO);
        }
        q
    }
}
impl OverflowingDivExact<$signed> for $signed { type Output=Self;
#[inline]
fn overflowing_div_exact(self, rhs: Self) -> (Self, bool) {
                    assert!(rhs != 0, "division by zero");
                    if self == <$signed>::MIN && rhs == -1 {
                        return (self, true);
                    }
                    (
                        <Self as CheckedDivExact>::checked_div_exact(self, rhs).expect("inexact integer division"),
                        false,
                    )
                }
}
impl WrappingDivExact<$signed> for $signed { type Output=Self;
#[inline]
fn wrapping_div_exact(self, rhs: Self) -> Self {
        OverflowingDivExact::overflowing_div_exact(self,rhs).0
    }
}
impl SaturatingDivExact<$signed> for $signed { type Output=Self;
#[inline]
fn saturating_div_exact(self, rhs: Self) -> Self {
                    let (q, overflow) = <Self as OverflowingDivExact>::overflowing_div_exact(self, rhs);
                    if overflow {
                        <$signed>::MAX
                    } else {
                        q
                    }
                }
}
impl CarryingAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn carrying_add(self, rhs: Self, carry: bool) -> (Self, bool) {
            let (a, x) = self.overflowing_add(rhs);
            let (a, y) = a.overflowing_add(carry as Self);
            (a, if <$unsigned>::MIN == 0 { x | y } else { x != y })
        }
}
impl CheckedAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_add(self, rhs: Self) -> Option<Self> {
            <$unsigned>::checked_add(self, rhs)
        }
}
impl StrictAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_add(self, rhs: Self) -> Self {
        self.checked_add(rhs).expect("strict integer add failed")
    }
}
impl UncheckedAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_add(self, rhs: Self) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$unsigned>::unchecked_add(self, rhs) }
        }
}
impl WrappingAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_add(self, rhs: Self) -> Self {
            <$unsigned>::wrapping_add(self, rhs)
        }
}
impl SaturatingAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_add(self, rhs: Self) -> Self {
            <$unsigned>::saturating_add(self, rhs)
        }
}
impl OverflowingAdd<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_add(self, rhs: Self) -> (Self, bool) {
            <$unsigned>::overflowing_add(self, rhs)
        }
}
impl BorrowingSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn borrowing_sub(self, rhs: Self, borrow: bool) -> (Self, bool) {
            let (a, x) = self.overflowing_sub(rhs);
            let (a, y) = a.overflowing_sub(borrow as Self);
            (a, if <$unsigned>::MIN == 0 { x | y } else { x != y })
        }
}
impl CheckedSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_sub(self, rhs: Self) -> Option<Self> {
            <$unsigned>::checked_sub(self, rhs)
        }
}
impl StrictSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_sub(self, rhs: Self) -> Self {
        self.checked_sub(rhs).expect("strict integer sub failed")
    }
}
impl UncheckedSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_sub(self, rhs: Self) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$unsigned>::unchecked_sub(self, rhs) }
        }
}
impl WrappingSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_sub(self, rhs: Self) -> Self {
            <$unsigned>::wrapping_sub(self, rhs)
        }
}
impl SaturatingSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_sub(self, rhs: Self) -> Self {
            <$unsigned>::saturating_sub(self, rhs)
        }
}
impl OverflowingSub<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_sub(self, rhs: Self) -> (Self, bool) {
            <$unsigned>::overflowing_sub(self, rhs)
        }
}
impl CheckedMul<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_mul(self, rhs: Self) -> Option<Self> {
                    <$unsigned>::checked_mul(self, rhs)
                }
}
impl StrictMul<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_mul(self, rhs: Self) -> Self {
        self.checked_mul(rhs).expect("strict integer mul failed")
    }
}
impl UncheckedMul<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_mul(self, rhs: Self) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$unsigned>::unchecked_mul(self, rhs) }
        }
}
impl WrappingMul<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_mul(self, rhs: Self) -> Self {
                    <$unsigned>::wrapping_mul(self, rhs)
                }
}
impl SaturatingMul<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_mul(self, rhs: Self) -> Self {
                    <$unsigned>::saturating_mul(self, rhs)
                }
}
impl OverflowingMul<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_mul(self, rhs: Self) -> (Self, bool) {
                    <$unsigned>::overflowing_mul(self, rhs)
                }
}
impl CheckedDiv<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_div(self, rhs: Self) -> Option<Self> {
            <$unsigned>::checked_div(self, rhs)
        }
}
impl StrictDiv<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_div(self, rhs: Self) -> Self {
        self.checked_div(rhs).expect("strict integer div failed")
    }
}
impl UncheckedDiv<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_div(self, rhs: Self) -> Self {
            // SAFETY: excludes zero divisors and signed MIN/-1 overflow.
            unsafe {
                core::hint::assert_unchecked(
                    rhs != 0 && !(<$unsigned>::MIN != 0 && self == <$unsigned>::MIN && rhs == (-1i8 as $unsigned)),
                );
            }
            self / rhs
        }
}
impl WrappingDiv<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_div(self, rhs: Self) -> Self {
            <$unsigned>::wrapping_div(self, rhs)
        }
}
impl SaturatingDiv<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_div(self, rhs: Self) -> Self {
            <$unsigned>::saturating_div(self, rhs)
        }
}
impl OverflowingDiv<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_div(self, rhs: Self) -> (Self, bool) {
            <$unsigned>::overflowing_div(self, rhs)
        }
}
impl CheckedRem<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_rem(self, rhs: Self) -> Option<Self> {
            <$unsigned>::checked_rem(self, rhs)
        }
}
impl StrictRem<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_rem(self, rhs: Self) -> Self {
        self.checked_rem(rhs).expect("strict integer rem failed")
    }
}
impl UncheckedRem<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_rem(self, rhs: Self) -> Self {
            // SAFETY: excludes zero divisors and signed MIN/-1 overflow.
            unsafe {
                core::hint::assert_unchecked(
                    rhs != 0 && !(<$unsigned>::MIN != 0 && self == <$unsigned>::MIN && rhs == (-1i8 as $unsigned)),
                );
            }
            self % rhs
        }
}
impl WrappingRem<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_rem(self, rhs: Self) -> Self {
            <$unsigned>::wrapping_rem(self, rhs)
        }
}
impl OverflowingRem<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_rem(self, rhs: Self) -> (Self, bool) {
            <$unsigned>::overflowing_rem(self, rhs)
        }
}
impl CheckedShl<u32> for $unsigned { type Output=Self;
#[inline]
fn checked_shl(self, rhs: u32) -> Option<Self> {
            <$unsigned>::checked_shl(self, rhs)
        }
}
impl StrictShl<u32> for $unsigned { type Output=Self;
#[inline]
fn strict_shl(self, rhs: u32) -> Self {
        self.checked_shl(rhs).expect("strict integer shl failed")
    }
}
impl UncheckedShl<u32> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_shl(self, rhs: u32) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$unsigned>::unchecked_shl(self, rhs) }
        }
}
impl WrappingShl<u32> for $unsigned { type Output=Self;
#[inline]
fn wrapping_shl(self, rhs: u32) -> Self {
            <$unsigned>::wrapping_shl(self, rhs)
        }
}
impl OverflowingShl<u32> for $unsigned { type Output=Self;
#[inline]
fn overflowing_shl(self, rhs: u32) -> (Self, bool) {
            <$unsigned>::overflowing_shl(self, rhs)
        }
}
impl CheckedShr<u32> for $unsigned { type Output=Self;
#[inline]
fn checked_shr(self, rhs: u32) -> Option<Self> {
            <$unsigned>::checked_shr(self, rhs)
        }
}
impl StrictShr<u32> for $unsigned { type Output=Self;
#[inline]
fn strict_shr(self, rhs: u32) -> Self {
        self.checked_shr(rhs).expect("strict integer shr failed")
    }
}
impl UncheckedShr<u32> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_shr(self, rhs: u32) -> Self {
            // SAFETY: caller provides the primitive's representability/count precondition.
            unsafe { <$unsigned>::unchecked_shr(self, rhs) }
        }
}
impl WrappingShr<u32> for $unsigned { type Output=Self;
#[inline]
fn wrapping_shr(self, rhs: u32) -> Self {
            <$unsigned>::wrapping_shr(self, rhs)
        }
}
impl OverflowingShr<u32> for $unsigned { type Output=Self;
#[inline]
fn overflowing_shr(self, rhs: u32) -> (Self, bool) {
            <$unsigned>::overflowing_shr(self, rhs)
        }
}
impl CheckedPow<u32> for $unsigned { type Output=Self;
#[inline]
fn checked_pow(self, rhs: u32) -> Option<Self> {
            <$unsigned>::checked_pow(self, rhs)
        }
}
impl StrictPow<u32> for $unsigned { type Output=Self;
#[inline]
fn strict_pow(self, rhs: u32) -> Self {
        self.checked_pow(rhs).expect("strict integer pow failed")
    }
}
impl UncheckedPow<u32> for $unsigned { type Output=Self;
unsafe fn unchecked_pow(self, mut rhs: u32) -> Self {
        let mut base = self;
        let mut result = Self::ONE;
        while rhs != 0 {
            if rhs & 1 != 0 {
                result = unsafe { result.unchecked_mul(base) };
            }
            rhs >>= 1;
            if rhs != 0 {
                base = unsafe { base.unchecked_mul(base) };
            }
        }
        result
    }
}
impl WrappingPow<u32> for $unsigned { type Output=Self;
#[inline]
fn wrapping_pow(self, rhs: u32) -> Self {
            <$unsigned>::wrapping_pow(self, rhs)
        }
}
impl SaturatingPow<u32> for $unsigned { type Output=Self;
#[inline]
fn saturating_pow(self, rhs: u32) -> Self {
            <$unsigned>::saturating_pow(self, rhs)
        }
}
impl OverflowingPow<u32> for $unsigned { type Output=Self;
#[inline]
fn overflowing_pow(self, rhs: u32) -> (Self, bool) {
            <$unsigned>::overflowing_pow(self, rhs)
        }
}
impl CheckedNeg for $unsigned { type Output=Self;
#[inline]
fn checked_neg(self) -> Option<Self> {
            <$unsigned>::checked_neg(self)
        }
}
impl StrictNeg for $unsigned { type Output=Self;
#[inline]
fn strict_neg(self) -> Self {
        self.checked_neg().expect("strict integer neg failed")
    }
}
impl UncheckedNeg for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_neg(self) -> Self {
            // SAFETY: signed MIN and unsigned nonzero values are excluded.
            unsafe {
                core::hint::assert_unchecked(if <$unsigned>::MIN == 0 {
                    self == 0
                } else {
                    self != <$unsigned>::MIN
                });
            }
            self.wrapping_neg()
        }
}
impl WrappingNeg for $unsigned { type Output=Self;
#[inline]
fn wrapping_neg(self) -> Self {
            <$unsigned>::wrapping_neg(self)
        }
}
impl SaturatingNeg for $unsigned { type Output=Self;
#[inline]
fn saturating_neg(self) -> Self {
            saturating_neg_impl!($unsigned, self)
        }
}
impl OverflowingNeg for $unsigned { type Output=Self;
#[inline]
fn overflowing_neg(self) -> (Self, bool) {
            <$unsigned>::overflowing_neg(self)
        }
}
impl CheckedDivEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_div_euclid(self, rhs: Self) -> Option<Self> {
            <$unsigned>::checked_div_euclid(self, rhs)
        }
}
impl StrictDivEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_div_euclid(self, rhs: Self) -> Self {
        self.checked_div_euclid(rhs)
            .expect("strict integer div_euclid failed")
    }
}
impl UncheckedDivEuclid<$unsigned> for $unsigned { type Output=Self;
unsafe fn unchecked_div_euclid(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        let r = unsafe { self.unchecked_rem(rhs) };
        if r < Self::ZERO {
            if rhs > Self::ZERO {
                unsafe { q.unchecked_sub(Self::ONE) }
            } else {
                unsafe { q.unchecked_add(Self::ONE) }
            }
        } else {
            q
        }
    }
}
impl WrappingDivEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_div_euclid(self, rhs: Self) -> Self {
            <$unsigned>::wrapping_div_euclid(self, rhs)
        }
}
impl OverflowingDivEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_div_euclid(self, rhs: Self) -> (Self, bool) {
            <$unsigned>::overflowing_div_euclid(self, rhs)
        }
}
impl UncheckedDivRemEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_div_rem_euclid(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                self.unchecked_div_euclid(rhs),
                self.unchecked_rem_euclid(rhs),
            )
        }
    }
}
impl CheckedRemEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_rem_euclid(self, rhs: Self) -> Option<Self> {
            <$unsigned>::checked_rem_euclid(self, rhs)
        }
}
impl StrictRemEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_rem_euclid(self, rhs: Self) -> Self {
        self.checked_rem_euclid(rhs)
            .expect("strict integer rem_euclid failed")
    }
}
impl UncheckedRemEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_rem_euclid(self, rhs: Self) -> Self {
        let r = unsafe { self.unchecked_rem(rhs) };
        if r < Self::ZERO {
            if rhs > Self::ZERO {
                r.wrapping_add(rhs)
            } else {
                r.wrapping_sub(rhs)
            }
        } else {
            r
        }
    }
}
impl WrappingRemEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_rem_euclid(self, rhs: Self) -> Self {
            <$unsigned>::wrapping_rem_euclid(self, rhs)
        }
}
impl OverflowingRemEuclid<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_rem_euclid(self, rhs: Self) -> (Self, bool) {
            <$unsigned>::overflowing_rem_euclid(self, rhs)
        }
}
impl CheckedDivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_div_floor(self, rhs: Self) -> Option<Self> {
                    let q = self.checked_div(rhs)?;

                    Some(q)
                }
}
impl DivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn div_floor(self, rhs: Self) -> Self {
        self.strict_div_floor(rhs)
    }
}
impl StrictDivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_div_floor(self, rhs: Self) -> Self {
        CheckedDivFloor::checked_div_floor(self,rhs)
            .expect("invalid integer division")
    }
}
impl UncheckedDivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_div_floor(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        let r = unsafe { self.unchecked_rem(rhs) };
        if r != Self::ZERO && (self < Self::ZERO) != (rhs < Self::ZERO) {
            unsafe { q.unchecked_sub(Self::ONE) }
        } else {
            q
        }
    }
}
impl OverflowingDivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_div_floor(self, rhs: Self) -> (Self, bool) {
                    assert!(rhs != 0, "division by zero");

                    (
                        <Self as CheckedDivFloor>::checked_div_floor(self, rhs).expect("inexact integer division"),
                        false,
                    )
                }
}
impl WrappingDivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_div_floor(self, rhs: Self) -> Self {
        OverflowingDivFloor::overflowing_div_floor(self,rhs).0
    }
}
impl SaturatingDivFloor<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_div_floor(self, rhs: Self) -> Self {
                    let (q, overflow) = <Self as OverflowingDivFloor>::overflowing_div_floor(self, rhs);
                    if overflow {
                        <$unsigned>::MAX
                    } else {
                        q
                    }
                }
}
impl CheckedDivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_div_ceil(self, rhs: Self) -> Option<Self> {
                    let q = self.checked_div(rhs)?;
                    let r = self % rhs;
                    Some(if r != 0 { q + 1 } else { q })
                }
}
impl DivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn div_ceil(self, rhs: Self) -> Self {
        self.strict_div_ceil(rhs)
    }
}
impl StrictDivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_div_ceil(self, rhs: Self) -> Self {
        CheckedDivCeil::checked_div_ceil(self,rhs)
            .expect("invalid integer division")
    }
}
impl UncheckedDivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_div_ceil(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        let r = unsafe { self.unchecked_rem(rhs) };
        if r != Self::ZERO && (self < Self::ZERO) == (rhs < Self::ZERO) {
            unsafe { q.unchecked_add(Self::ONE) }
        } else {
            q
        }
    }
}
impl OverflowingDivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_div_ceil(self, rhs: Self) -> (Self, bool) {
                    assert!(rhs != 0, "division by zero");

                    (
                        <Self as CheckedDivCeil>::checked_div_ceil(self, rhs).expect("inexact integer division"),
                        false,
                    )
                }
}
impl WrappingDivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_div_ceil(self, rhs: Self) -> Self {
        OverflowingDivCeil::overflowing_div_ceil(self,rhs).0
    }
}
impl SaturatingDivCeil<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_div_ceil(self, rhs: Self) -> Self {
                    let (q, overflow) = <Self as OverflowingDivCeil>::overflowing_div_ceil(self, rhs);
                    if overflow {
                        <$unsigned>::MAX
                    } else {
                        q
                    }
                }
}
impl CheckedDivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn checked_div_exact(self, rhs: Self) -> Option<Self> {
                    let q = self.checked_div(rhs)?;
                    let r = self % rhs;
                    if r == 0 { Some(q) } else { None }
                }
}
impl DivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn div_exact(self, rhs: Self) -> Self {
        self.strict_div_exact(rhs)
    }
}
impl StrictDivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn strict_div_exact(self, rhs: Self) -> Self {
        CheckedDivExact::checked_div_exact(self,rhs)
            .expect("invalid integer division")
    }
}
impl UncheckedDivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
unsafe fn unchecked_div_exact(self, rhs: Self) -> Self {
        let q = unsafe { self.unchecked_div(rhs) };
        unsafe {
            core::hint::assert_unchecked(self.unchecked_rem(rhs) == Self::ZERO);
        }
        q
    }
}
impl OverflowingDivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn overflowing_div_exact(self, rhs: Self) -> (Self, bool) {
                    assert!(rhs != 0, "division by zero");

                    (
                        <Self as CheckedDivExact>::checked_div_exact(self, rhs).expect("inexact integer division"),
                        false,
                    )
                }
}
impl WrappingDivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn wrapping_div_exact(self, rhs: Self) -> Self {
        OverflowingDivExact::overflowing_div_exact(self,rhs).0
    }
}
impl SaturatingDivExact<$unsigned> for $unsigned { type Output=Self;
#[inline]
fn saturating_div_exact(self, rhs: Self) -> Self {
                    let (q, overflow) = <Self as OverflowingDivExact>::overflowing_div_exact(self, rhs);
                    if overflow {
                        <$unsigned>::MAX
                    } else {
                        q
                    }
                }
}
impl Midpoint for $signed {                #[inline] fn midpoint(self, other: Self) -> Self {
                    <$signed>::midpoint(self, other)
                }}
impl Midpoint for $unsigned {                #[inline] fn midpoint(self, other: Self) -> Self {
                    <$unsigned>::midpoint(self, other)
                }})+};}
impl_integer_ops!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize)
);

/// Extended multiplication returning the low and high representation words.
pub trait WideningMul<Rhs = Self>: Sized {
    /// Low word type.
    type Low;
    /// High word type.
    type High;
    /// Computes the full product, including carry/add operands when present.
    fn widening_mul(self, rhs: Rhs) -> (Self::Low, Self::High);
}

/// Extended multiplication returning the low and high representation words.
pub trait CarryingMul<Rhs = Self>: Sized {
    /// Low word type.
    type Low;
    /// High word type.
    type High;
    /// Computes the full product, including carry/add operands when present.
    fn carrying_mul(self, rhs: Rhs, carry: Self) -> (Self::Low, Self::High);
}

/// Extended multiplication returning the low and high representation words.
pub trait CarryingMulAdd<Rhs = Self>: Sized {
    /// Low word type.
    type Low;
    /// High word type.
    type High;
    /// Computes the full product, including carry/add operands when present.
    fn carrying_mul_add(self, rhs: Rhs, carry: Self, add: Self) -> (Self::Low, Self::High);
}

/// Implements mixed-signedness arithmetic and extended multiplication for matching widths.
macro_rules! impl_family_ops { ($(($signed:ty,$unsigned:ty)),+ $(,)?)=>{$(impl CarryingAdd<$unsigned> for $signed {type Output=Self;#[inline] fn carrying_add(self, rhs: $unsigned, carry: bool) -> (Self, bool) {
                    let (a, x) = <$signed>::overflowing_add_unsigned(self, rhs);
                    let (a, y) = <$signed>::overflowing_add(a, carry as Self);
                    (a, x | y)
                }}
impl CheckedAdd<$unsigned> for $signed {type Output=Self;#[inline] fn checked_add(self, rhs: $unsigned) -> Option<Self> {
                    <$signed>::checked_add_unsigned(self, rhs)
                }}
impl StrictAdd<$unsigned> for $signed {type Output=Self;#[inline] fn strict_add(self, rhs: $unsigned) -> Self {
        self.checked_add_unsigned(rhs)
            .expect("strict integer add failed")
    }}
impl UncheckedAdd<$unsigned> for $signed {type Output=Self;#[inline] unsafe fn unchecked_add(self, rhs: $unsigned) -> Self {
        let (result, overflow) = self.overflowing_add_unsigned(rhs);
        // SAFETY: caller guarantees mathematical representability.
        unsafe {
            core::hint::assert_unchecked(!overflow);
        }
        result
    }}
impl WrappingAdd<$unsigned> for $signed {type Output=Self;#[inline] fn wrapping_add(self, rhs: $unsigned) -> Self {
                    <$signed>::wrapping_add_unsigned(self, rhs)
                }}
impl SaturatingAdd<$unsigned> for $signed {type Output=Self;#[inline] fn saturating_add(self, rhs: $unsigned) -> Self {
                    <$signed>::saturating_add_unsigned(self, rhs)
                }}
impl OverflowingAdd<$unsigned> for $signed {type Output=Self;#[inline] fn overflowing_add(self, rhs: $unsigned) -> (Self, bool) {
                    <$signed>::overflowing_add_unsigned(self, rhs)
                }}
impl BorrowingSub<$unsigned> for $signed {type Output=Self;#[inline] fn borrowing_sub(self, rhs: $unsigned, borrow: bool) -> (Self, bool) {
                    let (a, x) = <$signed>::overflowing_sub_unsigned(self, rhs);
                    let (a, y) = <$signed>::overflowing_sub(a, borrow as Self);
                    (a, x | y)
                }}
impl CheckedSub<$unsigned> for $signed {type Output=Self;#[inline] fn checked_sub(self, rhs: $unsigned) -> Option<Self> {
                    <$signed>::checked_sub_unsigned(self, rhs)
                }}
impl StrictSub<$unsigned> for $signed {type Output=Self;#[inline] fn strict_sub(self, rhs: $unsigned) -> Self {
        self.checked_sub_unsigned(rhs)
            .expect("strict integer sub failed")
    }}
impl UncheckedSub<$unsigned> for $signed {type Output=Self;#[inline] unsafe fn unchecked_sub(self, rhs: $unsigned) -> Self {
        let (result, overflow) = self.overflowing_sub_unsigned(rhs);
        // SAFETY: caller guarantees mathematical representability.
        unsafe {
            core::hint::assert_unchecked(!overflow);
        }
        result
    }}
impl WrappingSub<$unsigned> for $signed {type Output=Self;#[inline] fn wrapping_sub(self, rhs: $unsigned) -> Self {
                    <$signed>::wrapping_sub_unsigned(self, rhs)
                }}
impl SaturatingSub<$unsigned> for $signed {type Output=Self;#[inline] fn saturating_sub(self, rhs: $unsigned) -> Self {
                    <$signed>::saturating_sub_unsigned(self, rhs)
                }}
impl OverflowingSub<$unsigned> for $signed {type Output=Self;#[inline] fn overflowing_sub(self, rhs: $unsigned) -> (Self, bool) {
                    <$signed>::overflowing_sub_unsigned(self, rhs)
                }}
impl WideningMul for $signed {type Low=$unsigned;type High=Self;#[inline] fn widening_mul(self, rhs: Self) -> ($unsigned, Self) {
                    CarryingMul::carrying_mul(self, rhs, 0)
                }}
impl CarryingMul for $signed {type Low=$unsigned;type High=Self;fn carrying_mul(self, rhs: Self, carry: Self) -> ($unsigned, Self) {
                    let (low, high) = <$unsigned>::carrying_mul(
                        self as $unsigned,
                        rhs as $unsigned,
                        0,
                    );
                    let mut high = high as Self;
                    if self < 0 {
                        high = high.wrapping_sub(rhs);
                    }
                    if rhs < 0 {
                        high = high.wrapping_sub(self);
                    }
                    let (low, out) = low.overflowing_add(carry as $unsigned);
                    if carry < 0 {
                        high = high.wrapping_sub(1);
                    }
                    (low, high.wrapping_add(out as Self))
                }}
impl CarryingMulAdd for $signed {type Low=$unsigned;type High=Self;#[inline] fn carrying_mul_add(self, rhs: Self, carry: Self, add: Self) -> ($unsigned, Self) {
                    let (low, mut high) = CarryingMul::carrying_mul(self, rhs, carry);
                    let (low, out) = low.overflowing_add(add as $unsigned);
                    if add < 0 {
                        high = high.wrapping_sub(1);
                    }
                    (low, high.wrapping_add(out as Self))
                }}
impl CarryingAdd<$signed> for $unsigned {type Output=Self;#[inline] fn carrying_add(self, rhs: $signed, carry: bool) -> (Self, bool) {
                    let (a, x) = <$unsigned>::overflowing_add_signed(self, rhs);
                    let (a, y) = <$unsigned>::overflowing_add(a, carry as Self);
                    (a, if rhs < 0 { x != y } else { x | y })
                }}
impl CheckedAdd<$signed> for $unsigned {type Output=Self;#[inline] fn checked_add(self, rhs: $signed) -> Option<Self> {
                    <$unsigned>::checked_add_signed(self, rhs)
                }}
impl StrictAdd<$signed> for $unsigned {type Output=Self;#[inline] fn strict_add(self, rhs: $signed) -> Self {
        self.checked_add_signed(rhs)
            .expect("strict integer add failed")
    }}
impl UncheckedAdd<$signed> for $unsigned {type Output=Self;#[inline] unsafe fn unchecked_add(self, rhs: $signed) -> Self {
        let (result, overflow) = self.overflowing_add_signed(rhs);
        // SAFETY: caller guarantees mathematical representability.
        unsafe {
            core::hint::assert_unchecked(!overflow);
        }
        result
    }}
impl WrappingAdd<$signed> for $unsigned {type Output=Self;#[inline] fn wrapping_add(self, rhs: $signed) -> Self {
                    <$unsigned>::wrapping_add_signed(self, rhs)
                }}
impl SaturatingAdd<$signed> for $unsigned {type Output=Self;#[inline] fn saturating_add(self, rhs: $signed) -> Self {
                    <$unsigned>::saturating_add_signed(self, rhs)
                }}
impl OverflowingAdd<$signed> for $unsigned {type Output=Self;#[inline] fn overflowing_add(self, rhs: $signed) -> (Self, bool) {
                    <$unsigned>::overflowing_add_signed(self, rhs)
                }}
impl BorrowingSub<$signed> for $unsigned {type Output=Self;#[inline] fn borrowing_sub(self, rhs: $signed, borrow: bool) -> (Self, bool) {
                    let (a, x) = <$unsigned>::overflowing_sub_signed(self, rhs);
                    let (a, y) = <$unsigned>::overflowing_sub(a, borrow as Self);
                    (a, if rhs < 0 { x != y } else { x | y })
                }}
impl CheckedSub<$signed> for $unsigned {type Output=Self;#[inline] fn checked_sub(self, rhs: $signed) -> Option<Self> {
                    <$unsigned>::checked_sub_signed(self, rhs)
                }}
impl StrictSub<$signed> for $unsigned {type Output=Self;#[inline] fn strict_sub(self, rhs: $signed) -> Self {
        self.checked_sub_signed(rhs)
            .expect("strict integer sub failed")
    }}
impl UncheckedSub<$signed> for $unsigned {type Output=Self;#[inline] unsafe fn unchecked_sub(self, rhs: $signed) -> Self {
        let (result, overflow) = self.overflowing_sub_signed(rhs);
        // SAFETY: caller guarantees mathematical representability.
        unsafe {
            core::hint::assert_unchecked(!overflow);
        }
        result
    }}
impl WrappingSub<$signed> for $unsigned {type Output=Self;#[inline] fn wrapping_sub(self, rhs: $signed) -> Self {
                    <$unsigned>::wrapping_sub_signed(self, rhs)
                }}
impl SaturatingSub<$signed> for $unsigned {type Output=Self;#[inline] fn saturating_sub(self, rhs: $signed) -> Self {
                    <$unsigned>::saturating_sub_signed(self, rhs)
                }}
impl OverflowingSub<$signed> for $unsigned {type Output=Self;#[inline] fn overflowing_sub(self, rhs: $signed) -> (Self, bool) {
                    <$unsigned>::overflowing_sub_signed(self, rhs)
                }}
impl WideningMul for $unsigned {type Low=$unsigned;type High=Self;#[inline] fn widening_mul(self, rhs: Self) -> ($unsigned, Self) {
                    CarryingMul::carrying_mul(self, rhs, 0)
                }}
impl CarryingMul for $unsigned {type Low=$unsigned;type High=Self;#[inline] fn carrying_mul(self, rhs: Self, carry: Self) -> (Self, Self) {
                    <$unsigned>::carrying_mul(self, rhs, carry)
                }}
impl CarryingMulAdd for $unsigned {type Low=$unsigned;type High=Self;#[inline] fn carrying_mul_add(self, rhs: Self, carry: Self, add: Self) -> (Self, Self) {
                    <$unsigned>::carrying_mul_add(self, rhs, carry, add)
                }})+};}
impl_family_ops!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize)
);

/// Next power of two with an explicitly selected validity policy.
pub trait NextPowerOfTwo: Sized {
    /// Result type.
    type Output;
    /// Returns the least power of two at least as large as self; zero maps to one.
    /// Overflow follows the primitive integer overflow-check setting.
    fn next_power_of_two(self) -> Self::Output;
}

/// Next power of two with an explicitly selected validity policy.
pub trait CheckedNextPowerOfTwo: Sized {
    /// Result type.
    type Output;
    /// Returns None if the next power of two is not representable.
    fn checked_next_power_of_two(self) -> Option<Self::Output>;
}

/// Next power of two with an explicitly selected validity policy.
pub trait WrappingNextPowerOfTwo: Sized {
    /// Result type.
    type Output;
    /// Returns the next power of two, wrapping overflow to zero.
    fn wrapping_next_power_of_two(self) -> Self::Output;
}

/// Next power of two with an explicitly selected validity policy.
pub trait UncheckedNextPowerOfTwo: Sized {
    /// Result type.
    type Output;
    /// Returns the next power of two without validating representability.
    ///
    /// # Safety
    /// The mathematical next power of two must fit in Self.
    unsafe fn unchecked_next_power_of_two(self) -> Self::Output;
}

/// Implements next-power-of-two operations with checked, wrapping, and unchecked policies.
macro_rules! impl_next_power {($($unsigned:ty),+) => {$(impl NextPowerOfTwo for $unsigned {type Output=Self;#[inline] fn next_power_of_two(self) -> Self {
                    <$unsigned>::next_power_of_two(self)
                }}
impl CheckedNextPowerOfTwo for $unsigned {type Output=Self;#[inline] fn checked_next_power_of_two(self) -> Option<Self> {
                    <$unsigned>::checked_next_power_of_two(self)
                }}
impl WrappingNextPowerOfTwo for $unsigned {type Output=Self;#[inline] fn wrapping_next_power_of_two(self) -> Self {
                    <$unsigned>::checked_next_power_of_two(self).unwrap_or(0)
                }}
impl UncheckedNextPowerOfTwo for $unsigned {type Output=Self;#[inline] unsafe fn unchecked_next_power_of_two(self) -> Self {
        if self <= Self::ONE {
            return Self::ONE;
        }
        let shift = BitPositions::bit_width(self.wrapping_sub(Self::ONE));
        unsafe { Self::ONE.unchecked_shl(shift) }
    }})+};}
impl_next_power!(u8, u16, u32, u64, u128, usize);
