//! Generic rational arithmetic with explicit deferred normalization.
use crate::{
    num::{
        identity::{AdditiveIdentity, MultiplicativeIdentity},
        int::{SignedInt, ZeroableInt},
        nonzero::ZeroError,
        wide::Wide,
    },
    ops::{
        CheckedAdd, CheckedDiv, CheckedDivCeil, CheckedDivEuclid, CheckedDivExact, CheckedDivFloor,
        CheckedMul, CheckedNeg, CheckedPow, CheckedRem, CheckedRemEuclid, CheckedSub, DivCeil,
        DivExact, DivFloor, Gcd, OverflowingAdd, OverflowingSub, StrictAdd, StrictDiv,
        StrictDivCeil, StrictDivEuclid, StrictDivExact, StrictDivFloor, StrictMul, StrictNeg,
        StrictPow, StrictRem, StrictRemEuclid, StrictSub, WrappingNeg, WrappingShl, WrappingShr,
        WrappingSub,
        abs::{Abs, CheckedAbs, StrictAbs, UnsignedAbs},
        bits::BitCount,
        euclid::Euclid,
        inv::Inv,
        pow::Pow,
        sign::Signed,
    },
};

use core::{
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    ops::*,
};

/// A fraction with an integer numerator and a nonzero unsigned denominator.
///
/// `new` stores the supplied fraction. Ordinary arithmetic preserves unreduced
/// results when they fit and reduces only when needed to avoid representational
/// overflow. Call [`normalized`](Self::normalized) or [`normalize`](Self::normalize)
/// to request a reduced representation. Comparisons and hashing use mathematical
/// values, including for unreduced fractions.
#[derive(Debug, Clone, Copy)]
pub struct Rational<T: ZeroableInt> {
    /// Signed or unsigned numerator; arithmetic may preserve an unreduced representation.
    numer: T,
    /// Strictly positive denominator stored in the unsigned nonzero counterpart.
    denom: <T::Unsigned as ZeroableInt>::NonZero,
}
impl<T: ZeroableInt> Rational<T> {
    /// Returns the stored numerator.
    #[inline]
    pub fn numer(self) -> T {
        self.numer
    }
    /// Returns the stored nonzero denominator.
    #[inline]
    pub fn denom(self) -> <T::Unsigned as ZeroableInt>::NonZero {
        self.denom
    }
    /// Returns the stored numerator and denominator without reduction.
    #[inline]
    pub fn into_parts(self) -> (T, <T::Unsigned as ZeroableInt>::NonZero) {
        (self.numer, self.denom)
    }
    /// Returns the underlying nonzero denominator as its unsigned integer value.
    #[inline]
    fn denominator_value(self) -> T::Unsigned {
        self.denom.into()
    }
    /// Computes the unsigned magnitude, including the signed minimum value.
    fn unsigned_magnitude(value: T) -> T::Unsigned
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        let mut bits = if value < T::ZERO {
            value.wrapping_neg()
        } else {
            value
        };
        let mut out = T::Unsigned::ZERO;
        while bits != T::ZERO {
            let i = bits.trailing_zeros();
            out = out | T::Unsigned::ONE.wrapping_shl(i);
            bits = bits & bits.wrapping_sub(T::ONE);
        }
        out
    }
    /// Returns the magnitude of the numerator without changing the stored fraction.
    #[inline]
    fn magnitude(self) -> T::Unsigned
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        Self::unsigned_magnitude(self.numer)
    }
    /// Reports whether the numerator is negative; unsigned representations are never negative.
    #[inline]
    fn negative(self) -> bool {
        self.numer < T::ZERO
    }
    /// Restores a numerator sign, returning `None` if the signed magnitude does not fit.
    fn from_magnitude(negative: bool, mut magnitude: T::Unsigned) -> Option<T>
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let limit = if negative {
            Self::unsigned_magnitude(T::MIN)
        } else {
            Self::unsigned_magnitude(T::MAX)
        };
        if magnitude > limit {
            return None;
        }
        let mut numer = T::ZERO;
        while magnitude != T::Unsigned::ZERO {
            let i = magnitude.trailing_zeros();
            numer = numer | T::ONE.wrapping_shl(i);
            magnitude = magnitude & magnitude.wrapping_sub(T::Unsigned::ONE);
        }
        Some(if negative {
            numer.wrapping_neg()
        } else {
            numer
        })
    }
    /// Constructs without reduction when both wide components fit and the denominator is nonzero.
    #[inline]
    fn from_wide(
        negative: bool,
        numer: Wide<T::Unsigned, 3>,
        denom: Wide<T::Unsigned, 3>,
    ) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Some(Self {
            numer: Self::from_magnitude(negative, numer.to_word()?)?,
            denom: denom.to_word()?.make_nonzero()?,
        })
    }
    /// Reduces wide components by their GCD before checking representability.
    #[inline]
    fn reduced_wide(
        negative: bool,
        numer: Wide<T::Unsigned, 3>,
        denom: Wide<T::Unsigned, 3>,
    ) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        if denom.is_zero() {
            return None;
        }
        if numer.is_zero() {
            return Some(Self::ZERO);
        }
        let divisor = numer.gcd(denom);
        Self::from_wide(negative, numer.div_rem(divisor).0, denom.div_rem(divisor).0)
    }
    /// Preserves an unreduced result when it fits, otherwise tries GCD reduction.
    #[inline]
    fn fit_or_reduce(
        negative: bool,
        numer: Wide<T::Unsigned, 3>,
        denom: Wide<T::Unsigned, 3>,
    ) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::from_wide(negative, numer, denom)
            .or_else(|| Self::reduced_wide(negative, numer, denom))
    }
    /// Validates the denominator and stores the supplied fraction without reduction.
    #[inline]
    pub fn new(numer: T, denom: T::Unsigned) -> Option<Self> {
        Some(Self {
            numer,
            denom: denom.make_nonzero()?,
        })
    }
    /// Stores the supplied fraction without checking its denominator or reducing it.
    ///
    /// # Safety
    /// The denominator must be nonzero.
    #[inline]
    pub unsafe fn new_unchecked(numer: T, denom: T::Unsigned) -> Self {
        Self {
            numer,
            denom: unsafe { denom.make_nonzero_unchecked() },
        }
    }
    /// Stores the supplied fraction, panicking if its denominator is zero.
    #[inline]
    pub fn new_strict(numer: T, denom: T::Unsigned) -> Self {
        Self::new(numer, denom).expect("zero rational denominator")
    }
    /// Represents an integer with denominator one.
    #[inline]
    pub const fn from_int(numer: T) -> Self {
        Self {
            numer,
            denom: <<T::Unsigned as ZeroableInt>::NonZero as MultiplicativeIdentity>::ONE,
        }
    }
    /// Returns whether the stored numerator and denominator are coprime.
    #[inline]
    pub fn is_normalized(self) -> bool
    where
        T::ZeroableUnsigned:
            Gcd<Output = T::ZeroableUnsigned> + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        Gcd::gcd(self.magnitude(), self.denominator_value()) == T::Unsigned::ONE
    }
    /// Reduces this fraction, canonicalizing zero to 0/1.
    pub fn normalized(self) -> Self
    where
        T::ZeroableUnsigned: Gcd<Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let divisor = Gcd::gcd(self.magnitude(), self.denominator_value());
        let numer = Self::from_magnitude(self.negative(), self.magnitude() / divisor)
            .expect("reduction cannot overflow");
        Self {
            numer,
            denom: (self.denominator_value() / divisor)
                .make_nonzero()
                .expect("positive reduced denominator"),
        }
    }
    /// Reduces this fraction in place.
    #[inline]
    pub fn normalize(&mut self)
    where
        T::ZeroableUnsigned: Gcd<Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        *self = self.normalized();
    }
    /// Returns the exact integer quotient, or None for a nonintegral value.
    /// Works for both reduced and unreduced fractions.
    #[inline]
    pub fn to_int(self) -> Option<T>
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let d = self.denominator_value();
        let magnitude = self.magnitude();
        if magnitude % d != T::Unsigned::ZERO {
            None
        } else {
            Self::from_magnitude(self.negative(), magnitude / d)
        }
    }
    /// Exact integer conversion for an already normalized fraction.
    /// The caller must normalize first; debug builds check this precondition.
    #[inline]
    pub fn to_int_normalized(self) -> Option<T>
    where
        T::ZeroableUnsigned:
            Gcd<Output = T::ZeroableUnsigned> + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        debug_assert!(self.is_normalized());
        if self.denom.is_one() {
            Some(self.numer)
        } else {
            None
        }
    }
    /// Returns the integer quotient rounded toward zero.
    #[inline]
    pub fn trunc_to_int(self) -> T
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::from_magnitude(self.negative(), self.magnitude() / self.denominator_value())
            .expect("integer part fits numerator")
    }
    /// Returns the integer part as a rational.
    #[inline]
    pub fn trunc(self) -> Self
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::from_int(self.trunc_to_int())
    }
    /// Fractional part with the dividend's sign, preserving the denominator when possible.
    #[inline]
    pub fn fract(self) -> Self
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.fract_unnormalized()
    }
    /// Fractional part without reducing the stored result.
    #[inline]
    pub fn fract_unnormalized(self) -> Self
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::new_strict(
            Self::from_magnitude(self.negative(), self.magnitude() % self.denominator_value())
                .unwrap(),
            self.denominator_value(),
        )
    }
    // Cross-multiplies magnitudes; callers handle the numerator signs separately.
    /// Forms cross-products of numerators and opposite denominators without losing precision.
    #[inline]
    fn cross_magnitudes(self, rhs: Self) -> (Wide<T::Unsigned, 3>, Wide<T::Unsigned, 3>)
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        (
            Wide::product(self.magnitude(), rhs.denominator_value()),
            Wide::product(rhs.magnitude(), self.denominator_value()),
        )
    }
    /// Returns the two cross-products a*d and c*b for a/b and c/d.
    /// Panics if either product cannot fit the numerator type.
    #[inline]
    pub fn cross_products(self, rhs: Self) -> (T, T)
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_cross_products(rhs)
            .expect("rational cross-product overflow")
    }
    /// Returns the two signed cross-products, or None on numerator overflow.
    #[inline]
    pub fn checked_cross_products(self, rhs: Self) -> Option<(T, T)>
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (a, b) = self.cross_magnitudes(rhs);
        Some((
            Self::from_magnitude(self.negative(), a.to_word()?)?,
            Self::from_magnitude(rhs.negative(), b.to_word()?)?,
        ))
    }
    /// Combines two magnitudes and their signs into a sign and nonnegative sum magnitude.
    #[inline]
    fn signed_sum(
        left: Wide<T::Unsigned, 3>,
        left_negative: bool,
        right: Wide<T::Unsigned, 3>,
        right_negative: bool,
    ) -> (bool, Wide<T::Unsigned, 3>)
    where
        T::ZeroableUnsigned: OverflowingSub<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
    {
        if left_negative == right_negative {
            (left_negative, left.add(right))
        } else if left >= right {
            (left_negative, left.sub(right))
        } else {
            (right_negative, right.sub(left))
        }
    }
    /// Checked addition, reducing only if the unreduced result does not fit.
    pub fn checked_add(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (left, right) = self.cross_magnitudes(rhs);
        let denom = Wide::product(self.denominator_value(), rhs.denominator_value());
        let (negative, numer) = Self::signed_sum(left, self.negative(), right, rhs.negative());
        Self::fit_or_reduce(negative, numer, denom)
    }
    /// Checked addition without reducing the result.
    pub fn checked_add_unnormalized(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (left, right) = self.cross_magnitudes(rhs);
        let denom = Wide::product(self.denominator_value(), rhs.denominator_value());
        let (negative, numer) = Self::signed_sum(left, self.negative(), right, rhs.negative());
        Self::from_wide(negative, numer, denom)
    }
    /// Checked subtraction, reducing only if the unreduced result does not fit.
    pub fn checked_sub(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (left, right) = self.cross_magnitudes(rhs);
        let denom = Wide::product(self.denominator_value(), rhs.denominator_value());
        let (negative, numer) = Self::signed_sum(left, self.negative(), right, !rhs.negative());
        Self::fit_or_reduce(negative, numer, denom)
    }
    /// Checked subtraction without reducing the result.
    pub fn checked_sub_unnormalized(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (left, right) = self.cross_magnitudes(rhs);
        let denom = Wide::product(self.denominator_value(), rhs.denominator_value());
        let (negative, numer) = Self::signed_sum(left, self.negative(), right, !rhs.negative());
        Self::from_wide(negative, numer, denom)
    }
    /// Checked multiplication, reducing only if the unreduced result does not fit.
    #[inline]
    pub fn checked_mul(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::fit_or_reduce(
            self.negative() != rhs.negative(),
            Wide::product(self.magnitude(), rhs.magnitude()),
            Wide::product(self.denominator_value(), rhs.denominator_value()),
        )
    }
    /// Checked mul operation without reduction; None means a zero divisor or representational overflow.
    #[inline]
    pub fn checked_mul_unnormalized(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::from_wide(
            self.negative() != rhs.negative(),
            Wide::product(self.magnitude(), rhs.magnitude()),
            Wide::product(self.denominator_value(), rhs.denominator_value()),
        )
    }
    /// Checked division, reducing only if the unreduced result does not fit.
    pub fn checked_div(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        if rhs.numer == T::ZERO {
            return None;
        }
        Self::fit_or_reduce(
            self.negative() != rhs.negative(),
            Wide::product(self.magnitude(), rhs.denominator_value()),
            Wide::product(self.denominator_value(), rhs.magnitude()),
        )
    }
    /// Checked div operation without reduction; None means a zero divisor or representational overflow.
    pub fn checked_div_unnormalized(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        if rhs.numer == T::ZERO {
            return None;
        }
        Self::from_wide(
            self.negative() != rhs.negative(),
            Wide::product(self.magnitude(), rhs.denominator_value()),
            Wide::product(self.denominator_value(), rhs.magnitude()),
        )
    }
    /// Checked remainder, reducing only if the unreduced result does not fit.
    pub fn checked_rem(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        if rhs.numer == T::ZERO {
            return None;
        }
        Self::fit_or_reduce(
            self.negative(),
            Wide::product(self.magnitude(), rhs.denominator_value())
                .div_rem(Wide::product(self.denominator_value(), rhs.magnitude()))
                .1,
            Wide::product(self.denominator_value(), rhs.denominator_value()),
        )
    }
    /// Checked rem operation without reduction; None means a zero divisor or representational overflow.
    pub fn checked_rem_unnormalized(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        if rhs.numer == T::ZERO {
            return None;
        }
        Self::from_wide(
            self.negative(),
            Wide::product(self.magnitude(), rhs.denominator_value())
                .div_rem(Wide::product(self.denominator_value(), rhs.magnitude()))
                .1,
            Wide::product(self.denominator_value(), rhs.denominator_value()),
        )
    }
    /// Performs add without reduction, panicking on invalid operands or overflow.
    #[inline]
    pub fn add_unnormalized(self, rhs: Self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_add_unnormalized(rhs)
            .expect("invalid or overflowing unreduced rational operation")
    }
    /// Performs sub without reduction, panicking on invalid operands or overflow.
    #[inline]
    pub fn sub_unnormalized(self, rhs: Self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_sub_unnormalized(rhs)
            .expect("invalid or overflowing unreduced rational operation")
    }
    /// Performs mul without reduction, panicking on invalid operands or overflow.
    #[inline]
    pub fn mul_unnormalized(self, rhs: Self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_mul_unnormalized(rhs)
            .expect("invalid or overflowing unreduced rational operation")
    }
    /// Performs div without reduction, panicking on invalid operands or overflow.
    #[inline]
    pub fn div_unnormalized(self, rhs: Self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_div_unnormalized(rhs)
            .expect("invalid or overflowing unreduced rational operation")
    }
    /// Performs rem without reduction, panicking on invalid operands or overflow.
    #[inline]
    pub fn rem_unnormalized(self, rhs: Self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_rem_unnormalized(rhs)
            .expect("invalid or overflowing unreduced rational operation")
    }
    /// Negates, reducing only if the unreduced result does not fit.
    #[inline]
    pub fn checked_neg(self) -> Option<Self>
    where
        T: CheckedNeg<Output = T>
            + WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
    {
        self.checked_neg_unnormalized().or_else(|| {
            Self::reduced_wide(
                !self.negative(),
                Wide::from_word(self.magnitude()),
                Wide::from_word(self.denominator_value()),
            )
        })
    }
    /// Negates without reducing the stored fraction.
    #[inline]
    pub fn checked_neg_unnormalized(self) -> Option<Self>
    where
        T: CheckedNeg<Output = T>,
    {
        Some(Self {
            numer: self.numer.checked_neg()?,
            denom: self.denom,
        })
    }
    /// Returns the absolute value without reducing the stored fraction.
    #[inline]
    pub fn checked_abs_unnormalized(self) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Some(Self {
            numer: Self::from_magnitude(false, self.magnitude())?,
            denom: self.denom,
        })
    }
    /// Inverts, reducing only if the unreduced result does not fit.
    #[inline]
    pub fn checked_inv(self) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::fit_or_reduce(
            self.negative(),
            Wide::from_word(self.denominator_value()),
            Wide::from_word(self.magnitude()),
        )
    }
    /// Inverts without GCD reduction; checks whether the stored result fits.
    #[inline]
    pub fn checked_inv_unnormalized(self) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Self::from_wide(
            self.negative(),
            Wide::from_word(self.denominator_value()),
            Wide::from_word(self.magnitude()),
        )
    }
    /// Nonnegative integer power, reducing only when an intermediate does not fit.
    pub fn checked_pow(self, mut exponent: u32) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let mut out = Self::ONE;
        let mut base = self;
        while exponent != 0 {
            if exponent & 1 != 0 {
                out = out.checked_mul(base)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.checked_mul(base)?;
            }
        }
        Some(out)
    }
    /// Nonnegative integer power without reducing intermediate results.
    pub fn checked_pow_unnormalized(self, mut exponent: u32) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let mut out = Self::ONE;
        let mut base = self;
        while exponent != 0 {
            if exponent & 1 != 0 {
                out = out.checked_mul_unnormalized(base)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.checked_mul_unnormalized(base)?;
            }
        }
        Some(out)
    }
    /// Signed integer power, using a reciprocal for negative exponents.
    #[inline]
    pub fn checked_powi(self, exponent: i32) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        if exponent < 0 {
            self.checked_inv()?.checked_pow(exponent.unsigned_abs())
        } else {
            self.checked_pow(exponent as u32)
        }
    }
    /// Computes the quotient sign, magnitude, and remainder of an exact rational division.
    fn quotient_parts(
        self,
        rhs: Self,
    ) -> Option<(
        bool,
        Wide<T::Unsigned, 3>,
        Wide<T::Unsigned, 3>,
        Wide<T::Unsigned, 3>,
    )>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        if rhs.numer == T::ZERO {
            return None;
        }
        let den = Wide::product(self.denominator_value(), rhs.magnitude());
        let (q, r) = Wide::product(self.magnitude(), rhs.denominator_value()).div_rem(den);
        Some((self.negative() != rhs.negative(), q, r, den))
    }
    /// Constructs a denominator-one fraction if the signed quotient fits the numerator type.
    #[inline]
    fn integer_quotient(negative: bool, q: Wide<T::Unsigned, 3>) -> Option<Self>
    where
        T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Some(Self::from_int(Self::from_magnitude(
            negative,
            q.to_word()?,
        )?))
    }
    /// Checked Euclidean quotient.
    #[inline]
    pub fn checked_div_euclid(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (negative, mut q, r, _) = self.quotient_parts(rhs)?;
        if self.negative() && !r.is_zero() {
            q = q.add(Wide::from_word(T::Unsigned::ONE));
        }
        Self::integer_quotient(negative, q)
    }
    /// Checked nonnegative Euclidean remainder.
    pub fn checked_rem_euclid(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (_, _, mut r, den) = self.quotient_parts(rhs)?;
        if self.negative() && !r.is_zero() {
            r = den.sub(r);
        }
        Self::fit_or_reduce(
            false,
            r,
            Wide::product(self.denominator_value(), rhs.denominator_value()),
        )
    }
    /// Checked Euclidean quotient and remainder.
    #[inline]
    pub fn checked_div_rem_euclid(self, rhs: Self) -> Option<(Self, Self)>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        Some((self.checked_div_euclid(rhs)?, self.checked_rem_euclid(rhs)?))
    }
    /// Checked quotient rounded toward negative infinity.
    #[inline]
    pub fn checked_div_floor(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (negative, mut q, r, _) = self.quotient_parts(rhs)?;
        if negative && !r.is_zero() {
            q = q.add(Wide::from_word(T::Unsigned::ONE));
        }
        Self::integer_quotient(negative, q)
    }
    /// Checked quotient rounded toward positive infinity.
    #[inline]
    pub fn checked_div_ceil(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (negative, mut q, r, _) = self.quotient_parts(rhs)?;
        if !negative && !r.is_zero() {
            q = q.add(Wide::from_word(T::Unsigned::ONE));
        }
        Self::integer_quotient(negative, q)
    }
    /// Checked integer quotient, requiring exact divisibility.
    #[inline]
    pub fn checked_div_exact(self, rhs: Self) -> Option<Self>
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (negative, q, r, _) = self.quotient_parts(rhs)?;
        if !r.is_zero() {
            None
        } else {
            Self::integer_quotient(negative, q)
        }
    }
    /// Rounds toward negative infinity.
    #[inline]
    pub fn floor(self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_div_floor(Self::ONE).unwrap()
    }
    /// Rounds toward positive infinity.
    #[inline]
    pub fn ceil(self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        self.checked_div_ceil(Self::ONE).unwrap()
    }
    /// Rounds to the nearest integer, with ties away from zero.
    #[inline]
    pub fn round(self) -> Self
    where
        T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (negative, mut q, r, den) = self.quotient_parts(Self::ONE).unwrap();
        if r.add(r) >= den {
            q = q.add(Wide::from_word(T::Unsigned::ONE));
        }
        Self::integer_quotient(negative, q).unwrap()
    }
    /// Rounds to the nearest integer, with ties to even.
    pub fn round_ties_even(self) -> Self
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + CheckedMul<Output = T::ZeroableUnsigned>
            + OverflowingAdd<Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + WrappingSub<Output = T::ZeroableUnsigned>
            + BitCount
            + OverflowingSub<Output = T::ZeroableUnsigned>,
        T: WrappingNeg<Output = T>
            + WrappingShl<u32, Output = T>
            + WrappingSub<Output = T>
            + BitCount,
    {
        let (negative, mut q, r, den) = self.quotient_parts(Self::ONE).unwrap();
        let twice = r.add(r);
        if twice > den || (twice == den && q.bit(0)) {
            q = q.add(Wide::from_word(T::Unsigned::ONE));
        }
        Self::integer_quotient(negative, q).unwrap()
    }
    /// Converts to binary64 with floating-point rounding.
    #[inline]
    pub fn to_f64(self) -> f64
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + BitCount,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        let ratio = word_to_f64(self.magnitude()) / word_to_f64(self.denominator_value());
        if self.negative() { -ratio } else { ratio }
    }
    /// Converts to binary32 with floating-point rounding.
    #[inline]
    pub fn to_f32(self) -> f32
    where
        T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
            + WrappingShr<u32, Output = T::ZeroableUnsigned>
            + BitCount,
        T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
    {
        self.to_f64() as f32
    }
}
/// Rounds an unsigned word to binary64 with round-to-nearest, ties-to-even semantics.
fn word_to_f64<U: ZeroableInt<ZeroableUnsigned = U>>(value: U) -> f64
where
    U: WrappingShl<u32, Output = U> + WrappingShr<u32, Output = U> + BitCount,
{
    if value == U::ZERO {
        return 0.0;
    }
    let mut high = U::BITS - 1 - value.leading_zeros();
    if high > 1023 {
        return f64::INFINITY;
    }
    let shift = high.saturating_sub(52);
    let mut sig = 0u64;
    for i in 0..=high.min(52) {
        if value.wrapping_shr(shift + i) & U::ONE != U::ZERO {
            sig |= 1u64 << i;
        }
    }
    if shift > 0 {
        let guard = value.wrapping_shr(shift - 1) & U::ONE != U::ZERO;
        let sticky = value & (U::ONE.wrapping_shl(shift - 1) - U::ONE) != U::ZERO;
        if guard && (sticky || sig & 1 != 0) {
            sig += 1;
        }
        if sig == 1u64 << 53 {
            sig >>= 1;
            high += 1;
        }
    } else {
        sig <<= 52 - high;
    }
    if high > 1023 {
        f64::INFINITY
    } else {
        f64::from_bits(((high as u64 + 1023) << 52) | (sig & ((1u64 << 52) - 1)))
    }
}
impl<T: ZeroableInt> AdditiveIdentity for Rational<T> {
    const ZERO: Self = Self::from_int(T::ZERO);
    #[inline]
    fn is_zero(&self) -> bool {
        self.numer == T::ZERO
    }
}
impl<T: ZeroableInt> MultiplicativeIdentity for Rational<T>
where
    T::ZeroableUnsigned: WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    const ONE: Self = Self::from_int(T::ONE);
    #[inline]
    fn is_one(&self) -> bool {
        self.to_int() == Some(T::ONE)
    }
}
impl<T: ZeroableInt> Default for Rational<T> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}
impl<T: ZeroableInt> From<T> for Rational<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::from_int(value)
    }
}
impl<T: ZeroableInt> TryFrom<(T, T::Unsigned)> for Rational<T> {
    type Error = ZeroError;
    #[inline]
    fn try_from((n, d): (T, T::Unsigned)) -> Result<Self, ZeroError> {
        Self::new(n, d).ok_or(ZeroError)
    }
}
impl<T: ZeroableInt> Ord for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
{
    fn cmp(&self, rhs: &Self) -> Ordering {
        if self.negative() != rhs.negative() {
            if self.negative() {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        } else {
            let (left, right) = self.cross_magnitudes(*rhs);
            let order = left.cmp(&right);
            if self.negative() {
                order.reverse()
            } else {
                order
            }
        }
    }
}
impl<T: ZeroableInt> PartialOrd for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl<T: ZeroableInt> PartialEq for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl<T: ZeroableInt> Eq for Rational<T>
where
    Self: PartialEq,
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount,
    T: WrappingNeg<Output = T>,
{
}
impl<T: ZeroableInt + Hash> Hash for Rational<T>
where
    T::Unsigned: Hash,
    T::ZeroableUnsigned: Gcd<Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let value = self.normalized();
        value.numer.hash(state);
        value.denominator_value().hash(state);
    }
}
impl<T: ZeroableInt + fmt::Display> fmt::Display for Rational<T>
where
    T::Unsigned: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denom.is_one() {
            fmt::Display::fmt(&self.numer, f)
        } else {
            write!(f, "{}/{}", self.numer, self.denominator_value())
        }
    }
}
impl<T: ZeroableInt> Inv for Rational<T>
where
    T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn inv(self) -> Self {
        self.checked_inv().expect("invalid rational reciprocal")
    }
}
impl<T: ZeroableInt> Add for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.checked_add(rhs)
            .expect("invalid or overflowing rational arithmetic")
    }
}
impl<T: ZeroableInt> AddAssign for Rational<T>
where
    Self: Add<Self, Output = Self>,
{
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = Add::add(*self, rhs);
    }
}
impl<T: ZeroableInt> Add<T> for Rational<T>
where
    Self: Add<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn add(self, rhs: T) -> Self {
        Add::add(self, Self::from_int(rhs))
    }
}
impl<T: ZeroableInt> AddAssign<T> for Rational<T>
where
    Self: Add<T, Output = Self>,
{
    #[inline]
    fn add_assign(&mut self, rhs: T) {
        *self = Add::add(*self, rhs);
    }
}
impl<T: ZeroableInt> CheckedAdd for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_add(self, rhs: Self) -> Option<Self> {
        Self::checked_add(self, rhs)
    }
}
impl<T: ZeroableInt> StrictAdd for Rational<T>
where
    Self: Add<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn strict_add(self, rhs: Self) -> Self {
        Add::add(self, rhs)
    }
}
impl<T: ZeroableInt> Sub for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.checked_sub(rhs)
            .expect("invalid or overflowing rational arithmetic")
    }
}
impl<T: ZeroableInt> SubAssign for Rational<T>
where
    Self: Sub<Self, Output = Self>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Sub::sub(*self, rhs);
    }
}
impl<T: ZeroableInt> Sub<T> for Rational<T>
where
    Self: Sub<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn sub(self, rhs: T) -> Self {
        Sub::sub(self, Self::from_int(rhs))
    }
}
impl<T: ZeroableInt> SubAssign<T> for Rational<T>
where
    Self: Sub<T, Output = Self>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: T) {
        *self = Sub::sub(*self, rhs);
    }
}
impl<T: ZeroableInt> CheckedSub for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_sub(self, rhs: Self) -> Option<Self> {
        Self::checked_sub(self, rhs)
    }
}
impl<T: ZeroableInt> StrictSub for Rational<T>
where
    Self: Sub<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn strict_sub(self, rhs: Self) -> Self {
        Sub::sub(self, rhs)
    }
}
impl<T: ZeroableInt> Mul for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.checked_mul(rhs)
            .expect("invalid or overflowing rational arithmetic")
    }
}
impl<T: ZeroableInt> MulAssign for Rational<T>
where
    Self: Mul<Self, Output = Self>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = Mul::mul(*self, rhs);
    }
}
impl<T: ZeroableInt> Mul<T> for Rational<T>
where
    Self: Mul<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Mul::mul(self, Self::from_int(rhs))
    }
}
impl<T: ZeroableInt> MulAssign<T> for Rational<T>
where
    Self: Mul<T, Output = Self>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        *self = Mul::mul(*self, rhs);
    }
}
impl<T: ZeroableInt> CheckedMul for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_mul(self, rhs: Self) -> Option<Self> {
        Self::checked_mul(self, rhs)
    }
}
impl<T: ZeroableInt> StrictMul for Rational<T>
where
    Self: Mul<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn strict_mul(self, rhs: Self) -> Self {
        Mul::mul(self, rhs)
    }
}
impl<T: ZeroableInt> Div for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.checked_div(rhs)
            .expect("invalid or overflowing rational arithmetic")
    }
}
impl<T: ZeroableInt> DivAssign for Rational<T>
where
    Self: Div<Self, Output = Self>,
{
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = Div::div(*self, rhs);
    }
}
impl<T: ZeroableInt> Div<T> for Rational<T>
where
    Self: Div<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Div::div(self, Self::from_int(rhs))
    }
}
impl<T: ZeroableInt> DivAssign<T> for Rational<T>
where
    Self: Div<T, Output = Self>,
{
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        *self = Div::div(*self, rhs);
    }
}
impl<T: ZeroableInt> CheckedDiv for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_div(self, rhs: Self) -> Option<Self> {
        Self::checked_div(self, rhs)
    }
}
impl<T: ZeroableInt> StrictDiv for Rational<T>
where
    Self: Div<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn strict_div(self, rhs: Self) -> Self {
        Div::div(self, rhs)
    }
}
impl<T: ZeroableInt> Rem for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn rem(self, rhs: Self) -> Self {
        self.checked_rem(rhs)
            .expect("invalid or overflowing rational arithmetic")
    }
}
impl<T: ZeroableInt> RemAssign for Rational<T>
where
    Self: Rem<Self, Output = Self>,
{
    #[inline]
    fn rem_assign(&mut self, rhs: Self) {
        *self = Rem::rem(*self, rhs);
    }
}
impl<T: ZeroableInt> Rem<T> for Rational<T>
where
    Self: Rem<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn rem(self, rhs: T) -> Self {
        Rem::rem(self, Self::from_int(rhs))
    }
}
impl<T: ZeroableInt> RemAssign<T> for Rational<T>
where
    Self: Rem<T, Output = Self>,
{
    #[inline]
    fn rem_assign(&mut self, rhs: T) {
        *self = Rem::rem(*self, rhs);
    }
}
impl<T: ZeroableInt> CheckedRem for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_rem(self, rhs: Self) -> Option<Self> {
        Self::checked_rem(self, rhs)
    }
}
impl<T: ZeroableInt> StrictRem for Rational<T>
where
    Self: Rem<Self, Output = Self>,
{
    type Output = Self;
    #[inline]
    fn strict_rem(self, rhs: Self) -> Self {
        Rem::rem(self, rhs)
    }
}
impl<T: ZeroableInt> CheckedDivEuclid for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_div_euclid(self, rhs: Self) -> Option<Self> {
        Self::checked_div_euclid(self, rhs)
    }
}
impl<T: ZeroableInt> StrictDivEuclid for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_div_euclid(self, rhs: Self) -> Self {
        self.checked_div_euclid(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> CheckedRemEuclid for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_rem_euclid(self, rhs: Self) -> Option<Self> {
        Self::checked_rem_euclid(self, rhs)
    }
}
impl<T: ZeroableInt> StrictRemEuclid for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_rem_euclid(self, rhs: Self) -> Self {
        self.checked_rem_euclid(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> CheckedDivFloor for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_div_floor(self, rhs: Self) -> Option<Self> {
        Self::checked_div_floor(self, rhs)
    }
}
impl<T: ZeroableInt> StrictDivFloor for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_div_floor(self, rhs: Self) -> Self {
        self.checked_div_floor(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> DivFloor for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn div_floor(self, rhs: Self) -> Self {
        self.checked_div_floor(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> CheckedDivCeil for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_div_ceil(self, rhs: Self) -> Option<Self> {
        Self::checked_div_ceil(self, rhs)
    }
}
impl<T: ZeroableInt> StrictDivCeil for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_div_ceil(self, rhs: Self) -> Self {
        self.checked_div_ceil(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> DivCeil for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn div_ceil(self, rhs: Self) -> Self {
        self.checked_div_ceil(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> CheckedDivExact for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_div_exact(self, rhs: Self) -> Option<Self> {
        Self::checked_div_exact(self, rhs)
    }
}
impl<T: ZeroableInt> StrictDivExact for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_div_exact(self, rhs: Self) -> Self {
        self.checked_div_exact(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> DivExact for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn div_exact(self, rhs: Self) -> Self {
        self.checked_div_exact(rhs)
            .expect("invalid rational quotient")
    }
}
impl<T: ZeroableInt> Euclid for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn div_euclid(self, rhs: Self) -> Self {
        self.checked_div_euclid(rhs)
            .expect("invalid rational quotient")
    }
    #[inline]
    fn rem_euclid(self, rhs: Self) -> Self {
        self.checked_rem_euclid(rhs)
            .expect("invalid rational remainder")
    }
    #[inline]
    fn div_rem_euclid(self, rhs: Self) -> (Self, Self) {
        self.checked_div_rem_euclid(rhs)
            .expect("invalid rational division")
    }
}
impl<T: ZeroableInt> Abs for Rational<T>
where
    T::ZeroableUnsigned: OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn abs(self) -> Self {
        self.checked_abs()
            .expect("rational absolute value overflow")
    }
}
impl<T: ZeroableInt> CheckedAbs for Rational<T>
where
    T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn checked_abs(self) -> Option<Self> {
        self.checked_abs_unnormalized().or_else(|| {
            Self::reduced_wide(
                false,
                Wide::from_word(self.magnitude()),
                Wide::from_word(self.denominator_value()),
            )
        })
    }
}
impl<T: ZeroableInt> StrictAbs for Rational<T>
where
    T::ZeroableUnsigned: OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    #[inline]
    fn strict_abs(self) -> Self {
        self.abs()
    }
}
impl<T: ZeroableInt> UnsignedAbs for Rational<T>
where
    T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Rational<T::Unsigned>;
    #[inline]
    fn unsigned_abs(self) -> Self::Output {
        Rational {
            numer: self.magnitude(),
            denom: self.denom,
        }
    }
}
impl<T: ZeroableInt> CheckedNeg for Rational<T>
where
    T: CheckedNeg<Output = T>
        + WrappingNeg<Output = T>
        + WrappingShl<u32, Output = T>
        + WrappingSub<Output = T>
        + BitCount,
    T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
{
    type Output = Self;
    #[inline]
    fn checked_neg(self) -> Option<Self> {
        Self::checked_neg(self)
    }
}
impl<T: ZeroableInt> StrictNeg for Rational<T>
where
    T: CheckedNeg<Output = T>
        + WrappingNeg<Output = T>
        + WrappingShl<u32, Output = T>
        + WrappingSub<Output = T>
        + BitCount,
    T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
{
    type Output = Self;
    #[inline]
    fn strict_neg(self) -> Self {
        self.checked_neg().expect("rational negation overflow")
    }
}
impl<T: ZeroableInt + SignedInt> Neg for Rational<T>
where
    T: CheckedNeg<Output = T>
        + WrappingNeg<Output = T>
        + WrappingShl<u32, Output = T>
        + WrappingSub<Output = T>
        + BitCount,
    T::ZeroableUnsigned: WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>,
{
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.checked_neg().expect("rational negation overflow")
    }
}
impl<T: ZeroableInt + SignedInt> Signed for Rational<T>
where
    T: Signed,
{
    #[inline]
    fn sign(self) -> bool {
        self.numer.sign()
    }
    #[inline]
    fn is_negative(self) -> bool {
        self.numer.is_negative()
    }
    #[inline]
    fn is_positive(self) -> bool {
        self.numer.is_positive()
    }
    #[inline]
    fn signum(self) -> Self {
        Self::from_int(self.numer.signum())
    }
}
impl<T: ZeroableInt> Pow<u32> for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn pow(self, rhs: u32) -> Self {
        self.checked_pow(rhs).expect("invalid rational power")
    }
}
impl<T: ZeroableInt> CheckedPow<u32> for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_pow(self, rhs: u32) -> Option<Self> {
        self.checked_pow(rhs)
    }
}
impl<T: ZeroableInt> StrictPow<u32> for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_pow(self, rhs: u32) -> Self {
        self.checked_pow(rhs).expect("invalid rational power")
    }
}
impl<T: ZeroableInt> Pow<i32> for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn pow(self, rhs: i32) -> Self {
        self.checked_powi(rhs).expect("invalid rational power")
    }
}
impl<T: ZeroableInt> CheckedPow<i32> for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn checked_pow(self, rhs: i32) -> Option<Self> {
        self.checked_powi(rhs)
    }
}
impl<T: ZeroableInt> StrictPow<i32> for Rational<T>
where
    T::ZeroableUnsigned: CheckedMul<Output = T::ZeroableUnsigned>
        + WrappingShl<u32, Output = T::ZeroableUnsigned>
        + WrappingShr<u32, Output = T::ZeroableUnsigned>
        + WrappingSub<Output = T::ZeroableUnsigned>
        + BitCount
        + OverflowingAdd<Output = T::ZeroableUnsigned>
        + OverflowingSub<Output = T::ZeroableUnsigned>,
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingSub<Output = T> + BitCount,
{
    type Output = Self;
    #[inline]
    fn strict_pow(self, rhs: i32) -> Self {
        self.checked_powi(rhs).expect("invalid rational power")
    }
}
#[cfg(feature = "serde")]
impl<T: ZeroableInt + serde::Serialize> serde::Serialize for Rational<T>
where
    T::Unsigned: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&(self.numer, self.denominator_value()), serializer)
    }
}
#[cfg(feature = "serde")]
impl<'de, T: ZeroableInt + serde::Deserialize<'de>> serde::Deserialize<'de> for Rational<T>
where
    T::Unsigned: serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (n, d) = <(T, T::Unsigned) as serde::Deserialize>::deserialize(deserializer)?;
        Self::new(n, d)
            .ok_or_else(|| serde::de::Error::custom("rational denominator must be nonzero"))
    }
}

// Rust orphan rules require concrete Self types for primitive-left operators.
// These forward to the generic Rational implementations above.
impl Add<Rational<i8>> for i8 {
    type Output = Rational<i8>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<i8>> for i8 {
    type Output = Rational<i8>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<i8>> for i8 {
    type Output = Rational<i8>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<i8>> for i8 {
    type Output = Rational<i8>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<i8>> for i8 {
    type Output = Rational<i8>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<i16>> for i16 {
    type Output = Rational<i16>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<i16>> for i16 {
    type Output = Rational<i16>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<i16>> for i16 {
    type Output = Rational<i16>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<i16>> for i16 {
    type Output = Rational<i16>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<i16>> for i16 {
    type Output = Rational<i16>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<i32>> for i32 {
    type Output = Rational<i32>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<i32>> for i32 {
    type Output = Rational<i32>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<i32>> for i32 {
    type Output = Rational<i32>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<i32>> for i32 {
    type Output = Rational<i32>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<i32>> for i32 {
    type Output = Rational<i32>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<i64>> for i64 {
    type Output = Rational<i64>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<i64>> for i64 {
    type Output = Rational<i64>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<i64>> for i64 {
    type Output = Rational<i64>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<i64>> for i64 {
    type Output = Rational<i64>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<i64>> for i64 {
    type Output = Rational<i64>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<i128>> for i128 {
    type Output = Rational<i128>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<i128>> for i128 {
    type Output = Rational<i128>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<i128>> for i128 {
    type Output = Rational<i128>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<i128>> for i128 {
    type Output = Rational<i128>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<i128>> for i128 {
    type Output = Rational<i128>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<isize>> for isize {
    type Output = Rational<isize>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<isize>> for isize {
    type Output = Rational<isize>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<isize>> for isize {
    type Output = Rational<isize>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<isize>> for isize {
    type Output = Rational<isize>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<isize>> for isize {
    type Output = Rational<isize>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<u8>> for u8 {
    type Output = Rational<u8>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<u8>> for u8 {
    type Output = Rational<u8>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<u8>> for u8 {
    type Output = Rational<u8>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<u8>> for u8 {
    type Output = Rational<u8>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<u8>> for u8 {
    type Output = Rational<u8>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<u16>> for u16 {
    type Output = Rational<u16>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<u16>> for u16 {
    type Output = Rational<u16>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<u16>> for u16 {
    type Output = Rational<u16>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<u16>> for u16 {
    type Output = Rational<u16>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<u16>> for u16 {
    type Output = Rational<u16>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<u32>> for u32 {
    type Output = Rational<u32>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<u32>> for u32 {
    type Output = Rational<u32>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<u32>> for u32 {
    type Output = Rational<u32>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<u32>> for u32 {
    type Output = Rational<u32>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<u32>> for u32 {
    type Output = Rational<u32>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<u64>> for u64 {
    type Output = Rational<u64>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<u64>> for u64 {
    type Output = Rational<u64>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<u64>> for u64 {
    type Output = Rational<u64>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<u64>> for u64 {
    type Output = Rational<u64>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<u64>> for u64 {
    type Output = Rational<u64>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<u128>> for u128 {
    type Output = Rational<u128>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<u128>> for u128 {
    type Output = Rational<u128>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<u128>> for u128 {
    type Output = Rational<u128>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<u128>> for u128 {
    type Output = Rational<u128>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<u128>> for u128 {
    type Output = Rational<u128>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
impl Add<Rational<usize>> for usize {
    type Output = Rational<usize>;
    #[inline]
    fn add(self, rhs: Self::Output) -> Self::Output {
        Add::add(Rational::from_int(self), rhs)
    }
}
impl Sub<Rational<usize>> for usize {
    type Output = Rational<usize>;
    #[inline]
    fn sub(self, rhs: Self::Output) -> Self::Output {
        Sub::sub(Rational::from_int(self), rhs)
    }
}
impl Mul<Rational<usize>> for usize {
    type Output = Rational<usize>;
    #[inline]
    fn mul(self, rhs: Self::Output) -> Self::Output {
        Mul::mul(Rational::from_int(self), rhs)
    }
}
impl Div<Rational<usize>> for usize {
    type Output = Rational<usize>;
    #[inline]
    fn div(self, rhs: Self::Output) -> Self::Output {
        Div::div(Rational::from_int(self), rhs)
    }
}
impl Rem<Rational<usize>> for usize {
    type Output = Rational<usize>;
    #[inline]
    fn rem(self, rhs: Self::Output) -> Self::Output {
        Rem::rem(Rational::from_int(self), rhs)
    }
}
