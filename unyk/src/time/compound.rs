#[cfg(feature = "derive")]
use crate::{mem::OutputBuffer, ml::FeatureEncoding, num::float::Float};
use crate::{
    num::{
        identity::AdditiveIdentity,
        int::{SignedInt, ZeroableInt},
    },
    ops::{
        BorrowingSub, CarryingAdd, WrappingNeg, WrappingShl, WrappingShr,
        abs::{Abs, UnsignedAbs},
    },
    time::{
        arith::{Wide, integer, magnitude},
        subsec::{SubsecUnit, Subsecs, rate},
        unit::TimeUnit,
    },
};
use core::fmt::Debug;
use core::fmt::Formatter;
use core::fmt::Result as FmtResult;

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Normalized integer seconds plus unsigned fractional ticks.
///
/// The value is `secs + subsecs / U::PER_SECOND`, with subsecs strictly less
/// than PER_SECOND. Signed values use floor seconds: (-2,750) milliseconds
/// represents -1.250 seconds. Zero has a unique representation.
pub struct Compound<T: ZeroableInt, U: SubsecUnit> {
    /// Whole-second floor component of the normalized time value.
    secs: T,
    /// Nonnegative fractional ticks, strictly below the tick rate.
    subsecs: U::Unsigned,
}
impl<T: ZeroableInt, U: SubsecUnit> Compound<T, U> {
    /// Constructs canonical parts, panicking for an invalid fraction or unit.
    #[inline]
    pub fn new(secs: T, subsecs: U::Unsigned) -> Self
    where
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        Self::checked_new(secs, subsecs).expect("invalid compound time parts")
    }
    /// Validates canonical parts; does not silently normalize serialized input.
    #[inline]
    pub fn checked_new(secs: T, subsecs: U::Unsigned) -> Option<Self>
    where
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        if magnitude(subsecs)?.1 >= rate::<U>()? {
            return None;
        }
        Some(Self { secs, subsecs })
    }
    /// Whole floor seconds.
    #[inline]
    pub const fn secs(self) -> T {
        self.secs
    }
    /// Unsigned fractional ticks, always below PER_SECOND.
    #[inline]
    pub const fn subsecs(self) -> U::Unsigned {
        self.subsecs
    }
    /// Extracts normalized parts.
    #[inline]
    pub const fn into_parts(self) -> (T, U::Unsigned) {
        (self.secs, self.subsecs)
    }
    #[inline]
    /// Returns the validated nonnegative fractional tick count as a wide integer.
    fn fraction(self) -> u128
    where
        U::Unsigned: WrappingNeg<Output = U::Unsigned> + WrappingShr<u32, Output = U::Unsigned>,
    {
        magnitude(self.subsecs)
            .expect("validated fractional ticks")
            .1
    }
    /// Normalizes excess nonnegative fractional ticks using checked carries.
    pub fn checked_from_parts(secs: T, subsecs: U::Unsigned) -> Option<Self>
    where
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
    {
        let value = magnitude(subsecs)?.1;
        let rate = rate::<U>()?;
        let carry = value / rate;
        let (negative, magnitude) = magnitude(secs)?;
        let secs = if negative {
            if carry <= magnitude {
                integer(true, magnitude - carry)?
            } else {
                integer(false, carry - magnitude)?
            }
        } else {
            integer(false, magnitude.checked_add(carry)?)?
        };
        Self::checked_new(secs, integer::<U::Unsigned>(false, value % rate)?)
    }
    /// Constructs normalized time from sign, whole seconds, and fractional tick magnitude.
    /// Returns `None` if the signed representation cannot hold the result.
    pub(crate) fn from_magnitude(mut negative: bool, secs: u128, frac: u128) -> Option<Self>
    where
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T>,
    {
        let rate = rate::<U>()?;
        if frac >= rate {
            return None;
        }
        if secs == 0 && frac == 0 {
            negative = false;
        }
        let (secs, frac) = if negative && frac != 0 {
            (secs.checked_add(1)?, rate - frac)
        } else {
            (secs, frac)
        };
        Self::checked_new(
            integer(negative, secs)?,
            integer::<U::Unsigned>(false, frac)?,
        )
    }
    #[inline]
    /// Returns `(negative, whole_seconds, fractional_ticks)` for the absolute time value.
    /// Negative floor-based storage is converted into a nonnegative fractional magnitude.
    fn magnitude(self) -> Option<(bool, u128, u128)>
    where
        T: WrappingNeg<Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let (negative, secs) = magnitude(self.secs)?;
        let frac = self.fraction();
        Some(if negative && frac != 0 {
            (true, secs - 1, rate::<U>()? - frac)
        } else {
            (negative, secs, frac)
        })
    }
    /// Checked addition, including carry cancellation at signed boundaries.
    pub fn checked_add(self, rhs: Self) -> Option<Self>
    where
        T: CarryingAdd<Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let rate = rate::<U>()?;
        let frac = self.fraction() + rhs.fraction();
        let (secs, overflow) = self.secs.carrying_add(rhs.secs, frac >= rate);
        if overflow {
            return None;
        }
        Self::checked_new(secs, integer::<U::Unsigned>(false, frac % rate)?)
    }
    /// Checked subtraction, including borrow cancellation at signed boundaries.
    pub fn checked_sub(self, rhs: Self) -> Option<Self>
    where
        T: BorrowingSub<Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let rate = rate::<U>()?;
        let (a, b) = (self.fraction(), rhs.fraction());
        let (secs, overflow) = self.secs.borrowing_sub(rhs.secs, a < b);
        if overflow {
            return None;
        }
        let frac = if a < b { rate - (b - a) } else { a - b };
        Self::checked_new(secs, integer::<U::Unsigned>(false, frac)?)
    }
    /// Checked negation; unsigned nonzero values cannot be negated.
    pub fn checked_neg(self) -> Option<Self>
    where
        T: BorrowingSub<Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let frac = self.fraction();
        let (secs, overflow) = T::ZERO.borrowing_sub(self.secs, frac != 0);
        if overflow {
            return None;
        }
        let frac = if frac == 0 { 0 } else { rate::<U>()? - frac };
        Self::checked_new(secs, integer::<U::Unsigned>(false, frac)?)
    }
    /// Checked integral scaling, without flattening seconds into a narrow tick count.
    pub fn checked_mul(self, rhs: T) -> Option<Self>
    where
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let (negative, secs, frac) = self.magnitude()?;
        let (rhs_negative, factor) = magnitude(rhs)?;
        let rate = rate::<U>()?;
        let (carry, rem) =
            Wide::product_add(frac, factor, 0).checked_div_rem_word(Wide::from_word(rate))?;
        Self::from_magnitude(
            negative != rhs_negative,
            secs.checked_mul(factor)?.checked_add(carry)?,
            rem.to_word()?,
        )
    }
    /// Divides by an integer, truncating fractional ticks toward zero.
    /// Returns None for a zero divisor or an unrepresentable result.
    pub fn checked_div(self, rhs: T) -> Option<Self>
    where
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let (negative, secs, frac) = self.magnitude()?;
        let (rhs_negative, divisor) = magnitude(rhs)?;
        if divisor == 0 {
            return None;
        }
        let (fraction, _) = Wide::product_add(secs % divisor, rate::<U>()?, frac)
            .checked_div_rem_word(Wide::from_word(divisor))?;
        Self::from_magnitude(negative != rhs_negative, secs / divisor, fraction)
    }
    /// Integer ratio, truncated toward zero; None for zero or result overflow.
    pub fn checked_ratio(self, rhs: Self) -> Option<T>
    where
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let (negative, secs, frac) = self.magnitude()?;
        let (rhs_negative, rsecs, rfrac) = rhs.magnitude()?;
        let rate = rate::<U>()?;
        let (ratio, _) = Wide::product_add(secs, rate, frac)
            .checked_div_rem_word(Wide::product_add(rsecs, rate, rfrac))?;
        integer(negative != rhs_negative, ratio)
    }
    /// Converts to a single tick count, returning None if it cannot fit T.
    #[inline]
    pub fn checked_to_subsecs(self) -> Option<Subsecs<T, U>>
    where
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let (negative, secs, frac) = self.magnitude()?;
        let total = Wide::product_add(secs, rate::<U>()?, frac);
        Some(Subsecs::new(integer(negative, total.to_word()?)?))
    }
    /// Converts resolution exactly; None means precision loss or invalid units.
    #[inline]
    pub fn checked_convert<V: SubsecUnit>(self) -> Option<Compound<T, V>>
    where
        <V as SubsecUnit>::Unsigned: WrappingNeg<Output = <V as SubsecUnit>::Unsigned>
            + WrappingShl<u32, Output = <V as SubsecUnit>::Unsigned>
            + WrappingShr<u32, Output = <V as SubsecUnit>::Unsigned>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let scaled = self.fraction() * rate::<V>()?;
        let source = rate::<U>()?;
        if scaled % source != 0 {
            return None;
        }
        Compound::checked_new(self.secs, integer::<V::Unsigned>(false, scaled / source)?)
    }
    /// Converts resolution, rounding toward negative infinity.
    #[inline]
    pub fn floor_to<V: SubsecUnit>(self) -> Option<Compound<T, V>>
    where
        <V as SubsecUnit>::Unsigned: WrappingNeg<Output = <V as SubsecUnit>::Unsigned>
            + WrappingShl<u32, Output = <V as SubsecUnit>::Unsigned>
            + WrappingShr<u32, Output = <V as SubsecUnit>::Unsigned>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let frac = self.fraction() * rate::<V>()? / rate::<U>()?;
        Compound::checked_new(self.secs, integer::<V::Unsigned>(false, frac)?)
    }
}
impl<T: ZeroableInt, U: SubsecUnit> AdditiveIdentity for Compound<T, U> {
    const ZERO: Self = Self {
        secs: T::ZERO,
        subsecs: <U::Unsigned as AdditiveIdentity>::ZERO,
    };
    #[inline]
    fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }
}
impl<T: ZeroableInt, U: SubsecUnit> TimeUnit for Compound<T, U> {
    type Inner = T;
}
impl<T: ZeroableInt, U: SubsecUnit> Abs for Compound<T, U>
where
    T: BorrowingSub<Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    #[inline]
    fn abs(self) -> Self {
        if self.secs < T::ZERO {
            self.checked_neg()
                .expect("compound absolute value overflow")
        } else {
            self
        }
    }
}
impl<T: SignedInt + ZeroableInt, U: SubsecUnit> UnsignedAbs for Compound<T, U>
where
    T::ZeroableUnsigned:
        WrappingNeg<Output = T::ZeroableUnsigned> + WrappingShl<u32, Output = T::ZeroableUnsigned>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
    T: WrappingNeg<Output = T> + WrappingShr<u32, Output = T>,
{
    type Output = Compound<T::Unsigned, U>;
    #[inline]
    fn unsigned_abs(self) -> Self::Output {
        let (_, secs, frac) = self.magnitude().expect("unsupported integer width");
        Compound::from_magnitude(false, secs, frac).expect("unsigned magnitude overflow")
    }
}
impl<T: SignedInt + ZeroableInt, U: SubsecUnit> Neg for Compound<T, U>
where
    T: BorrowingSub<Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.checked_neg().expect("compound negation overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Add for Compound<T, U>
where
    T: CarryingAdd<Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.checked_add(rhs).expect("compound addition overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Sub for Compound<T, U>
where
    T: BorrowingSub<Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.checked_sub(rhs)
            .expect("compound subtraction overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Mul<T> for Compound<T, U>
where
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        self.checked_mul(rhs)
            .expect("compound multiplication overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Div<T> for Compound<T, U>
where
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        self.checked_div(rhs).expect("invalid compound division")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Div for Compound<T, U>
where
    T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
    U::Unsigned: WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    type Output = T;
    #[inline]
    fn div(self, rhs: Self) -> T {
        self.checked_ratio(rhs).expect("invalid compound ratio")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> AddAssign for Compound<T, U>
where
    Self: Add<Self, Output = Self>,
{
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<T: ZeroableInt, U: SubsecUnit> SubAssign for Compound<T, U>
where
    Self: Sub<Self, Output = Self>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl<T: ZeroableInt, U: SubsecUnit> MulAssign<T> for Compound<T, U>
where
    Self: Mul<T, Output = Self>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        *self = *self * rhs;
    }
}
impl<T: ZeroableInt, U: SubsecUnit> DivAssign<T> for Compound<T, U>
where
    Self: Div<T, Output = Self>,
{
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        *self = *self / rhs;
    }
}
#[cfg(feature = "serde")]
impl<T: ZeroableInt + serde::Serialize, U: SubsecUnit> serde::Serialize for Compound<T, U>
where
    U::Unsigned: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&(self.secs, self.subsecs), serializer)
    }
}
#[cfg(feature = "serde")]
impl<'de, T: ZeroableInt + serde::Deserialize<'de>, U: SubsecUnit> serde::Deserialize<'de>
    for Compound<T, U>
where
    U::Unsigned: serde::Deserialize<'de>
        + WrappingNeg<Output = U::Unsigned>
        + WrappingShl<u32, Output = U::Unsigned>
        + WrappingShr<u32, Output = U::Unsigned>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (secs, subsecs) = serde::Deserialize::deserialize(deserializer)?;
        Self::checked_new(secs, subsecs)
            .ok_or_else(|| serde::de::Error::custom("invalid compound time parts"))
    }
}

#[cfg(feature = "derive")]
impl<T: ZeroableInt + FeatureEncoding, U: SubsecUnit> FeatureEncoding for Compound<T, U>
where
    U::Unsigned: FeatureEncoding,
{
    const FEATURE_SIZE: usize =
        <T as FeatureEncoding>::FEATURE_SIZE + <U::Unsigned as FeatureEncoding>::FEATURE_SIZE;
    #[inline]
    fn write_feature_encoding<F: Float>(&self, out: OutputBuffer<'_, F>) {
        assert!(out.len() >= Self::FEATURE_SIZE);
        let (a, b) = out.split_at_mut(T::FEATURE_SIZE);
        self.secs.write_feature_encoding(a);
        self.subsecs.write_feature_encoding(b);
    }
}

impl<T: ZeroableInt, U: SubsecUnit> Copy for Compound<T, U> {}
impl<T: ZeroableInt, U: SubsecUnit> Clone for Compound<T, U> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ZeroableInt, U: SubsecUnit> PartialEq for Compound<T, U> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.secs == other.secs && self.subsecs == other.subsecs
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Eq for Compound<T, U> {}
impl<T: ZeroableInt, U: SubsecUnit> PartialOrd for Compound<T, U> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Ord for Compound<T, U> {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.secs
            .cmp(&other.secs)
            .then_with(|| self.subsecs.cmp(&other.subsecs))
    }
}
impl<T: ZeroableInt + Debug, U: SubsecUnit> Debug for Compound<T, U>
where
    U::Unsigned: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Compound")
            .field("secs", &self.secs)
            .field("subsecs", &self.subsecs)
            .finish()
    }
}
