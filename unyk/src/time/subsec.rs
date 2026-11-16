#[cfg(feature = "derive")]
use crate::{mem::OutputBuffer, ml::FeatureEncoding, num::float::Float};
use crate::{
    num::{
        identity::AdditiveIdentity,
        int::{Int, SignedInt, UnsignedInt, ZeroableInt},
    },
    ops::{
        CheckedAdd, CheckedDiv, CheckedMul, CheckedSub, StrictDiv, StrictNeg, WrappingNeg,
        WrappingShl, WrappingShr,
        abs::{Abs, UnsignedAbs},
    },
    time::{
        arith::{Wide, integer, magnitude},
        compound::Compound,
        unit::TimeUnit,
    },
};
use core::fmt::Debug;
use core::fmt::Formatter;
use core::fmt::Result as FmtResult;

use core::{
    marker::PhantomData,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

/// A decimal tick resolution and its normalized fractional storage.
///
/// Implementations must use 1..=19 decimal places and storage capable of
/// representing PER_SECOND-1. Compound constructors and resolution conversions validate these requirements.
pub trait SubsecUnit {
    /// Unsigned storage for fractional ticks.
    type Unsigned: UnsignedInt + ZeroableInt<ZeroableUnsigned = Self::Unsigned>;
    /// Number of decimal places after the seconds point.
    const DECIMAL_PLACES: u8;
    /// Ticks in one second; must equal 10^DECIMAL_PLACES.
    const PER_SECOND: u64 = match 10u64.checked_pow(Self::DECIMAL_PLACES as u32) {
        Some(rate) => rate,
        None => 0,
    };
}
/// Defines decimal tick-resolution markers and their unsigned fractional-storage types.
macro_rules! units { ($(($name:ident,$digits:literal,$storage:ty)),+) => {$(
    #[doc=concat!(stringify!($name)," resolution marker.")]
    #[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord,Hash)]
    pub struct $name;
    impl SubsecUnit for $name {type Unsigned=$storage;const DECIMAL_PLACES:u8=$digits;}
)+};}
units!(
    (Millis, 3, u16),
    (Micros, 6, u32),
    (Nanos, 9, u32),
    (Picos, 12, u64),
    (Femtos, 15, u64)
);
/// Validates a decimal tick resolution and returns its ticks-per-second rate.
/// Rejects zero precision, inconsistent rates, and fractional storage too narrow for the rate.
pub(crate) fn rate<U: SubsecUnit>() -> Option<u128>
where
    U::Unsigned: WrappingNeg<Output = U::Unsigned> + WrappingShl<u32, Output = U::Unsigned>,
{
    let expected = 10u64.checked_pow(U::DECIMAL_PLACES as u32)?;
    if U::DECIMAL_PLACES == 0 || U::PER_SECOND != expected {
        return None;
    }
    integer::<U::Unsigned>(false, (expected - 1) as u128)?;
    Some(expected as u128)
}
/// An integer tick count, not restricted to less than one second.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        transparent,
        bound(
            serialize = "T:serde::Serialize",
            deserialize = "T:serde::Deserialize<'de>"
        )
    )
)]
#[repr(transparent)]
pub struct Subsecs<T: ZeroableInt, U: SubsecUnit> {
    /// Underlying integer count of ticks.
    value: T,
    #[cfg_attr(feature = "serde", serde(skip))]
    /// Tracks tick resolution without storing a runtime marker.
    _unit: PhantomData<U>,
}
impl<T: ZeroableInt, U: SubsecUnit> Subsecs<T, U> {
    /// Wraps an unrestricted integer tick count.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            value,
            _unit: PhantomData,
        }
    }
    /// Extracts the tick count.
    #[inline]
    pub const fn inner(self) -> T {
        self.value
    }
    /// Converts to normalized seconds and fractional ticks.
    #[inline]
    pub fn checked_to_compound(self) -> Option<Compound<T, U>>
    where
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned>
            + WrappingShl<u32, Output = U::Unsigned>
            + WrappingShr<u32, Output = U::Unsigned>,
    {
        let rate = rate::<U>()?;
        let (neg, value) = magnitude(self.value)?;
        Compound::from_magnitude(neg, value / rate, value % rate)
    }
    /// Converts resolution exactly, returning None on precision loss or overflow.
    pub fn checked_convert<V: SubsecUnit>(self) -> Option<Subsecs<T, V>>
    where
        T: WrappingNeg<Output = T> + WrappingShl<u32, Output = T> + WrappingShr<u32, Output = T>,
        U::Unsigned: WrappingNeg<Output = U::Unsigned> + WrappingShl<u32, Output = U::Unsigned>,
        <V as SubsecUnit>::Unsigned: WrappingNeg<Output = <V as SubsecUnit>::Unsigned>
            + WrappingShl<u32, Output = <V as SubsecUnit>::Unsigned>,
    {
        let (negative, value) = magnitude(self.value)?;
        let (ticks, rem) = Wide::product_add(value, rate::<V>()?, 0)
            .checked_div_rem_word(Wide::from_word(rate::<U>()?))?;
        if !rem.is_zero() {
            return None;
        }
        Some(Subsecs::new(integer(negative, ticks)?))
    }
    /// Adds counts, returning None on overflow.
    #[inline]
    pub fn checked_add(self, rhs: Self) -> Option<Self>
    where
        T: CheckedAdd<Output = T>,
    {
        Some(Self::new(self.value.checked_add(rhs.value)?))
    }
    /// Subtracts counts, returning None on overflow.
    #[inline]
    pub fn checked_sub(self, rhs: Self) -> Option<Self>
    where
        T: CheckedSub<Output = T>,
    {
        Some(Self::new(self.value.checked_sub(rhs.value)?))
    }
    /// Scales counts, returning None on overflow.
    #[inline]
    pub fn checked_mul(self, rhs: T) -> Option<Self>
    where
        T: CheckedMul<Output = T>,
    {
        Some(Self::new(self.value.checked_mul(rhs)?))
    }
    /// Divides counts, truncating toward zero; None for zero or overflow.
    #[inline]
    pub fn checked_div(self, rhs: T) -> Option<Self>
    where
        T: CheckedDiv<Output = T>,
    {
        Some(Self::new(self.value.checked_div(rhs)?))
    }
}
impl<T: ZeroableInt, U: SubsecUnit> From<T> for Subsecs<T, U> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}
impl<T: ZeroableInt, U: SubsecUnit> AdditiveIdentity for Subsecs<T, U> {
    const ZERO: Self = Self::new(T::ZERO);
    #[inline]
    fn is_zero(&self) -> bool {
        self.value == T::ZERO
    }
}
impl<T: ZeroableInt, U: SubsecUnit> TimeUnit for Subsecs<T, U> {
    type Inner = T;
}
impl<T: ZeroableInt, U: SubsecUnit> Abs for Subsecs<T, U>
where
    T: StrictNeg<Output = T>,
{
    #[inline]
    fn abs(self) -> Self {
        if self.value < T::ZERO {
            Self::new(self.value.strict_neg())
        } else {
            self
        }
    }
}
impl<T: SignedInt + ZeroableInt, U: SubsecUnit> UnsignedAbs for Subsecs<T, U>
where
    T: UnsignedAbs<Output = <T as Int>::Unsigned>,
{
    type Output = Subsecs<T::Unsigned, U>;
    #[inline]
    fn unsigned_abs(self) -> Self::Output {
        Subsecs::new(self.value.unsigned_abs())
    }
}
impl<T: SignedInt + ZeroableInt, U: SubsecUnit> Neg for Subsecs<T, U>
where
    T: StrictNeg<Output = T>,
{
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(self.value.strict_neg())
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Add for Subsecs<T, U>
where
    T: CheckedAdd<Output = T>,
{
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.checked_add(rhs).expect("tick addition overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Sub for Subsecs<T, U>
where
    T: CheckedSub<Output = T>,
{
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.checked_sub(rhs).expect("tick subtraction overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Mul<T> for Subsecs<T, U>
where
    T: CheckedMul<Output = T>,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        self.checked_mul(rhs).expect("tick multiplication overflow")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Div<T> for Subsecs<T, U>
where
    T: CheckedDiv<Output = T>,
{
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        self.checked_div(rhs).expect("invalid tick division")
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Div for Subsecs<T, U>
where
    T: StrictDiv<Output = T>,
{
    type Output = T;
    #[inline]
    fn div(self, rhs: Self) -> T {
        self.value.strict_div(rhs.value)
    }
}
impl<T: ZeroableInt, U: SubsecUnit> AddAssign for Subsecs<T, U>
where
    Self: Add<Self, Output = Self>,
{
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<T: ZeroableInt, U: SubsecUnit> SubAssign for Subsecs<T, U>
where
    Self: Sub<Self, Output = Self>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl<T: ZeroableInt, U: SubsecUnit> MulAssign<T> for Subsecs<T, U>
where
    Self: Mul<T, Output = Self>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        *self = *self * rhs;
    }
}
impl<T: ZeroableInt, U: SubsecUnit> DivAssign<T> for Subsecs<T, U>
where
    Self: Div<T, Output = Self>,
{
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        *self = *self / rhs;
    }
}

#[cfg(feature = "derive")]
impl<T: ZeroableInt + FeatureEncoding, U: SubsecUnit> FeatureEncoding for Subsecs<T, U> {
    const FEATURE_SIZE: usize = <T as FeatureEncoding>::FEATURE_SIZE;
    #[inline]
    fn write_feature_encoding<F: Float>(&self, out: OutputBuffer<'_, F>) {
        assert!(out.len() >= Self::FEATURE_SIZE);
        self.value.write_feature_encoding(out);
    }
}

impl<T: ZeroableInt, U: SubsecUnit> Copy for Subsecs<T, U> {}
impl<T: ZeroableInt, U: SubsecUnit> Clone for Subsecs<T, U> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ZeroableInt, U: SubsecUnit> PartialEq for Subsecs<T, U> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Eq for Subsecs<T, U> {}
impl<T: ZeroableInt, U: SubsecUnit> PartialOrd for Subsecs<T, U> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: ZeroableInt, U: SubsecUnit> Ord for Subsecs<T, U> {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.value.cmp(&other.value)
    }
}
impl<T: ZeroableInt + Debug, U: SubsecUnit> Debug for Subsecs<T, U> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_tuple("Subsecs").field(&self.value).finish()
    }
}
