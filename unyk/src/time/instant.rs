use core::ops::{Add, AddAssign, Sub, SubAssign};

use crate::{
    num::{float::Float, identity::AdditiveIdentity},
    ops::abs::Abs,
    time::{
        duration::Duration,
        sec::{FromSeconds, IntoSeconds, Seconds},
        unit::{FromUnits, IntoUnits, TimeUnit},
    },
};

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
#[cfg_attr(feature = "derive", derive(unyk_derive::FeatureEncoding))]
#[cfg_attr(feature = "derive", feature_encoding(crate = "crate::ml"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
/// A point in a user-defined time unit and clock domain.
pub struct Instant<T: TimeUnit>(T);

impl<T: TimeUnit> AdditiveIdentity for Instant<T> {
    const ZERO: Self = Self(T::ZERO);

    #[inline]
    fn is_zero(self) -> bool {
        self.0.is_zero()
    }
}

impl<T: TimeUnit + Abs> Abs for Instant<T> {
    #[inline]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl<T: TimeUnit> FromUnits<T> for Instant<T> {
    #[inline]
    fn from_units(x: T) -> Self {
        Self(x)
    }
}

impl<T: TimeUnit> IntoUnits<T> for Instant<T> {
    #[inline]
    fn into_units(self) -> T {
        self.0
    }
}

impl<T: Float> FromSeconds<T> for Instant<Seconds<T>> {}
impl<T: Float> IntoSeconds<T> for Instant<Seconds<T>> {}

impl<T: TimeUnit + Sub<Output = T>> Sub for Instant<T> {
    type Output = Duration<T>;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Duration::from_units(self.0 - rhs.0)
    }
}

impl<T: TimeUnit + Add<Output = T>> Add<Duration<T>> for Instant<T> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Duration<T>) -> Self::Output {
        Self(self.0 + rhs.into_units())
    }
}

impl<T: TimeUnit + AddAssign> AddAssign<Duration<T>> for Instant<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Duration<T>) {
        self.0 += rhs.into_units();
    }
}

impl<T: TimeUnit + Sub<Output = T>> Sub<Duration<T>> for Instant<T> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Duration<T>) -> Self::Output {
        Self(self.0 - rhs.into_units())
    }
}

impl<T: TimeUnit + SubAssign> SubAssign<Duration<T>> for Instant<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Duration<T>) {
        self.0 -= rhs.into_units();
    }
}
