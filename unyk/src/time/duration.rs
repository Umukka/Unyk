use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{
    num::{float::Float, identity::AdditiveIdentity},
    ops::abs::Abs,
    time::{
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
/// A displacement in a user-defined time unit; signedness follows its storage.
pub struct Duration<T: TimeUnit>(T);

impl<T: TimeUnit> AdditiveIdentity for Duration<T> {
    const ZERO: Self = Self(T::ZERO);

    #[inline]
    fn is_zero(self) -> bool {
        self.0.is_zero()
    }
}

impl<T: TimeUnit + Abs> Abs for Duration<T> {
    #[inline]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl<T: TimeUnit> FromUnits<T> for Duration<T> {
    #[inline]
    fn from_units(x: T) -> Self {
        Self(x)
    }
}

impl<T: TimeUnit> IntoUnits<T> for Duration<T> {
    #[inline]
    fn into_units(self) -> T {
        self.0
    }
}

impl<T: Float> FromSeconds<T> for Duration<Seconds<T>> {}
impl<T: Float> IntoSeconds<T> for Duration<Seconds<T>> {}

impl<T: TimeUnit + Add<Output = T>> Add for Duration<T> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl<T: TimeUnit + Sub<Output = T>> Sub for Duration<T> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl<T: TimeUnit + Neg<Output = T>> Neg for Duration<T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl<T: TimeUnit + Mul<T::Inner, Output = T>> Mul<T::Inner> for Duration<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T::Inner) -> Self::Output {
        Self(self.0 * rhs)
    }
}

impl<T: TimeUnit + Div<T::Inner, Output = T>> Div<T::Inner> for Duration<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: T::Inner) -> Self::Output {
        Self(self.0 / rhs)
    }
}

impl<T: TimeUnit + AddAssign> AddAssign for Duration<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl<T: TimeUnit + SubAssign> SubAssign for Duration<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl<T: TimeUnit + MulAssign<T::Inner>> MulAssign<T::Inner> for Duration<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: T::Inner) {
        self.0 *= rhs;
    }
}

impl<T: TimeUnit + DivAssign<T::Inner>> DivAssign<T::Inner> for Duration<T> {
    #[inline]
    fn div_assign(&mut self, rhs: T::Inner) {
        self.0 /= rhs;
    }
}
