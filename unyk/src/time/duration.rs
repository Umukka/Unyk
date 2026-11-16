use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{
    num::{float::Float, identity::AdditiveIdentity, int::ZeroableInt},
    ops::{abs::Abs, cast::PrimitiveCast},
    time::{
        compound::Compound,
        sec::{FromSeconds, IntoSeconds, Seconds},
        subsec::{SubsecUnit, Subsecs},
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

impl<S: Float> Duration<Seconds<S>> {
    /// Converts the stored seconds to another floating-point type using primitive-cast semantics.
    #[inline]
    pub fn inner_into<T: Float>(self) -> Duration<Seconds<T>>
    where
        S: PrimitiveCast<T>,
    {
        Duration::from_units(Seconds::new(self.0.into_inner().pcast()))
    }
}

impl<S: ZeroableInt, U: SubsecUnit> Duration<Subsecs<S, U>> {
    /// Converts the stored tick count to another integer type using primitive-cast semantics.
    #[inline]
    pub fn inner_into<T: ZeroableInt>(self) -> Duration<Subsecs<T, U>>
    where
        S: PrimitiveCast<T>,
    {
        Duration::from_units(Subsecs::new(self.0.inner().pcast()))
    }
}

impl<S: ZeroableInt, U: SubsecUnit> Duration<Compound<S, U>> {
    /// Converts the stored whole seconds to another integer type using primitive-cast semantics.
    #[inline]
    pub fn inner_into<T: ZeroableInt>(self) -> Duration<Compound<T, U>>
    where
        S: PrimitiveCast<T>,
        U::Unsigned: crate::ops::WrappingNeg<Output = U::Unsigned>
            + crate::ops::WrappingShl<u32, Output = U::Unsigned>
            + crate::ops::WrappingShr<u32, Output = U::Unsigned>,
    {
        let (secs, subsecs) = self.0.into_parts();
        Duration::from_units(Compound::new(secs.pcast(), subsecs))
    }
}

impl<T: TimeUnit> AdditiveIdentity for Duration<T> {
    const ZERO: Self = Self(T::ZERO);

    #[inline]
    fn is_zero(&self) -> bool {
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

impl<T: TimeUnit> From<T> for Duration<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::from_units(value)
    }
}

macro_rules! impl_duration_seconds_widening {
    ($source:ty => $target:ty) => {
        impl From<Duration<Seconds<$source>>> for Duration<Seconds<$target>> {
            #[inline]
            fn from(value: Duration<Seconds<$source>>) -> Self {
                Self::from_units(value.into_units().into())
            }
        }
    };
}

impl_duration_seconds_widening!(f32 => f64);
#[cfg(feature = "half")]
impl_duration_seconds_widening!(half::f16 => f32);
#[cfg(feature = "half")]
impl_duration_seconds_widening!(half::bf16 => f32);
#[cfg(feature = "half")]
impl_duration_seconds_widening!(half::f16 => f64);
#[cfg(feature = "half")]
impl_duration_seconds_widening!(half::bf16 => f64);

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
