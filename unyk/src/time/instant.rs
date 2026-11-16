use core::ops::{Add, AddAssign, Sub, SubAssign};

use crate::{
    num::{float::Float, identity::AdditiveIdentity, int::ZeroableInt},
    ops::{abs::Abs, cast::PrimitiveCast},
    time::{
        compound::Compound,
        duration::Duration,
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
/// A point in a user-defined time unit and clock domain.
pub struct Instant<T: TimeUnit>(T);

impl<S: Float> Instant<Seconds<S>> {
    /// Converts the stored seconds to another floating-point type using primitive-cast semantics.
    #[inline]
    pub fn inner_into<T: Float>(self) -> Instant<Seconds<T>>
    where
        S: PrimitiveCast<T>,
    {
        Instant::from_units(Seconds::new(self.0.into_inner().pcast()))
    }
}

impl<S: ZeroableInt, U: SubsecUnit> Instant<Subsecs<S, U>> {
    /// Converts the stored tick count to another integer type using primitive-cast semantics.
    #[inline]
    pub fn inner_into<T: ZeroableInt>(self) -> Instant<Subsecs<T, U>>
    where
        S: PrimitiveCast<T>,
    {
        Instant::from_units(Subsecs::new(self.0.inner().pcast()))
    }
}

impl<S: ZeroableInt, U: SubsecUnit> Instant<Compound<S, U>> {
    /// Converts the stored whole seconds to another integer type using primitive-cast semantics.
    #[inline]
    pub fn inner_into<T: ZeroableInt>(self) -> Instant<Compound<T, U>>
    where
        S: PrimitiveCast<T>,
        U::Unsigned: crate::ops::WrappingNeg<Output = U::Unsigned>
            + crate::ops::WrappingShl<u32, Output = U::Unsigned>
            + crate::ops::WrappingShr<u32, Output = U::Unsigned>,
    {
        let (secs, subsecs) = self.0.into_parts();
        Instant::from_units(Compound::new(secs.pcast(), subsecs))
    }
}

impl<T: TimeUnit> AdditiveIdentity for Instant<T> {
    const ZERO: Self = Self(T::ZERO);

    #[inline]
    fn is_zero(&self) -> bool {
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

impl<T: TimeUnit> From<T> for Instant<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::from_units(value)
    }
}

macro_rules! impl_instant_seconds_widening {
    ($source:ty => $target:ty) => {
        impl From<Instant<Seconds<$source>>> for Instant<Seconds<$target>> {
            #[inline]
            fn from(value: Instant<Seconds<$source>>) -> Self {
                Self::from_units(value.into_units().into())
            }
        }
    };
}

impl_instant_seconds_widening!(f32 => f64);
#[cfg(feature = "half")]
impl_instant_seconds_widening!(half::f16 => f32);
#[cfg(feature = "half")]
impl_instant_seconds_widening!(half::bf16 => f32);
#[cfg(feature = "half")]
impl_instant_seconds_widening!(half::f16 => f64);
#[cfg(feature = "half")]
impl_instant_seconds_widening!(half::bf16 => f64);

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
