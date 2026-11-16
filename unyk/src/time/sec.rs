use core::{
    cmp,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use crate::{
    num::{float::Float, identity::AdditiveIdentity},
    ops::abs::Abs,
    time::unit::{FromUnits, IntoUnits, TimeUnit},
};

#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
#[cfg_attr(feature = "derive", derive(unyk_derive::FeatureEncoding))]
#[cfg_attr(feature = "derive", feature_encoding(crate = "crate::ml"))]
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
/// A finite floating-point count of seconds, with IEEE total ordering.
///
/// Negative zero precedes positive zero. Equality follows this same total order.
/// Construction, arithmetic, and deserialization reject NaNs and infinities.
pub struct Seconds<T: Float>(T);

impl<T: Float> Seconds<T> {
    /// Wraps finite seconds, panicking for NaN or infinity.
    #[inline]
    pub fn new(value: T) -> Self {
        Self::checked_new(value).expect("seconds must be finite")
    }
    /// Returns None for NaN or infinity.
    #[inline]
    pub fn checked_new(value: T) -> Option<Self> {
        value.is_finite().then_some(Self(value))
    }
    /// Extracts the stored seconds.
    #[inline]
    pub fn into_inner(self) -> T {
        self.0
    }
    /// Returns the stored seconds value.
    #[inline]
    pub fn inner(self) -> T {
        self.0
    }
}

impl<T: Float> From<T> for Seconds<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

macro_rules! impl_seconds_widening {
    ($source:ty => $target:ty, $convert:expr) => {
        impl From<$source> for Seconds<$target> {
            #[inline]
            fn from(value: $source) -> Self {
                Self::new(($convert)(value))
            }
        }

        impl From<Seconds<$source>> for Seconds<$target> {
            #[inline]
            fn from(value: Seconds<$source>) -> Self {
                value.into_inner().into()
            }
        }
    };
}

impl_seconds_widening!(f32 => f64, f64::from);

#[cfg(feature = "half")]
impl_seconds_widening!(half::f16 => f32, f32::from);
#[cfg(feature = "half")]
impl_seconds_widening!(half::bf16 => f32, f32::from);
#[cfg(feature = "half")]
impl_seconds_widening!(half::f16 => f64, |value| f64::from(f32::from(value)));
#[cfg(feature = "half")]
impl_seconds_widening!(half::bf16 => f64, |value| f64::from(f32::from(value)));

impl<T: Float> PartialEq for Seconds<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl<T: Float> PartialOrd for Seconds<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: Float> Ord for Seconds<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.0.total_cmp(other.0)
    }
}

impl<T: Float> Eq for Seconds<T> {}

impl<T: Float> Abs for Seconds<T>
where
    T: Abs,
{
    #[inline]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl<T: Float> AdditiveIdentity for Seconds<T> {
    const ZERO: Self = Self(T::ZERO);

    #[inline]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

impl<T: Float> TimeUnit for Seconds<T> {
    type Inner = T;
}

/// Constructs a value from floating-point seconds.
pub trait FromSeconds<T: Float>: FromUnits<Seconds<T>> + Sized {
    /// Constructs this value from seconds.
    #[inline]
    fn from_secs(x: Seconds<T>) -> Self {
        Self::from_units(x)
    }
}

/// Converts a value into floating-point seconds.
pub trait IntoSeconds<T: Float>: IntoUnits<Seconds<T>> + Sized {
    /// Returns this value represented as seconds.
    #[inline]
    fn into_secs(self) -> Seconds<T> {
        self.into_units()
    }
}

impl<T: Float> Div for Seconds<T> {
    type Output = T;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        self.0 / rhs.0
    }
}

impl<T: Float> Div<T> for Seconds<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: T) -> Self::Output {
        Self::new(self.0 / rhs)
    }
}

impl<T: Float> Add for Seconds<T> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.0 + rhs.0)
    }
}

impl<T: Float> Mul<T> for Seconds<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        Self::new(self.0 * rhs)
    }
}

impl<T: Float> Sub for Seconds<T> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.0 - rhs.0)
    }
}

impl<T: Float> Neg for Seconds<T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self::new(-self.0)
    }
}

impl<T: Float> AddAssign for Seconds<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::new(self.0 + rhs.0);
    }
}

impl<T: Float> SubAssign for Seconds<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::new(self.0 - rhs.0);
    }
}

impl<T: Float> MulAssign<T> for Seconds<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        *self = Self::new(self.0 * rhs);
    }
}

impl<T: Float> DivAssign<T> for Seconds<T> {
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        *self = Self::new(self.0 / rhs);
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Float + serde::Deserialize<'de>> serde::Deserialize<'de> for Seconds<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = T::deserialize(deserializer)?;
        Self::checked_new(value).ok_or_else(|| serde::de::Error::custom("seconds must be finite"))
    }
}
