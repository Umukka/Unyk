//! Fixed-dimension vectors with capability-based scalar operations.

use crate::{
    linalg::exact_dot,
    num::{
        float::Float,
        identity::{AdditiveIdentity, MultiplicativeIdentity},
        int::UnsignedInt,
    },
    ops::{
        WrappingShl, WrappingSub,
        abs::{
            Abs, AbsDiff, CheckedAbs, OverflowingAbs, SaturatingAbs, StrictAbs, UncheckedAbs,
            UnsignedAbs, WrappingAbs,
        },
        bits::BitCount,
        cmp::{Clamp, ClampMagnitude, IsEq},
        euclid::Euclid,
        exp::{Exp, Exp2, ExpM1},
        hyperbolic::{Acosh, Asinh, Atanh, Cosh, Sinh, Tanh},
        inv::Inv,
        log::{Ln, Ln1p, Log, Log2, Log10},
        mul_add::MulAdd,
        pow::Pow,
        root::{Cbrt, Hypot},
        sign::Signed,
        special::{Erf, Erfc, Gamma},
        sqrt::{CheckedISqrt, ISqrt, Sqrt},
        trig::{Acos, Asin, Atan, Atan2, Cos, Sin, SinCos, Tan},
    },
};
#[cfg(feature = "serde")]
use core::fmt::{Formatter, Result as FmtResult};
use core::ops::AddAssign;
use core::ops::DivAssign;
use core::ops::Index;
use core::ops::IndexMut;
use core::ops::MulAssign;
use core::ops::Rem;
use core::ops::RemAssign;
use core::ops::SubAssign;

use core::ops::{Add, Div, Mul, Neg, Sub};

/// A vector with `N` components of type `T`.
#[cfg_attr(feature = "derive", derive(unyk_derive::FeatureEncoding))]
#[cfg_attr(feature = "derive", feature_encoding(crate = "crate::ml"))]
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(transparent)]
pub struct Vector<T: Copy + PartialEq, const N: usize>([T; N]);

impl<T: Copy + PartialEq, const N: usize> Vector<T, N> {
    /// Creates a vector from an array of components.
    #[inline]
    pub const fn from_array(components: [T; N]) -> Self {
        Self(components)
    }

    /// Returns the vector components as an array.
    #[inline]
    pub const fn as_array(self) -> [T; N] {
        self.0
    }

    /// Returns the vector components as an array.
    #[inline]
    pub const fn into_array(self) -> [T; N] {
        self.0
    }

    /// Returns the component at `index`, or `None` if it is out of bounds.
    #[inline]
    pub const fn component(self, index: usize) -> Option<T> {
        if index < N { Some(self.0[index]) } else { None }
    }

    /// Returns a copy with the component at `index` replaced.
    ///
    /// # Panics
    /// Panics if `index >= N`.
    #[inline]
    pub const fn with_component(mut self, index: usize, value: T) -> Self {
        self.0[index] = value;
        self
    }

    /// Computes the dot product with `rhs`.
    #[inline]
    pub fn dot(self, rhs: Self) -> T
    where
        T: AdditiveIdentity + Add<Output = T> + Mul<Output = T>,
    {
        let mut sum = T::ZERO;
        let mut index = 0;
        while index < N {
            sum = sum + self.0[index] * rhs.0[index];
            index += 1;
        }
        sum
    }

    /// Linearly interpolates between this vector and `other`.
    ///
    /// Values of `t` outside `[0, 1]` extrapolate.
    #[inline]
    pub fn lerp(self, other: Self, t: T) -> Self
    where
        T: PartialOrd
            + AdditiveIdentity
            + MultiplicativeIdentity
            + Add<Output = T>
            + Sub<Output = T>
            + Mul<Output = T>,
    {
        if t == T::ZERO {
            return self;
        }
        if t == T::ONE {
            return other;
        }
        self.zip_map(other, |a, b| {
            if (a < T::ZERO) != (b < T::ZERO) {
                a * (T::ONE - t) + b * t
            } else {
                a + (b - a) * t
            }
        })
    }
}

impl<T: Copy + PartialEq + AdditiveIdentity, const N: usize> Vector<T, N> {
    /// The zero vector.
    pub const ZERO: Self = Self([T::ZERO; N]);
}

impl<T: Float, const N: usize> Vector<T, N> {
    /// Returns the vector's Euclidean length.
    #[inline]
    pub fn norm(self) -> T
    where
        T: Sqrt<Output = T> + Abs,
    {
        Norm::norm(self)
    }

    /// Squared Euclidean distance; may overflow or underflow.
    #[inline]
    pub fn distance_squared(self, other: Self) -> T {
        (self - other).norm_squared()
    }

    /// Euclidean distance. Subtraction can overflow if the true distance is too large.
    #[inline]
    pub fn distance(self, other: Self) -> T
    where
        T: Sqrt<Output = T> + Abs,
    {
        (self - other).norm()
    }

    /// Compares every component with the scalar epsilon comparison.
    #[inline]
    pub fn is_eq<const E: u32>(self, other: Self) -> bool
    where
        T: IsEq,
    {
        IsEq::is_eq::<E>(self, other)
    }

    /// Returns this vector scaled to unit length.
    ///
    /// Panics if the vector is zero or contains a non-finite component.
    #[inline]
    pub fn normalize(self) -> Self
    where
        T: Abs + Sqrt<Output = T>,
    {
        self.try_normalize()
            .expect("cannot normalize a zero or non-finite vector")
    }

    /// Returns this vector scaled to unit length, or `None` if it is zero or
    /// contains a non-finite component.
    #[inline]
    pub fn try_normalize(self) -> Option<Self>
    where
        T: Abs + Sqrt<Output = T>,
    {
        Normalize::try_normalize(self)
    }

    /// Reflects this vector across a plane with normal `normal`.
    ///
    /// The normal need not be unit length. Panics if it is zero or contains a
    /// non-finite component.
    pub fn reflect(self, normal: Self) -> Self
    where
        T: MulAdd<Output = T> + Abs + Sqrt<Output = T> + Signed,
        T::Bits: WrappingShl<u32, Output = T::Bits> + WrappingSub<Output = T::Bits> + BitCount,
    {
        let normal = normal
            .try_normalize()
            .expect("reflection normal must be finite and nonzero");
        if !self.is_finite() {
            return self - normal * ((T::ONE + T::ONE) * self.dot(normal));
        }
        let (dot, scale) = self.projection_dot(normal);
        self.zip_map(normal, |component, direction| {
            let factor = direction * scale;
            let correction = factor * dot;
            // Avoid forming 2*dot, and retain original small components.
            MulAdd::mul_add(-factor, dot, component - correction)
        })
    }

    /// Projects this vector onto the direction of `onto`.
    ///
    /// `onto` need not be unit length. Panics if it is zero or contains a
    /// non-finite component.
    #[inline]
    pub fn project(self, onto: Self) -> Self
    where
        T: Abs + Sqrt<Output = T> + Signed,
        T::Bits: WrappingShl<u32, Output = T::Bits> + WrappingSub<Output = T::Bits> + BitCount,
    {
        let onto = onto
            .try_normalize()
            .expect("projection direction must be finite and nonzero");
        if !self.is_finite() {
            return onto * self.dot(onto);
        }
        let (dot, scale) = self.projection_dot(onto);
        onto.map(|direction| (direction * scale) * dot)
    }

    /// Returns `true` if every component is finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.iter().all(|component| component.is_finite())
    }
}

impl<T: Copy + PartialEq + Add<Output = T>, const N: usize> Add<T> for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: T) -> Self::Output {
        Self(self.0.map(|component| component + rhs))
    }
}

impl<T: Copy + PartialEq + Add<Output = T>, const N: usize> Add for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|index| self.0[index] + rhs.0[index]))
    }
}

impl<T: Copy + PartialEq + Sub<Output = T>, const N: usize> Sub<T> for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: T) -> Self::Output {
        Self(self.0.map(|component| component - rhs))
    }
}

impl<T: Copy + PartialEq + Sub<Output = T>, const N: usize> Sub for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|index| self.0[index] - rhs.0[index]))
    }
}

impl<T: Copy + PartialEq + Mul<Output = T>, const N: usize> Mul<T> for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        Self(self.0.map(|component| component * rhs))
    }
}

impl<T: Copy + PartialEq + Div<Output = T>, const N: usize> Div<T> for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: T) -> Self::Output {
        Self(self.0.map(|component| component / rhs))
    }
}

impl<T: Copy + PartialEq + Neg<Output = T>, const N: usize> Neg for Vector<T, N> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(self.0.map(|component| -component))
    }
}

impl<T: Copy + PartialEq + Abs, const N: usize> Abs for Vector<T, N> {
    #[inline]
    fn abs(self) -> Self {
        Self(self.0.map(Abs::abs))
    }
}

impl<
    U: Copy + PartialEq + UnsignedInt,
    T: Copy + PartialEq + UnsignedAbs<Output = U>,
    const N: usize,
> UnsignedAbs for Vector<T, N>
{
    type Output = Vector<U, N>;

    #[inline]
    fn unsigned_abs(self) -> Self::Output {
        Vector(self.0.map(UnsignedAbs::unsigned_abs))
    }
}

impl<T: Copy + PartialEq, const N: usize> AdditiveIdentity for Vector<T, N>
where
    T: AdditiveIdentity,
{
    const ZERO: Self = Self([T::ZERO; N]);

    #[inline]
    fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }
}

impl<T: Copy + PartialEq, const N: usize> From<[T; N]> for Vector<T, N> {
    #[inline]
    fn from(components: [T; N]) -> Self {
        Self::from_array(components)
    }
}

impl<T: Copy + PartialEq, const N: usize> From<Vector<T, N>> for [T; N] {
    #[inline]
    fn from(vector: Vector<T, N>) -> Self {
        vector.into_array()
    }
}

impl<T: Copy + PartialEq> Vector<T, 2> {
    /// Creates a two-dimensional vector from its `x` and `y` components.
    #[inline]
    pub const fn new(x: T, y: T) -> Self {
        Self::from_array([x, y])
    }

    /// Returns the `x` component.
    #[inline]
    pub const fn x(self) -> T {
        self.0[0]
    }

    /// Returns the `y` component.
    #[inline]
    pub const fn y(self) -> T {
        self.0[1]
    }

    /// Returns a copy with its `x` component replaced.
    #[inline]
    pub const fn with_x(self, x: T) -> Self {
        Self::new(x, self.y())
    }

    /// Returns a copy with its `y` component replaced.
    #[inline]
    pub const fn with_y(self, y: T) -> Self {
        Self::new(self.x(), y)
    }
}

impl<T: Copy + PartialEq + Mul<Output = T> + Sub<Output = T>> Vector<T, 2> {
    /// Computes the 2D cross product, the signed determinant of the vectors.
    #[inline]
    pub fn cross(self, rhs: Self) -> T {
        self.x() * rhs.y() - self.y() * rhs.x()
    }
}

impl<T: Copy + PartialEq> Vector<T, 3> {
    /// Creates a three-dimensional vector from its `x`, `y`, and `z` components.
    #[inline]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self::from_array([x, y, z])
    }

    /// Returns the `x` component.
    #[inline]
    pub const fn x(self) -> T {
        self.0[0]
    }

    /// Returns the `y` component.
    #[inline]
    pub const fn y(self) -> T {
        self.0[1]
    }

    /// Returns the `z` component.
    #[inline]
    pub const fn z(self) -> T {
        self.0[2]
    }

    /// Returns a copy with its `x` component replaced.
    #[inline]
    pub const fn with_x(self, x: T) -> Self {
        Self::new(x, self.y(), self.z())
    }

    /// Returns a copy with its `y` component replaced.
    #[inline]
    pub const fn with_y(self, y: T) -> Self {
        Self::new(self.x(), y, self.z())
    }

    /// Returns a copy with its `z` component replaced.
    #[inline]
    pub const fn with_z(self, z: T) -> Self {
        Self::new(self.x(), self.y(), z)
    }
}

impl<T: Copy + PartialEq + Mul<Output = T> + Sub<Output = T>> Vector<T, 3> {
    /// Computes the cross product with `rhs`.
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y() * rhs.z() - self.z() * rhs.y(),
            self.z() * rhs.x() - self.x() * rhs.z(),
            self.x() * rhs.y() - self.y() * rhs.x(),
        )
    }
}

impl<T: Copy + PartialEq> Vector<T, 4> {
    /// Creates a four-dimensional vector from its `x`, `y`, `z`, and `w` components.
    #[inline]
    pub const fn new(x: T, y: T, z: T, w: T) -> Self {
        Self::from_array([x, y, z, w])
    }

    /// Returns the `x` component.
    #[inline]
    pub const fn x(self) -> T {
        self.0[0]
    }

    /// Returns the `y` component.
    #[inline]
    pub const fn y(self) -> T {
        self.0[1]
    }

    /// Returns the `z` component.
    #[inline]
    pub const fn z(self) -> T {
        self.0[2]
    }

    /// Returns the `w` component.
    #[inline]
    pub const fn w(self) -> T {
        self.0[3]
    }

    /// Returns a copy with its `x` component replaced.
    #[inline]
    pub const fn with_x(self, x: T) -> Self {
        Self::new(x, self.y(), self.z(), self.w())
    }

    /// Returns a copy with its `y` component replaced.
    #[inline]
    pub const fn with_y(self, y: T) -> Self {
        Self::new(self.x(), y, self.z(), self.w())
    }

    /// Returns a copy with its `z` component replaced.
    #[inline]
    pub const fn with_z(self, z: T) -> Self {
        Self::new(self.x(), self.y(), z, self.w())
    }

    /// Returns a copy with its `w` component replaced.
    #[inline]
    pub const fn with_w(self, w: T) -> Self {
        Self::new(self.x(), self.y(), self.z(), w)
    }
}

impl<T: Copy + PartialEq> Vector<T, 5> {
    /// Creates a five-dimensional vector from its ordered components.
    #[inline]
    pub const fn new(x: T, y: T, z: T, w: T, v: T) -> Self {
        Self::from_array([x, y, z, w, v])
    }

    /// Returns the `x` component.
    #[inline]
    pub const fn x(self) -> T {
        self.0[0]
    }

    /// Returns the `y` component.
    #[inline]
    pub const fn y(self) -> T {
        self.0[1]
    }

    /// Returns the `z` component.
    #[inline]
    pub const fn z(self) -> T {
        self.0[2]
    }

    /// Returns the `w` component.
    #[inline]
    pub const fn w(self) -> T {
        self.0[3]
    }

    /// Returns a copy with its `x` component replaced.
    #[inline]
    pub const fn with_x(self, x: T) -> Self {
        Self::new(x, self.y(), self.z(), self.w(), self.0[4])
    }

    /// Returns a copy with its `y` component replaced.
    #[inline]
    pub const fn with_y(self, y: T) -> Self {
        Self::new(self.x(), y, self.z(), self.w(), self.0[4])
    }

    /// Returns a copy with its `z` component replaced.
    #[inline]
    pub const fn with_z(self, z: T) -> Self {
        Self::new(self.x(), self.y(), z, self.w(), self.0[4])
    }

    /// Returns a copy with its `w` component replaced.
    #[inline]
    pub const fn with_w(self, w: T) -> Self {
        Self::new(self.x(), self.y(), self.z(), w, self.0[4])
    }
}

impl<T: Copy + PartialEq> Vector<T, 6> {
    /// Creates a six-dimensional vector from its ordered components.
    #[inline]
    pub const fn new(x: T, y: T, z: T, w: T, v: T, u: T) -> Self {
        Self::from_array([x, y, z, w, v, u])
    }

    /// Returns the `x` component.
    #[inline]
    pub const fn x(self) -> T {
        self.0[0]
    }

    /// Returns the `y` component.
    #[inline]
    pub const fn y(self) -> T {
        self.0[1]
    }

    /// Returns the `z` component.
    #[inline]
    pub const fn z(self) -> T {
        self.0[2]
    }

    /// Returns the `w` component.
    #[inline]
    pub const fn w(self) -> T {
        self.0[3]
    }

    /// Returns a copy with its `x` component replaced.
    #[inline]
    pub const fn with_x(self, x: T) -> Self {
        Self::new(x, self.y(), self.z(), self.w(), self.0[4], self.0[5])
    }

    /// Returns a copy with its `y` component replaced.
    #[inline]
    pub const fn with_y(self, y: T) -> Self {
        Self::new(self.x(), y, self.z(), self.w(), self.0[4], self.0[5])
    }

    /// Returns a copy with its `z` component replaced.
    #[inline]
    pub const fn with_z(self, z: T) -> Self {
        Self::new(self.x(), self.y(), z, self.w(), self.0[4], self.0[5])
    }

    /// Returns a copy with its `w` component replaced.
    #[inline]
    pub const fn with_w(self, w: T) -> Self {
        Self::new(self.x(), self.y(), self.z(), w, self.0[4], self.0[5])
    }
}

/// A generic vector with `N` components.
pub type VecN<T, const N: usize> = Vector<T, N>;

/// A two-dimensional vector with components of type `T`.
pub type Vec2<T> = Vector<T, 2>;
/// A three-dimensional vector with components of type `T`.
pub type Vec3<T> = Vector<T, 3>;
/// A four-dimensional vector with components of type `T`.
pub type Vec4<T> = Vector<T, 4>;
/// A five-dimensional vector with components of type `T`.
pub type Vec5<T> = Vector<T, 5>;
/// A six-dimensional vector with components of type `T`.
pub type Vec6<T> = Vector<T, 6>;

/// A two-dimensional vector with `f32` components.
pub type Vec2f32 = Vec2<f32>;
/// A two-dimensional vector with `f64` components.
pub type Vec2f64 = Vec2<f64>;
/// A three-dimensional vector with `f32` components.
pub type Vec3f32 = Vec3<f32>;
/// A three-dimensional vector with `f64` components.
pub type Vec3f64 = Vec3<f64>;
/// A four-dimensional vector with `f32` components.
pub type Vec4f32 = Vec4<f32>;
/// A four-dimensional vector with `f64` components.
pub type Vec4f64 = Vec4<f64>;
/// A five-dimensional vector with `f32` components.
pub type Vec5f32 = Vec5<f32>;
/// A five-dimensional vector with `f64` components.
pub type Vec5f64 = Vec5<f64>;
/// A six-dimensional vector with `f32` components.
pub type Vec6f32 = Vec6<f32>;
/// A six-dimensional vector with `f64` components.
pub type Vec6f64 = Vec6<f64>;

impl<const N: usize> From<Vector<f32, N>> for Vector<f64, N> {
    #[inline]
    fn from(vector: Vector<f32, N>) -> Self {
        Self(vector.0.map(f64::from))
    }
}

impl<const N: usize> From<Vector<f64, N>> for Vector<f32, N> {
    #[inline]
    fn from(vector: Vector<f64, N>) -> Self {
        Self(vector.0.map(|component| component as f32))
    }
}

/// Euclidean norm capability.
pub trait Norm {
    /// Scalar length type.
    type Output;
    /// Returns the Euclidean length, with infinity taking precedence over NaN.
    fn norm(self) -> Self::Output;
}
/// Normalization of finite, nonzero values.
pub trait Normalize: Sized {
    /// Returns a unit value, or None for zero/non-finite input.
    fn try_normalize(self) -> Option<Self>;
    /// Returns a unit value, panicking on zero/non-finite input.
    #[inline]
    fn normalize(self) -> Self {
        self.try_normalize()
            .expect("cannot normalize a zero or non-finite value")
    }
}
impl<T: Float, const N: usize> Norm for Vector<T, N>
where
    T: Sqrt<Output = T> + Abs,
{
    type Output = T;
    fn norm(self) -> T {
        if self.0.iter().any(|x| x.is_infinite()) {
            return T::INFINITY;
        }
        if self.0.iter().any(|x| x.is_nan()) {
            return T::NAN;
        }
        let scale = self.max_abs_component();
        if scale == T::ZERO {
            return T::ZERO;
        }
        let scaled = self / scale;
        scale * scaled.dot(scaled).sqrt()
    }
}
impl<T: Float, const N: usize> Normalize for Vector<T, N>
where
    T: Abs + Sqrt<Output = T>,
{
    fn try_normalize(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }

        let mut scale = T::ZERO;
        for component in self.0 {
            let magnitude = component.abs();
            if magnitude > scale {
                scale = magnitude;
            }
        }
        if scale.is_zero() {
            return None;
        }
        let scaled = self / scale;
        let scaled_norm = scaled.dot(scaled).sqrt();
        if !scaled_norm.is_finite() || scaled_norm.is_zero() {
            return None;
        }
        Some(scaled / scaled_norm)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    // Accumulate products before rounding, so cancellation cannot expose the
    // rounding error of enormous intermediate products or overflowed sums.
    #[inline]
    /// Computes the exact finite dot accumulation used by projection and reflection.
    fn projection_dot(self, direction: Self) -> (T, T)
    where
        T::Bits: WrappingShl<u32, Output = T::Bits> + WrappingSub<Output = T::Bits> + BitCount,
        T: Signed,
    {
        exact_dot::projection_dot(&self.0, &direction.0)
    }

    /// Returns the largest component magnitude, starting from zero.
    fn max_abs_component(self) -> T
    where
        T: Abs,
    {
        let mut scale = T::ZERO;
        for value in self.0 {
            if value.abs() > scale {
                scale = value.abs();
            }
        }
        scale
    }
}
impl<T: Copy + PartialEq, const N: usize> Vector<T, N> {
    /// Applies a function to every component.
    #[inline]
    pub fn map<U: Copy + PartialEq>(self, f: impl FnMut(T) -> U) -> Vector<U, N> {
        Vector(self.0.map(f))
    }
    /// Combines corresponding components.
    #[inline]
    pub fn zip_map<U: Copy + PartialEq, V: Copy + PartialEq>(
        self,
        other: Vector<U, N>,
        mut f: impl FnMut(T, U) -> V,
    ) -> Vector<V, N> {
        Vector(core::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
    /// Squared Euclidean length; may overflow or underflow.
    #[inline]
    pub fn norm_squared(self) -> T
    where
        T: AdditiveIdentity + Add<Output = T> + Mul<Output = T>,
    {
        self.dot(self)
    }
}
impl<T: Copy + PartialEq, const N: usize> Index<usize> for Vector<T, N> {
    type Output = T;
    #[inline]
    fn index(&self, i: usize) -> &T {
        &self.0[i]
    }
}
impl<T: Copy + PartialEq, const N: usize> IndexMut<usize> for Vector<T, N> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.0[i]
    }
}
impl<T: Copy + PartialEq + Mul<Output = T>, const N: usize> Mul for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.zip_map(rhs, |a, b| a * b)
    }
}
impl<T: Copy + PartialEq + Div<Output = T>, const N: usize> Div for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.zip_map(rhs, |a, b| a / b)
    }
}
impl<T: Copy + PartialEq + Rem<Output = T>, const N: usize> Rem for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn rem(self, rhs: Self) -> Self {
        self.zip_map(rhs, |a, b| a % b)
    }
}
impl<T: Copy + PartialEq + Rem<Output = T>, const N: usize> Rem<T> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn rem(self, rhs: T) -> Self {
        self.map(|x| x % rhs)
    }
}
impl<T: Copy + PartialEq + AddAssign, const N: usize> AddAssign<Self> for Vector<T, N> {
    fn add_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] += rhs.0[i];
        }
    }
}
impl<T: Copy + PartialEq + AddAssign, const N: usize> AddAssign<T> for Vector<T, N> {
    fn add_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.0[i] += rhs;
        }
    }
}
impl<T: Copy + PartialEq + SubAssign, const N: usize> SubAssign<Self> for Vector<T, N> {
    fn sub_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] -= rhs.0[i];
        }
    }
}
impl<T: Copy + PartialEq + SubAssign, const N: usize> SubAssign<T> for Vector<T, N> {
    fn sub_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.0[i] -= rhs;
        }
    }
}
impl<T: Copy + PartialEq + MulAssign, const N: usize> MulAssign<Self> for Vector<T, N> {
    fn mul_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] *= rhs.0[i];
        }
    }
}
impl<T: Copy + PartialEq + MulAssign, const N: usize> MulAssign<T> for Vector<T, N> {
    fn mul_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.0[i] *= rhs;
        }
    }
}
impl<T: Copy + PartialEq + DivAssign, const N: usize> DivAssign<Self> for Vector<T, N> {
    fn div_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] /= rhs.0[i];
        }
    }
}
impl<T: Copy + PartialEq + DivAssign, const N: usize> DivAssign<T> for Vector<T, N> {
    fn div_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.0[i] /= rhs;
        }
    }
}
impl<T: Copy + PartialEq + RemAssign, const N: usize> RemAssign<Self> for Vector<T, N> {
    fn rem_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] %= rhs.0[i];
        }
    }
}
impl<T: Copy + PartialEq + RemAssign, const N: usize> RemAssign<T> for Vector<T, N> {
    fn rem_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.0[i] %= rhs;
        }
    }
}
impl<T: Copy + PartialEq + Inv<Output = T>, const N: usize> Inv for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn inv(self) -> Self {
        self.map(Inv::inv)
    }
}
impl<T: Copy + PartialEq + Sqrt<Output = T>, const N: usize> Sqrt for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn sqrt(self) -> Self {
        self.map(Sqrt::sqrt)
    }
}
impl<T: Copy + PartialEq + Cbrt<Output = T>, const N: usize> Cbrt for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn cbrt(self) -> Self {
        self.map(Cbrt::cbrt)
    }
}
impl<T: Copy + PartialEq + Exp<Output = T>, const N: usize> Exp for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn exp(self) -> Self {
        self.map(Exp::exp)
    }
}
impl<T: Copy + PartialEq + Exp2<Output = T>, const N: usize> Exp2 for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn exp2(self) -> Self {
        self.map(Exp2::exp2)
    }
}
impl<T: Copy + PartialEq + ExpM1<Output = T>, const N: usize> ExpM1 for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn exp_m1(self) -> Self {
        self.map(ExpM1::exp_m1)
    }
}
impl<T: Copy + PartialEq + Ln<Output = T>, const N: usize> Ln for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn ln(self) -> Self {
        self.map(Ln::ln)
    }
}
impl<T: Copy + PartialEq + Ln1p<Output = T>, const N: usize> Ln1p for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn ln_1p(self) -> Self {
        self.map(Ln1p::ln_1p)
    }
}
impl<T: Copy + PartialEq + Log2<Output = T>, const N: usize> Log2 for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn log2(self) -> Self {
        self.map(Log2::log2)
    }
}
impl<T: Copy + PartialEq + Log10<Output = T>, const N: usize> Log10 for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn log10(self) -> Self {
        self.map(Log10::log10)
    }
}
impl<T: Copy + PartialEq + Sin<Output = T>, const N: usize> Sin for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn sin(self) -> Self {
        self.map(Sin::sin)
    }
}
impl<T: Copy + PartialEq + Cos<Output = T>, const N: usize> Cos for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn cos(self) -> Self {
        self.map(Cos::cos)
    }
}
impl<T: Copy + PartialEq + Tan<Output = T>, const N: usize> Tan for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn tan(self) -> Self {
        self.map(Tan::tan)
    }
}
impl<T: Copy + PartialEq + Asin<Output = T>, const N: usize> Asin for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn asin(self) -> Self {
        self.map(Asin::asin)
    }
}
impl<T: Copy + PartialEq + Acos<Output = T>, const N: usize> Acos for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn acos(self) -> Self {
        self.map(Acos::acos)
    }
}
impl<T: Copy + PartialEq + Atan<Output = T>, const N: usize> Atan for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn atan(self) -> Self {
        self.map(Atan::atan)
    }
}
impl<T: Copy + PartialEq + Sinh<Output = T>, const N: usize> Sinh for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn sinh(self) -> Self {
        self.map(Sinh::sinh)
    }
}
impl<T: Copy + PartialEq + Cosh<Output = T>, const N: usize> Cosh for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn cosh(self) -> Self {
        self.map(Cosh::cosh)
    }
}
impl<T: Copy + PartialEq + Tanh<Output = T>, const N: usize> Tanh for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn tanh(self) -> Self {
        self.map(Tanh::tanh)
    }
}
impl<T: Copy + PartialEq + Asinh<Output = T>, const N: usize> Asinh for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn asinh(self) -> Self {
        self.map(Asinh::asinh)
    }
}
impl<T: Copy + PartialEq + Acosh<Output = T>, const N: usize> Acosh for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn acosh(self) -> Self {
        self.map(Acosh::acosh)
    }
}
impl<T: Copy + PartialEq + Atanh<Output = T>, const N: usize> Atanh for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn atanh(self) -> Self {
        self.map(Atanh::atanh)
    }
}
impl<T: Copy + PartialEq + Erf<Output = T>, const N: usize> Erf for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn erf(self) -> Self {
        self.map(Erf::erf)
    }
}
impl<T: Copy + PartialEq + Erfc<Output = T>, const N: usize> Erfc for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn erfc(self) -> Self {
        self.map(Erfc::erfc)
    }
}
impl<T: Copy + PartialEq + Gamma<Output = T>, const N: usize> Gamma for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn gamma(self) -> Self {
        self.map(Gamma::gamma)
    }
}
impl<T: Copy + PartialEq + WrappingAbs, const N: usize> WrappingAbs for Vector<T, N> {
    #[inline]
    fn wrapping_abs(self) -> Self {
        self.map(WrappingAbs::wrapping_abs)
    }
}
impl<T: Copy + PartialEq + SaturatingAbs, const N: usize> SaturatingAbs for Vector<T, N> {
    #[inline]
    fn saturating_abs(self) -> Self {
        self.map(SaturatingAbs::saturating_abs)
    }
}
impl<T: Copy + PartialEq + StrictAbs, const N: usize> StrictAbs for Vector<T, N> {
    #[inline]
    fn strict_abs(self) -> Self {
        self.map(StrictAbs::strict_abs)
    }
}

impl<T: Copy + PartialEq + AbsDiff, const N: usize> AbsDiff for Vector<T, N>
where
    T::Output: Copy + PartialEq,
{
    type Output = Vector<T::Output, N>;
    #[inline]
    fn abs_diff(self, rhs: Self) -> Self::Output {
        self.zip_map(rhs, AbsDiff::abs_diff)
    }
}
impl<T: Copy + PartialEq + CheckedAbs, const N: usize> CheckedAbs for Vector<T, N> {
    fn checked_abs(self) -> Option<Self> {
        let mut result = self;
        for x in &mut result.0 {
            *x = x.checked_abs()?;
        }
        Some(result)
    }
}
// SAFETY: every component must satisfy the scalar checked_abs precondition.
unsafe impl<T: Copy + PartialEq + UncheckedAbs, const N: usize> UncheckedAbs for Vector<T, N> {
    #[inline]
    unsafe fn unchecked_abs(self) -> Self {
        self.map(|x| unsafe { x.unchecked_abs() })
    }
}
impl<T: Copy + PartialEq + OverflowingAbs, const N: usize> OverflowingAbs for Vector<T, N> {
    #[inline]
    fn overflowing_abs(self) -> (Self, bool) {
        let mut overflow = false;
        let result = self.map(|x| {
            let (x, o) = x.overflowing_abs();
            overflow |= o;
            x
        });
        (result, overflow)
    }
}
impl<T: Copy + PartialEq + Clamp, const N: usize> Clamp for Vector<T, N> {
    #[inline]
    fn clamp(self, min: Self, max: Self) -> Self {
        Vector(core::array::from_fn(|i| {
            Clamp::clamp(self.0[i], min.0[i], max.0[i])
        }))
    }
}
impl<T: Float, const N: usize> ClampMagnitude<T> for Vector<T, N>
where
    T: Sqrt<Output = T> + Abs,
{
    #[inline]
    fn clamp_magnitude(self, limit: T) -> Self {
        assert!(limit >= T::ZERO, "limit must be non-negative");
        assert!(self.is_finite(), "vector must be finite");
        if self.norm() <= limit {
            self
        } else {
            self.normalize() * limit
        }
    }
}
impl<T: Copy + PartialEq + IsEq, const N: usize> IsEq for Vector<T, N> {
    #[inline]
    fn is_eq<const E: u32>(self, other: Self) -> bool {
        (0..N).all(|i| self.0[i].is_eq::<E>(other.0[i]))
    }
}
impl<T: Copy + PartialEq + MultiplicativeIdentity, const N: usize> MultiplicativeIdentity
    for Vector<T, N>
{
    const ONE: Self = Self([T::ONE; N]);
    #[inline]
    fn is_one(&self) -> bool {
        self.0.iter().all(|x| x.is_one())
    }
}
impl<T: Copy + PartialEq + MulAdd<Output = T>, const N: usize> MulAdd for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Vector(core::array::from_fn(|i| {
            MulAdd::mul_add(self.0[i], a.0[i], b.0[i])
        }))
    }
}
impl<T: Copy + PartialEq + SinCos<Output = T>, const N: usize> SinCos for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let pairs = self.0.map(SinCos::sin_cos);
        (Self(pairs.map(|p| p.0)), Self(pairs.map(|p| p.1)))
    }
}
impl<T: Copy + PartialEq + Pow<T, Output = T>, const N: usize> Pow<Self> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn pow(self, rhs: Self) -> Self {
        Vector(core::array::from_fn(|i| Pow::pow(self.0[i], rhs.0[i])))
    }
}
impl<T: Copy + PartialEq + Pow<T, Output = T>, const N: usize> Pow<T> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn pow(self, rhs: T) -> Self {
        Vector(core::array::from_fn(|i| Pow::pow(self.0[i], rhs)))
    }
}
impl<T: Copy + PartialEq + Log<T, Output = T>, const N: usize> Log<Self> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn log(self, rhs: Self) -> Self {
        Vector(core::array::from_fn(|i| Log::log(self.0[i], rhs.0[i])))
    }
}
impl<T: Copy + PartialEq + Log<T, Output = T>, const N: usize> Log<T> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn log(self, rhs: T) -> Self {
        Vector(core::array::from_fn(|i| Log::log(self.0[i], rhs)))
    }
}
impl<T: Copy + PartialEq + Atan2<T, Output = T>, const N: usize> Atan2<Self> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn atan2(self, rhs: Self) -> Self {
        Vector(core::array::from_fn(|i| Atan2::atan2(self.0[i], rhs.0[i])))
    }
}
impl<T: Copy + PartialEq + Atan2<T, Output = T>, const N: usize> Atan2<T> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn atan2(self, rhs: T) -> Self {
        Vector(core::array::from_fn(|i| Atan2::atan2(self.0[i], rhs)))
    }
}
impl<T: Copy + PartialEq + Hypot<Output = T>, const N: usize> Hypot<Self> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn hypot(self, rhs: Self) -> Self {
        Vector(core::array::from_fn(|i| Hypot::hypot(self.0[i], rhs.0[i])))
    }
}
impl<T: Copy + PartialEq + Hypot<Output = T>, const N: usize> Hypot<T> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn hypot(self, rhs: T) -> Self {
        Vector(core::array::from_fn(|i| Hypot::hypot(self.0[i], rhs)))
    }
}
impl<T: Copy + PartialEq> Vector<T, 5> {
    /// Returns the v component.
    #[inline]
    pub const fn v(self) -> T {
        self.0[4]
    }
    /// Replaces the v component.
    #[inline]
    pub const fn with_v(self, value: T) -> Self {
        self.with_component(4, value)
    }
}
impl<T: Copy + PartialEq> Vector<T, 6> {
    /// Returns the v component.
    #[inline]
    pub const fn v(self) -> T {
        self.0[4]
    }
    /// Replaces the v component.
    #[inline]
    pub const fn with_v(self, value: T) -> Self {
        self.with_component(4, value)
    }
}
impl<T: Copy + PartialEq> Vector<T, 6> {
    /// Returns the u component.
    #[inline]
    pub const fn u(self) -> T {
        self.0[5]
    }
    /// Replaces the u component.
    #[inline]
    pub const fn with_u(self, value: T) -> Self {
        self.with_component(5, value)
    }
}

#[cfg(feature = "serde")]
impl<T: serde::Serialize + Copy + PartialEq, const N: usize> serde::Serialize for Vector<T, N> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeTuple;

        let mut tuple = serializer.serialize_tuple(N)?;
        for component in &self.0 {
            tuple.serialize_element(component)?;
        }
        tuple.end()
    }
}

#[cfg(feature = "serde")]
/// Owns the initialized prefix of vector deserialization storage during unwinding.
struct ArrayInitGuard<T, const N: usize> {
    /// Deserialization storage whose initialized prefix is tracked separately.
    components: [core::mem::MaybeUninit<T>; N],
    /// Number of fully constructed, owned elements at the start of `components`.
    initialized: usize,
}

#[cfg(feature = "serde")]
impl<T, const N: usize> ArrayInitGuard<T, N> {
    #[inline]
    /// Creates empty deserialization storage with no initialized components.
    fn new() -> Self {
        Self {
            components: [const { core::mem::MaybeUninit::uninit() }; N],
            initialized: 0,
        }
    }

    #[inline]
    /// Initializes the next component; callers ensure fewer than `N` components exist.
    fn push(&mut self, value: T) {
        self.components[self.initialized].write(value);
        self.initialized += 1;
    }

    #[inline]
    /// Reports the prefix length that will be dropped on incomplete deserialization.
    fn initialized(&self) -> usize {
        self.initialized
    }

    #[inline]
    /// Transfers all `N` initialized elements into an array; the visitor must first fill the guard.
    fn into_array(mut self) -> [T; N] {
        // SAFETY: the visitor only calls this after initializing all N elements.
        let components = unsafe { core::ptr::read(self.components.as_ptr().cast::<[T; N]>()) };
        self.initialized = 0;
        components
    }
}

#[cfg(feature = "serde")]
impl<T, const N: usize> Drop for ArrayInitGuard<T, N> {
    fn drop(&mut self) {
        for component in &mut self.components[..self.initialized] {
            // SAFETY: elements before initialized have been written exactly once.
            unsafe { component.assume_init_drop() };
        }
    }
}

#[cfg(feature = "serde")]
/// Deserializes exactly `N` scalar components into a fixed-size vector.
struct VectorVisitor<T, const N: usize>(core::marker::PhantomData<T>);

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + Copy + PartialEq, const N: usize> serde::de::Visitor<'de>
    for VectorVisitor<T, N>
{
    type Value = Vector<T, N>;

    fn expecting(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        write!(formatter, "a sequence of {N} vector components")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut components = ArrayInitGuard::<T, N>::new();
        while components.initialized() < N {
            let Some(component) = sequence.next_element()? else {
                return Err(serde::de::Error::invalid_length(
                    components.initialized(),
                    &self,
                ));
            };
            components.push(component);
        }
        if sequence.next_element::<serde::de::IgnoredAny>()?.is_some() {
            return Err(serde::de::Error::invalid_length(N + 1, &self));
        }

        // SAFETY: the guard contains exactly N initialized components here.
        let components = components.into_array();
        Ok(Vector::from_array(components))
    }
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + Copy + PartialEq, const N: usize> serde::Deserialize<'de>
    for Vector<T, N>
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_tuple(N, VectorVisitor(core::marker::PhantomData))
    }
}

/// Implements elementwise signed-integer vector powers for the listed scalar types.
macro_rules! vector_integer_power { ($($ty:ty),+) => {$(
impl<const N:usize> Pow<i32> for Vector<$ty,N> {
 type Output=Self;
 #[inline]
 fn pow(self,exponent:i32)->Self { self.map(|x| Pow::pow(x,exponent)) }
}
)+}; }
vector_integer_power!(f32, f64);

impl<T: Copy + PartialEq + Euclid, const N: usize> Euclid for Vector<T, N> {
    #[inline]
    fn div_euclid(self, rhs: Self) -> Self {
        self.zip_map(rhs, Euclid::div_euclid)
    }
    #[inline]
    fn rem_euclid(self, rhs: Self) -> Self {
        self.zip_map(rhs, Euclid::rem_euclid)
    }
    #[inline]
    fn div_rem_euclid(self, rhs: Self) -> (Self, Self) {
        let pairs =
            core::array::from_fn::<_, N, _>(|i| Euclid::div_rem_euclid(self.0[i], rhs.0[i]));
        (Self(pairs.map(|p| p.0)), Self(pairs.map(|p| p.1)))
    }
}
impl<T: Copy + PartialEq + ISqrt, const N: usize> ISqrt for Vector<T, N> {
    #[inline]
    fn isqrt(self) -> Self {
        self.map(ISqrt::isqrt)
    }
}
impl<T: Copy + PartialEq + CheckedISqrt, const N: usize> CheckedISqrt for Vector<T, N> {
    fn checked_isqrt(self) -> Option<Self> {
        let mut result = self;
        for x in &mut result.0 {
            *x = x.checked_isqrt()?;
        }
        Some(result)
    }
}
impl<T: Copy + PartialEq + MulAdd<Output = T>, const N: usize> MulAdd<T, Self> for Vector<T, N> {
    type Output = Self;
    #[inline]
    fn mul_add(self, a: T, b: Self) -> Self {
        self.zip_map(b, |x, b| MulAdd::mul_add(x, a, b))
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Truncates each component toward zero.
    #[inline]
    pub fn trunc(self) -> Self {
        self.map(Float::trunc)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Returns each fractional component.
    #[inline]
    pub fn fract(self) -> Self {
        self.map(Float::fract)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Rounds every component down.
    #[inline]
    pub fn floor(self) -> Self {
        self.map(Float::floor)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Rounds every component up.
    #[inline]
    pub fn ceil(self) -> Self {
        self.map(Float::ceil)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Rounds every component, with ties away from zero.
    #[inline]
    pub fn round(self) -> Self {
        self.map(Float::round)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Rounds every component, with ties to even.
    #[inline]
    pub fn round_ties_even(self) -> Self {
        self.map(Float::round_ties_even)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Converts each component from radians to degrees.
    #[inline]
    pub fn to_degrees(self) -> Self {
        self.map(Float::to_degrees)
    }
}
impl<T: Float, const N: usize> Vector<T, N> {
    /// Converts each component from degrees to radians.
    #[inline]
    pub fn to_radians(self) -> Self {
        self.map(Float::to_radians)
    }
}

/// Implements elementwise unsigned-integer vector powers for the listed scalar types.
macro_rules! vector_unsigned_power { ($($ty:ty),+) => {$(
impl<const N:usize> Pow<u32> for Vector<$ty,N> {
 type Output=Self;
 #[inline]
 fn pow(self,exponent:u32)->Self { self.map(|x| Pow::pow(x,exponent)) }
}
)+}; }
// u32 already uses the generic same-component-type power implementation.
vector_unsigned_power!(i8, i16, i32, i64, i128, isize, u8, u16, u64, u128, usize);
