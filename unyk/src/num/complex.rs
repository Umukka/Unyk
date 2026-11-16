//! Complex numbers in Cartesian form, with explicit scalar capability bounds.

use crate::{
    num::{AdditiveIdentity, Float, MultiplicativeIdentity},
    ops::{
        abs::Abs,
        exp::Exp,
        inv::Inv,
        log::{Ln, Ln1p},
        pow::Pow,
        root::Hypot,
        sqrt::Sqrt,
        trig::{Atan2, SinCos},
    },
};
use core::{
    iter::{Product, Sum},
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

/// A complex number `re + im * i`.
///
/// Equality compares components using their floating-point equality semantics.
/// Complex numbers do not have a natural total ordering.
///
/// ```
/// use unyk::num::Complex64;
///
/// let z = Complex64::new(3.0, 4.0);
/// assert_eq!(z.norm(), 5.0);
/// assert_eq!(Complex64::I * Complex64::I, -Complex64::ONE);
/// assert_eq!(z.sqrt(), Complex64::new(2.0, 1.0));
/// assert_eq!(Complex64::I.powi(-1), -Complex64::I);
/// ```
#[derive(Debug, PartialEq, Eq, Copy, Clone, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "derive", derive(unyk_derive::FeatureEncoding))]
#[cfg_attr(feature = "derive", feature_encoding(crate = "crate::ml"))]
pub struct Complex<T: Float> {
    /// Real component.
    pub re: T,
    /// Imaginary component.
    pub im: T,
}

/// A complex number with binary32 components.
pub type Complex32 = Complex<f32>;
/// A complex number with binary64 components.
pub type Complex64 = Complex<f64>;

impl<T: Float> Complex<T> {
    /// Additive identity.
    pub const ZERO: Self = Self::new(T::ZERO, T::ZERO);
    /// Multiplicative identity.
    pub const ONE: Self = Self::new(T::ONE, T::ZERO);
    /// Imaginary unit, whose square is `-1`.
    pub const I: Self = Self::new(T::ZERO, T::ONE);

    /// Constructs a complex number from its real and imaginary components.
    #[inline]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    /// Constructs a complex number with zero imaginary component.
    #[inline]
    pub const fn from_real(re: T) -> Self {
        Self::new(re, T::ZERO)
    }

    /// Constructs from `[real, imaginary]`.
    #[inline]
    pub const fn from_array(parts: [T; 2]) -> Self {
        Self::new(parts[0], parts[1])
    }

    /// Returns `[real, imaginary]`.
    #[inline]
    pub const fn into_array(self) -> [T; 2] {
        [self.re, self.im]
    }

    /// Returns the complex conjugate, preserving the real component.
    #[inline]
    pub fn conjugate(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Computes `re² + im²`. Intermediate squares can overflow or underflow;
    /// use [`norm`](Self::norm) when only the magnitude is needed.
    #[inline]
    pub fn norm_squared(self) -> T {
        self.re * self.re + self.im * self.im
    }

    /// Computes the magnitude using the scalar's scaled hypotenuse operation.
    #[inline]
    pub fn norm(self) -> T
    where
        T: Hypot<Output = T>,
    {
        self.re.hypot(self.im)
    }

    /// Returns the principal argument in radians, in `[-π, π]`.
    /// Signed zero components select the side of the negative-real branch cut.
    #[inline]
    pub fn arg(self) -> T
    where
        T: Atan2<Output = T>,
    {
        self.im.atan2(self.re)
    }

    /// Returns `(magnitude, argument)` with the argument in radians.
    #[inline]
    pub fn to_polar(self) -> (T, T)
    where
        T: Hypot<Output = T> + Atan2<Output = T>,
    {
        (self.norm(), self.arg())
    }

    /// Constructs `radius * (cos(angle) + i * sin(angle))`, with an angle in radians.
    /// A negative radius is accepted and reverses the direction.
    #[inline]
    pub fn from_polar(radius: T, angle: T) -> Self
    where
        T: SinCos<Output = T>,
    {
        let (sin, cos) = angle.sin_cos();
        Self::new(radius * cos, radius * sin)
    }

    /// Returns the principal square root, with a nonnegative real component.
    ///
    /// The negative real axis is a branch cut. The sign of a zero imaginary
    /// component selects the side: `sqrt(-r ± 0i) = +0 ± sqrt(r)i` for `r > 0`.
    /// Finite components are scaled before computing the magnitude, avoiding
    /// overflow of `re² + im²` and retaining subnormal inputs.
    /// An infinite imaginary component produces an infinite real component;
    /// other infinities and NaNs are handled before finite arithmetic.
    pub fn sqrt(self) -> Self
    where
        T: Abs + Sqrt<Output = T>,
    {
        if self.im.is_infinite() {
            return Self::new(T::INFINITY, self.im);
        }
        if self.re.is_infinite() {
            if self.re < T::ZERO {
                let real = if self.im.is_nan() { T::NAN } else { T::ZERO };
                return Self::new(real, copy_sign(T::INFINITY, self.im));
            }
            let imaginary = if self.im.is_nan() {
                self.im
            } else {
                copy_sign(T::ZERO, self.im)
            };
            return Self::new(T::INFINITY, imaginary);
        }
        if self.is_nan() {
            return Self::new(T::NAN, T::NAN);
        }
        if self.im == T::ZERO {
            if self.re == T::ZERO {
                return Self::new(T::ZERO, self.im);
            }
            if self.re > T::ZERO {
                return Self::new(self.re.sqrt(), self.im);
            }
            return Self::new(T::ZERO, copy_sign((-self.re).sqrt(), self.im));
        }
        let a = self.re.abs();
        let b = self.im.abs();
        let scale = if a > b { a } else { b };
        let x = a / scale;
        let y = b / scale;
        let two = T::ONE + T::ONE;
        // The normalized magnitude is in [1, sqrt(2)]. Summing its positive
        // contribution with |re| avoids cancellation on either side of the cut.
        let dominant = scale.sqrt() * (((x * x + y * y).sqrt() + x) / two).sqrt();
        if self.re >= T::ZERO {
            Self::new(dominant, self.im / (two * dominant))
        } else {
            Self::new(b / (two * dominant), copy_sign(dominant, self.im))
        }
    }

    /// Returns the complex exponential, `exp(re) * (cos(im) + i*sin(im))`.
    ///
    /// A zero imaginary component is preserved, including its sign, even if
    /// the real exponential overflows. For large real components the factors
    /// are multiplied in stages so a small sine or cosine can still yield a
    /// finite component when the unscaled real exponential would overflow.
    ///
    /// A nonfinite imaginary component produces NaNs, except that a negative
    /// infinite real component produces zeros and a positive infinite real
    /// component produces `(infinity, NaN)`.
    pub fn exp(self) -> Self
    where
        T: Exp<Output = T> + SinCos<Output = T>,
    {
        if self.im == T::ZERO {
            return Self::new(self.re.exp(), self.im);
        }
        if !self.im.is_finite() {
            if self.re == T::NEG_INFINITY {
                return Self::ZERO;
            }
            if self.re == T::INFINITY {
                return Self::new(T::INFINITY, T::NAN);
            }
            return Self::new(T::NAN, T::NAN);
        }
        let (sin, cos) = self.im.sin_cos();
        let magnitude = self.re.exp();
        if magnitude.is_infinite() {
            let two = T::ONE + T::ONE;
            let quarter = (self.re / two / two).exp();
            // Multiply the small trigonometric component first. For supported
            // binary floats four stages cover the range in which a nonzero
            // component can still be finite despite overflow of exp(re).
            let scaled = |component: T| {
                if component == T::ZERO {
                    component
                } else {
                    (((component * quarter) * quarter) * quarter) * quarter
                }
            };
            return Self::new(scaled(cos), scaled(sin));
        }
        Self::new(magnitude * cos, magnitude * sin)
    }

    /// Returns the principal natural logarithm, `ln(|self|) + i*arg(self)`.
    ///
    /// The argument is in `[-π, π]`. On the negative real axis, the sign of
    /// the imaginary zero selects `+π` or `-π`. Zero has negative infinite real
    /// logarithm and the argument selected by its signed components.
    /// Magnitude evaluation avoids squaring unscaled extreme values, and
    /// `ln_1p` retains small real logarithms near the unit circle.
    pub fn ln(self) -> Self
    where
        T: Abs + Ln<Output = T> + Ln1p<Output = T> + Atan2<Output = T>,
    {
        let angle = self.arg();
        if self.re.is_infinite() || self.im.is_infinite() {
            return Self::new(T::INFINITY, angle);
        }
        if self.is_nan() {
            return Self::new(T::NAN, angle);
        }
        let a = self.re.abs();
        let b = self.im.abs();
        let (large, small) = if a >= b { (a, b) } else { (b, a) };
        if large == T::ZERO {
            return Self::new(T::NEG_INFINITY, angle);
        }
        let two = T::ONE + T::ONE;
        let half = T::ONE / two;
        let real = if large >= half && large <= T::ONE + half {
            // This is |z|² - 1, formed without subtracting two rounded norms.
            let delta = (large - T::ONE) * (large + T::ONE) + small * small;
            half * delta.ln_1p()
        } else {
            let ratio = small / large;
            large.ln() + half * (ratio * ratio).ln_1p()
        };
        Self::new(real, angle)
    }

    /// Raises to a signed integer power by repeated squaring.
    ///
    /// Negative exponents first take the reciprocal. This avoids overflowing
    /// a positive power that would subsequently be inverted. A zero exponent
    /// returns one for every base, and `i32::MIN` is supported without negating it.
    /// Zero and nonfinite bases retain the reciprocal/multiplication policies.
    #[inline]
    pub fn powi(self, exponent: i32) -> Self
    where
        T: Abs,
    {
        let base = if exponent < 0 {
            self.reciprocal()
        } else {
            self
        };
        base.powu(exponent.unsigned_abs())
    }

    /// Returns whether both components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Returns whether either component is NaN.
    #[inline]
    pub fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    /// Returns whether at least one component is infinite and neither is NaN.
    #[inline]
    pub fn is_infinite(self) -> bool {
        !self.is_nan() && (self.re.is_infinite() || self.im.is_infinite())
    }

    /// Returns the reciprocal using the same scaling as complex division.
    #[inline]
    pub fn reciprocal(self) -> Self
    where
        T: Abs,
    {
        Self::ONE / self
    }

    /// Raises to an unsigned integer power by repeated squaring.
    /// A zero exponent returns one, including for a zero base.
    pub fn powu(mut self, mut exponent: u32) -> Self {
        if exponent == 0 {
            return Self::ONE;
        }
        // Start with an actual power rather than multiplying by the identity:
        // 0*infinity in that unnecessary multiplication could introduce NaNs.
        while exponent & 1 == 0 {
            self *= self;
            exponent >>= 1;
        }
        let mut result = self;
        while exponent > 1 {
            exponent >>= 1;
            self *= self;
            if exponent & 1 != 0 {
                result *= self;
            }
        }
        result
    }
}

/// Copies the representation sign bit without requiring an extra scalar capability.
#[inline]
fn copy_sign<T: Float>(magnitude: T, sign: T) -> T {
    T::from_bits((magnitude.to_bits() & !T::SIGN_MASK) | (sign.to_bits() & T::SIGN_MASK))
}

impl<T: Float> Default for Complex<T> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}
impl<T: Float> AdditiveIdentity for Complex<T> {
    const ZERO: Self = Self::ZERO;
    #[inline]
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
}
impl<T: Float> MultiplicativeIdentity for Complex<T> {
    const ONE: Self = Self::ONE;
    #[inline]
    fn is_one(&self) -> bool {
        self.re.is_one() && self.im.is_zero()
    }
}
impl<T: Float> From<T> for Complex<T> {
    #[inline]
    fn from(re: T) -> Self {
        Self::from_real(re)
    }
}
impl<T: Float> From<[T; 2]> for Complex<T> {
    #[inline]
    fn from(parts: [T; 2]) -> Self {
        Self::from_array(parts)
    }
}
impl<T: Float> From<Complex<T>> for [T; 2] {
    #[inline]
    fn from(value: Complex<T>) -> Self {
        value.into_array()
    }
}
impl<T: Float> From<(T, T)> for Complex<T> {
    #[inline]
    fn from((re, im): (T, T)) -> Self {
        Self::new(re, im)
    }
}
impl<T: Float> From<Complex<T>> for (T, T) {
    #[inline]
    fn from(value: Complex<T>) -> Self {
        (value.re, value.im)
    }
}
impl<T: Float> Neg for Complex<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}
impl<T: Float> Add for Complex<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}
impl<T: Float> Sub for Complex<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}
impl<T: Float> Mul for Complex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}
impl<T: Float + Abs> Div for Complex<T> {
    type Output = Self;
    /// Scales the divisor before computing its squared magnitude, avoiding
    /// overflow or underflow from squaring the original divisor components.
    /// Operations still round individually; nonfinite operands and division by
    /// zero follow the scalar expressions and can produce NaNs.
    fn div(self, rhs: Self) -> Self {
        // Axis-aligned divisors need no products or squared magnitudes. These
        // paths also retain very small components beside very large components.
        if rhs.im == T::ZERO {
            return Self::new(self.re / rhs.re, self.im / rhs.re);
        }
        if rhs.re == T::ZERO {
            return Self::new(self.im / rhs.im, -self.re / rhs.im);
        }
        let scale = if rhs.re.abs() >= rhs.im.abs() {
            rhs.re.abs()
        } else {
            rhs.im.abs()
        };
        let re = rhs.re / scale;
        let im = rhs.im / scale;
        let denominator = re * re + im * im;
        if scale >= T::ONE || (self.re.abs() <= scale && self.im.abs() <= scale) {
            let a = self.re / scale;
            let b = self.im / scale;
            let half_max = T::MAX / (T::ONE + T::ONE);
            if a.abs() <= half_max && b.abs() <= half_max {
                // Add before division to retain sums of subnormal products.
                Self::new(
                    (a * re + b * im) / denominator,
                    (b * re - a * im) / denominator,
                )
            } else {
                // Apply the bounded coefficients first when addition could overflow.
                let re = re / denominator;
                let im = im / denominator;
                Self::new(a * re + b * im, b * re - a * im)
            }
        } else {
            let re = re / denominator;
            let im = im / denominator;
            Self::new(
                (self.re * re + self.im * im) / scale,
                (self.im * re - self.re * im) / scale,
            )
        }
    }
}
impl<T: Float> Add<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: T) -> Self {
        Self::new(self.re + rhs, self.im)
    }
}
impl<T: Float> Sub<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: T) -> Self {
        Self::new(self.re - rhs, self.im)
    }
}
impl<T: Float> Mul<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}
impl<T: Float> Div<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}

/// Forwards assignment operators to the matching binary complex operation.
macro_rules! impl_assign {
    ($assign:ident, $assign_method:ident, $op:ident, $method:ident) => {
        impl<T: Float, Rhs> $assign<Rhs> for Complex<T>
        where
            Self: $op<Rhs, Output = Self>,
        {
            #[inline]
            fn $assign_method(&mut self, rhs: Rhs) {
                *self = <Self as $op<Rhs>>::$method(*self, rhs);
            }
        }
    };
}
impl_assign!(AddAssign, add_assign, Add, add);
impl_assign!(SubAssign, sub_assign, Sub, sub);
impl_assign!(MulAssign, mul_assign, Mul, mul);
impl_assign!(DivAssign, div_assign, Div, div);

// A generic scalar-left implementation is forbidden by Rust's orphan rules.
/// Provides scalar-left complex arithmetic for concrete scalars permitted by the orphan rules.
macro_rules! impl_scalar_left {
    ($($ty:ty),+ $(,)?) => { $(
        impl Add<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;
            #[inline]
            fn add(self, rhs: Complex<$ty>) -> Self::Output { rhs + self }
        }
        impl Sub<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;
            #[inline]
            fn sub(self, rhs: Complex<$ty>) -> Self::Output { Complex::new(self - rhs.re, -rhs.im) }
        }
        impl Mul<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;
            #[inline]
            fn mul(self, rhs: Complex<$ty>) -> Self::Output { rhs * self }
        }
        impl Div<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;
            #[inline]
            fn div(self, rhs: Complex<$ty>) -> Self::Output { Complex::from_real(self) / rhs }
        }
    )+ };
}
impl_scalar_left!(f32, f64);
#[cfg(feature = "half")]
impl_scalar_left!(half::f16, half::bf16);

impl<T: Float + Abs> Inv for Complex<T> {
    type Output = Self;
    #[inline]
    fn inv(self) -> Self {
        self.reciprocal()
    }
}
impl<T: Float> Pow<u32> for Complex<T> {
    type Output = Self;
    #[inline]
    fn pow(self, exponent: u32) -> Self {
        self.powu(exponent)
    }
}
impl<T: Float + Abs + Sqrt<Output = T>> Sqrt for Complex<T> {
    type Output = Self;
    #[inline]
    fn sqrt(self) -> Self {
        Complex::sqrt(self)
    }
}
impl<T: Float + Exp<Output = T> + SinCos<Output = T>> Exp for Complex<T> {
    type Output = Self;
    #[inline]
    fn exp(self) -> Self {
        Complex::exp(self)
    }
}
impl<T: Float + Abs + Ln<Output = T> + Ln1p<Output = T> + Atan2<Output = T>> Ln for Complex<T> {
    type Output = Self;
    #[inline]
    fn ln(self) -> Self {
        Complex::ln(self)
    }
}
impl<T: Float + Abs> Pow<i32> for Complex<T> {
    type Output = Self;
    #[inline]
    fn pow(self, exponent: i32) -> Self {
        self.powi(exponent)
    }
}
impl<T: Float> Sum for Complex<T> {
    #[inline]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}
impl<'a, T: Float> Sum<&'a Self> for Complex<T> {
    #[inline]
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().sum()
    }
}
impl<T: Float> Product for Complex<T> {
    #[inline]
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, Mul::mul)
    }
}
impl<'a, T: Float> Product<&'a Self> for Complex<T> {
    #[inline]
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_copy_retains_magnitude_bits_and_nan_payloads() {
        let payload = f64::from_bits(0x7ff8_0000_0000_1234);
        assert_eq!(copy_sign(payload, -0.0).to_bits(), 0xfff8_0000_0000_1234);
        assert_eq!(copy_sign(-3.0f64, 0.0).to_bits(), 3.0f64.to_bits());
        assert_eq!(copy_sign(0.0f64, -1.0).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn arithmetic_and_assignments_agree() {
        let a = Complex64::new(3.0, 4.0);
        let b = Complex64::new(1.0, -2.0);
        assert_eq!(a * b, Complex64::new(11.0, -2.0));
        assert_eq!(a / b, Complex64::new(-1.0, 2.0));
        assert_eq!(a + b, Complex64::new(4.0, 2.0));
        let mut value = a;
        value *= b;
        value /= b;
        value += 2.0;
        value -= 2.0;
        assert_eq!(value, a);
        assert_eq!(2.0 - a, Complex64::new(-1.0, -4.0));
        assert_eq!(2.0 / Complex64::I, Complex64::new(0.0, -2.0));
        assert_eq!(Complex64::I.powu(0), Complex64::ONE);
        assert_eq!(Complex64::I.powu(4), Complex64::ONE);
        assert_eq!(Complex64::I.reciprocal(), -Complex64::I);
    }

    #[test]
    fn division_handles_large_and_subnormal_divisors() {
        for scale in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1)] {
            let z = Complex64::new(scale, scale);
            assert_eq!(z / z, Complex64::ONE);
        }
        let z = Complex64::new(f64::MAX, f64::from_bits(1));
        assert_eq!(z / Complex64::ONE, z);
        assert_eq!(z / Complex64::I, Complex64::new(z.im, -z.re));
        let z = Complex64::new(f64::MAX, -f64::MAX);
        assert_eq!(z / Complex64::new(f64::MAX, f64::MAX), -Complex64::I);
        assert_eq!(
            Complex64::new(f64::MAX, f64::MAX) / Complex64::new(1.0, 1.0),
            Complex64::from_real(f64::MAX)
        );
        let tiny = f64::from_bits(1);
        assert_eq!(
            Complex64::new(tiny, tiny) / Complex64::new(1.0, 1.0),
            Complex64::from_real(tiny)
        );
    }

    #[test]
    fn polar_norm_and_signed_zero_branch_cut() {
        let z = Complex64::new(3.0, 4.0);
        assert_eq!(z.norm(), 5.0);
        let (radius, angle) = z.to_polar();
        let rebuilt = Complex64::from_polar(radius, angle);
        assert!((rebuilt.re - z.re).abs() < 1e-12);
        assert!((rebuilt.im - z.im).abs() < 1e-12);
        assert_eq!(Complex64::new(-1.0, 0.0).arg(), core::f64::consts::PI);
        assert_eq!(Complex64::new(-1.0, -0.0).arg(), -core::f64::consts::PI);
        assert!(
            Complex64::new(f64::MAX / 2.0, f64::MAX / 2.0)
                .norm()
                .is_finite()
        );
    }

    #[cfg(feature = "half")]
    #[test]
    fn half_scalars_support_scaled_division() {
        macro_rules! check {
            ($ty:ty) => {{
                let large = Complex::<$ty>::new(<$ty>::MAX, <$ty>::MAX);
                assert_eq!(large / large, Complex::ONE);
                let tiny = <$ty>::from_bits(1);
                let small = Complex::new(tiny, tiny);
                assert_eq!(small / small, Complex::ONE);
                assert_eq!(Complex::<$ty>::I.powu(2), -Complex::ONE);
            }};
        }
        check!(half::f16);
        check!(half::bf16);
    }

    #[cfg(feature = "derive")]
    #[test]
    fn feature_encoding_initializes_only_its_prefix() {
        use crate::{mem::OutputBuffer, ml::FeatureEncoding};
        use core::mem::MaybeUninit;
        let mut storage = [MaybeUninit::new(99.0f32); 3];
        Complex64::new(2.0, -3.0).write_feature_encoding(OutputBuffer::new(&mut storage));
        // All slots were initialized before encoding, which overwrites only its prefix.
        assert_eq!(
            storage.map(|slot| unsafe { slot.assume_init() }),
            [2.0, -3.0, 99.0]
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip() {
        let z = Complex64::new(2.0, -3.0);
        let json = serde_json::to_string(&z).unwrap();
        assert_eq!(serde_json::from_str::<Complex64>(&json).unwrap(), z);
    }
}
