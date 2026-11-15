//! Quaternion arithmetic, normalization, and three-dimensional rotations.
//!
//! Quaternions store a scalar part and a three-component vector part. Array
//! conversions use the component order `[w, x, y, z]`.

use crate::{
    linalg::{
        mat::Mat3,
        vec::{Norm, Normalize, Vec3, Vec3f32, Vec3f64, Vector},
    },
    num::float::Float,
    ops::{
        abs::Abs,
        sqrt::Sqrt,
        trig::{Atan2, Sin, SinCos},
    },
};

use core::ops::{Div, Mul, Neg};

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "derive", derive(unyk_derive::FeatureEncoding))]
#[cfg_attr(feature = "derive", feature_encoding(crate = "crate::ml"))]
#[derive(Debug, Clone, Copy, PartialEq)]
/// A quaternion stored as a scalar and a three-dimensional vector.
pub struct Quaternion<T: Float> {
    /// Scalar (`w`) component.
    scalar: T,
    /// Imaginary (`x`, `y`, `z`) components.
    vector: Vec3<T>,
}

impl<T: Float> Quaternion<T> {
    /// The identity rotation.
    pub const IDENTITY: Self = Self {
        scalar: T::ONE,
        vector: Vec3::<T>::ZERO,
    };

    /// Creates a quaternion from its scalar and vector parts.
    #[inline]
    pub const fn new(scalar: T, vector: Vec3<T>) -> Self {
        Self { scalar, vector }
    }

    /// Returns the scalar (`w`) component.
    #[inline]
    pub const fn w(self) -> T {
        self.scalar
    }

    /// Returns a copy of the quaternion with its scalar (`w`) component replaced.
    #[inline]
    pub const fn with_w(self, new_w: T) -> Self {
        Self::new(new_w, self.vector)
    }

    /// Returns the `x` component.
    #[inline]
    pub const fn x(self) -> T {
        self.vector.x()
    }

    /// Returns a copy with its `x` component replaced.
    #[inline]
    pub const fn with_x(self, new_x: T) -> Self {
        Self::new(self.scalar, self.vector.with_x(new_x))
    }

    /// Returns the `y` component.
    #[inline]
    pub const fn y(self) -> T {
        self.vector.y()
    }

    /// Returns a copy with its `y` component replaced.
    #[inline]
    pub const fn with_y(self, new_y: T) -> Self {
        Self::new(self.scalar, self.vector.with_y(new_y))
    }

    /// Returns the `z` component.
    #[inline]
    pub const fn z(self) -> T {
        self.vector.z()
    }

    /// Returns a copy with its `z` component replaced.
    #[inline]
    pub const fn with_z(self, new_z: T) -> Self {
        Self::new(self.scalar, self.vector.with_z(new_z))
    }

    /// Creates a quaternion from `[w, x, y, z]`.
    #[inline]
    pub const fn from_array(arr: [T; 4]) -> Self {
        Self::new(arr[0], Vec3::new(arr[1], arr[2], arr[3]))
    }

    /// Returns the quaternion components as `[w, x, y, z]`.
    #[inline]
    pub const fn as_array(self) -> [T; 4] {
        let vector = self.vector.as_array();
        [self.scalar, vector[0], vector[1], vector[2]]
    }

    /// Computes the dot product with `rhs`.
    #[inline]
    pub fn dot(self, rhs: Self) -> T {
        self.scalar * rhs.scalar + self.vector.dot(rhs.vector)
    }

    /// Computes the squared Euclidean norm.
    #[inline]
    pub fn norm_squared(self) -> T {
        self.dot(self)
    }

    /// Returns the quaternion's Euclidean length.
    #[inline]
    pub fn norm(self) -> T
    where
        T: Sqrt<Output = T> + Abs,
    {
        Vector::<T, 4>::from_array(self.as_array()).norm()
    }

    /// Returns `true` if every component is finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.scalar.is_finite() && self.vector.is_finite()
    }
}

impl<T: Float> Quaternion<T> {
    /// Returns this quaternion scaled to unit norm.
    ///
    /// The quaternion must be finite and nonzero.
    #[inline]
    pub fn normalize(self) -> Self
    where
        T: Abs + Sqrt<Output = T>,
    {
        Self::from_array(
            Vector::<T, 4>::from_array(self.as_array())
                .normalize()
                .into_array(),
        )
    }

    /// Returns the quaternion conjugate.
    #[inline]
    pub fn conjugate(self) -> Self {
        Self::new(self.scalar, -self.vector)
    }

    /// Returns the multiplicative inverse.
    ///
    /// Returns `None` if the quaternion is zero or contains non-finite values.
    pub fn try_inverse(self) -> Option<Self>
    where
        T: Abs,
    {
        if !self.is_finite() {
            return None;
        }
        let mut scale = self.scalar.abs();

        let x = self.x().abs();
        let y = self.y().abs();
        let z = self.z().abs();

        if x > scale {
            scale = x;
        }
        if y > scale {
            scale = y;
        }
        if z > scale {
            scale = z;
        }

        if !scale.is_finite() || scale.is_zero() {
            return None;
        }

        let scaled = self / scale;
        let scaled_norm_squared = scaled.norm_squared();

        Some(scaled.conjugate() / scaled_norm_squared / scale)
    }

    /// Returns the multiplicative inverse.
    ///
    /// # Panics
    ///
    /// Panics if the quaternion is zero or contains non-finite values.
    #[inline]
    pub fn inverse(self) -> Self
    where
        T: Abs,
    {
        self.try_inverse()
            .expect("cannot invert a zero or non-finite quaternion")
    }
}

impl<T: Float> Quaternion<T> {
    /// Rotates a vector using this quaternion.
    ///
    /// The quaternion is normalized before applying the rotation.
    #[inline]
    pub fn rotate_vector(self, vector: Vec3<T>) -> Vec3<T>
    where
        T: Abs + Sqrt<Output = T>,
    {
        let rotation = self.normalize();
        let twice_cross = rotation.vector.cross(vector) * (T::ONE + T::ONE);
        let rotated = vector + twice_cross * rotation.scalar + rotation.vector.cross(twice_cross);
        rotated
    }

    /// Normalized linear interpolation between two rotations.
    ///
    /// The shortest quaternion arc is used. Values of `t` outside `[0, 1]`
    /// extrapolate.
    #[inline]
    pub fn nlerp(self, other: Self, t: T) -> Self
    where
        T: Abs + Sqrt<Output = T>,
    {
        let other = if self.dot(other) < T::ZERO {
            -other
        } else {
            other
        };
        Self::new(
            self.scalar + (other.scalar - self.scalar) * t,
            self.vector + (other.vector - self.vector) * t,
        )
        .normalize()
    }

    /// Converts this rotation to a row-major 3×3 rotation matrix.
    ///
    /// The matrix acts on column vectors. The quaternion must be finite and
    /// nonzero.
    pub fn to_rotation_matrix(self) -> Mat3<T>
    where
        T: Abs + Sqrt<Output = T>,
    {
        let rotation = self.normalize();
        let two = T::ONE + T::ONE;
        let (x, y, z, w) = (rotation.x(), rotation.y(), rotation.z(), rotation.w());

        Mat3::from_array([
            [
                T::ONE - two * (y * y + z * z),
                two * (x * y - w * z),
                two * (x * z + w * y),
            ],
            [
                two * (x * y + w * z),
                T::ONE - two * (x * x + z * z),
                two * (y * z - w * x),
            ],
            [
                two * (x * z - w * y),
                two * (y * z + w * x),
                T::ONE - two * (x * x + y * y),
            ],
        ])
    }

    /// Converts a proper rotation matrix to a quaternion.
    ///
    /// The matrix must be finite, orthonormal, and have determinant `+1`.
    /// Panics if it does not represent a rotation.
    #[inline]
    pub fn from_rotation_matrix(matrix: Mat3<T>) -> Self
    where
        T: Sqrt<Output = T> + Abs,
    {
        Self::try_from_rotation_matrix(matrix)
            .expect("matrix must be a finite proper rotation matrix")
    }

    /// Converts a proper rotation matrix to a quaternion.
    ///
    /// Uses `sqrt(EPSILON)` as the default validation tolerance.
    #[inline]
    pub fn try_from_rotation_matrix(matrix: Mat3<T>) -> Option<Self>
    where
        T: Sqrt<Output = T> + Abs,
    {
        Self::try_from_rotation_matrix_with_tolerance(matrix, T::EPSILON.sqrt())
    }

    /// Converts a proper rotation matrix to a quaternion.
    ///
    /// `tolerance` controls the maximum allowed deviation from
    /// orthonormality and determinant `+1`.
    ///
    /// Returns `None` if the matrix is non-finite, the tolerance is
    /// invalid, or the matrix does not represent a proper rotation.
    pub fn try_from_rotation_matrix_with_tolerance(matrix: Mat3<T>, tolerance: T) -> Option<Self>
    where
        T: Abs + Sqrt<Output = T>,
    {
        if !tolerance.is_finite() || tolerance <= T::ZERO {
            return None;
        }

        if !matrix
            .as_array()
            .iter()
            .flatten()
            .all(|value| value.is_finite())
        {
            return None;
        }

        let columns = [matrix.column(0)?, matrix.column(1)?, matrix.column(2)?];

        // Check that columns are unit length.
        for column in columns {
            if (column.dot(column) - T::ONE).abs() > tolerance {
                return None;
            }
        }

        // Check that columns are mutually perpendicular.
        if columns[0].dot(columns[1]).abs() > tolerance
            || columns[0].dot(columns[2]).abs() > tolerance
            || columns[1].dot(columns[2]).abs() > tolerance
        {
            return None;
        }

        // Check determinant = +1.
        let determinant = matrix[(0, 0)]
            * (matrix[(1, 1)] * matrix[(2, 2)] - matrix[(1, 2)] * matrix[(2, 1)])
            - matrix[(0, 1)] * (matrix[(1, 0)] * matrix[(2, 2)] - matrix[(1, 2)] * matrix[(2, 0)])
            + matrix[(0, 2)] * (matrix[(1, 0)] * matrix[(2, 1)] - matrix[(1, 1)] * matrix[(2, 0)]);

        if (determinant - T::ONE).abs() > tolerance {
            return None;
        }

        // Convert the validated matrix to a quaternion.
        let two = T::ONE + T::ONE;
        let trace = matrix[(0, 0)] + matrix[(1, 1)] + matrix[(2, 2)];

        let quaternion = if trace > T::ZERO {
            let scale = (trace + T::ONE).sqrt() * two;

            Self::new(
                scale / (two + two),
                Vec3::new(
                    (matrix[(2, 1)] - matrix[(1, 2)]) / scale,
                    (matrix[(0, 2)] - matrix[(2, 0)]) / scale,
                    (matrix[(1, 0)] - matrix[(0, 1)]) / scale,
                ),
            )
        } else if matrix[(0, 0)] > matrix[(1, 1)] && matrix[(0, 0)] > matrix[(2, 2)] {
            let scale = (T::ONE + matrix[(0, 0)] - matrix[(1, 1)] - matrix[(2, 2)]).sqrt() * two;

            Self::new(
                (matrix[(2, 1)] - matrix[(1, 2)]) / scale,
                Vec3::new(
                    scale / (two + two),
                    (matrix[(0, 1)] + matrix[(1, 0)]) / scale,
                    (matrix[(0, 2)] + matrix[(2, 0)]) / scale,
                ),
            )
        } else if matrix[(1, 1)] > matrix[(2, 2)] {
            let scale = (T::ONE + matrix[(1, 1)] - matrix[(0, 0)] - matrix[(2, 2)]).sqrt() * two;

            Self::new(
                (matrix[(0, 2)] - matrix[(2, 0)]) / scale,
                Vec3::new(
                    (matrix[(0, 1)] + matrix[(1, 0)]) / scale,
                    scale / (two + two),
                    (matrix[(1, 2)] + matrix[(2, 1)]) / scale,
                ),
            )
        } else {
            let scale = (T::ONE + matrix[(2, 2)] - matrix[(0, 0)] - matrix[(1, 1)]).sqrt() * two;

            Self::new(
                (matrix[(1, 0)] - matrix[(0, 1)]) / scale,
                Vec3::new(
                    (matrix[(0, 2)] + matrix[(2, 0)]) / scale,
                    (matrix[(1, 2)] + matrix[(2, 1)]) / scale,
                    scale / (two + two),
                ),
            )
        };

        Some(quaternion.normalize())
    }
}

impl<T: Float> Quaternion<T> {
    /// Converts the rotation to an axis-scaled angle vector.
    ///
    /// The vector direction is the rotation axis and its length is the angle
    /// in radians. The identity rotation maps to zero.
    #[inline]
    pub fn rotation_vector(self) -> Vec3<T>
    where
        T: Atan2<Output = T> + Sqrt<Output = T> + Abs,
    {
        let (vec, angle) = self.to_axis_angle();
        vec * angle
    }

    /// Converts this rotation to a unit axis and an angle in radians.
    ///
    /// The angle is in `[0, π]`. The identity rotation returns the positive
    /// X axis and an angle of zero.
    pub fn to_axis_angle(self) -> (Vec3<T>, T)
    where
        T: Atan2<Output = T> + Sqrt<Output = T> + Abs,
    {
        let mut rotation = self.normalize();
        if rotation.scalar < T::ZERO {
            rotation = -rotation;
        }
        let magnitude = rotation.vector.norm();
        if magnitude.is_zero() {
            return (Vec3::new(T::ONE, T::ZERO, T::ZERO), T::ZERO);
        }

        let angle = (T::ONE + T::ONE) * magnitude.atan2(rotation.scalar);
        (rotation.vector / magnitude, angle)
    }

    /// Constructs a rotation from Euler angles in radians.
    ///
    /// The components are rotations about X, Y, and Z respectively. Rotations
    /// are composed as `qz * qy * qx`, so X is applied first to column vectors.
    pub fn from_euler(angles: Vec3<T>) -> Self
    where
        T: SinCos<Output = T> + Abs + Sqrt<Output = T>,
    {
        let half = T::ONE / (T::ONE + T::ONE);
        let (sin_x, cos_x) = (angles.x() * half).sin_cos();
        let (sin_y, cos_y) = (angles.y() * half).sin_cos();
        let (sin_z, cos_z) = (angles.z() * half).sin_cos();

        Self::new(
            cos_z * cos_y * cos_x + sin_z * sin_y * sin_x,
            Vec3::new(
                cos_z * cos_y * sin_x - sin_z * sin_y * cos_x,
                cos_z * sin_y * cos_x + sin_z * cos_y * sin_x,
                sin_z * cos_y * cos_x - cos_z * sin_y * sin_x,
            ),
        )
        .normalize()
    }

    /// Converts this rotation to Euler angles in radians.
    ///
    /// The returned components are rotations about X, Y, and Z using the
    /// `qz * qy * qx` composition. At gimbal lock, yaw is set to zero
    /// and an equivalent canonical solution is returned.
    pub fn to_euler(self) -> Vec3<T>
    where
        T: Sqrt<Output = T> + Atan2<Output = T> + Abs,
    {
        let rotation = self.normalize();
        let matrix = rotation.to_rotation_matrix();

        let two = T::ONE + T::ONE;

        let sin_pitch = two * (rotation.w() * rotation.y() - rotation.z() * rotation.x());

        let mut sin_pitch = sin_pitch;
        if sin_pitch > T::ONE {
            sin_pitch = T::ONE;
        } else if sin_pitch < -T::ONE {
            sin_pitch = -T::ONE;
        }

        let cos_pitch = (T::ONE - sin_pitch * sin_pitch).sqrt();

        let pitch = sin_pitch.atan2(cos_pitch);

        // Near gimbal lock, choose yaw = 0 and recover the equivalent roll.
        if cos_pitch <= T::EPSILON.sqrt() {
            let (roll_y, roll_x) = if sin_pitch >= T::ZERO {
                (matrix[(0, 1)], matrix[(0, 2)])
            } else {
                (-matrix[(0, 1)], -matrix[(0, 2)])
            };

            let roll = roll_y.atan2(roll_x);

            return Vec3::new(roll, pitch, T::ZERO);
        }

        let roll_y = two * (rotation.w() * rotation.x() + rotation.y() * rotation.z());
        let roll_x = T::ONE - two * (rotation.x() * rotation.x() + rotation.y() * rotation.y());

        let yaw_y = two * (rotation.w() * rotation.z() + rotation.x() * rotation.y());
        let yaw_x = T::ONE - two * (rotation.y() * rotation.y() + rotation.z() * rotation.z());

        Vec3::new(roll_y.atan2(roll_x), pitch, yaw_y.atan2(yaw_x))
    }

    /// Constructs a rotation from an axis and angle in radians.
    ///
    /// Returns `None` if the axis is zero or either input is non-finite.
    pub fn try_from_axis_angle(axis: Vec3<T>, angle: T) -> Option<Self>
    where
        T: Abs + SinCos<Output = T> + Sqrt<Output = T>,
    {
        if !axis.is_finite() || !angle.is_finite() {
            return None;
        }

        // Scale before normalizing to avoid overflow/underflow.
        let mut scale = axis.x().abs();

        if axis.y().abs() > scale {
            scale = axis.y().abs();
        }
        if axis.z().abs() > scale {
            scale = axis.z().abs();
        }

        if scale.is_zero() {
            return None;
        }

        let scaled_axis = axis / scale;
        let unit_axis = scaled_axis / scaled_axis.norm();

        let half_angle = angle / (T::ONE + T::ONE);
        let (sin, cos) = half_angle.sin_cos();

        Some(Self::new(cos, unit_axis * sin))
    }

    /// Constructs a rotation from an axis and angle in radians.
    ///
    /// # Panics
    ///
    /// Panics if the axis is zero or either input is non-finite.
    #[inline]
    pub fn from_axis_angle(axis: Vec3<T>, angle: T) -> Self
    where
        T: Abs + SinCos<Output = T> + Sqrt<Output = T>,
    {
        Self::try_from_axis_angle(axis, angle)
            .expect("axis and angle must be finite, and axis must be nonzero")
    }

    /// Spherical-linear interpolation between two unit quaternions.
    ///
    /// Both inputs must have unit norm. The shortest quaternion arc is used.
    /// `t` is not clamped, so values outside `[0, 1]` extrapolate.
    pub fn slerp(self, other: Self, t: T) -> Self
    where
        T: Sqrt<Output = T> + Sin<Output = T> + Atan2<Output = T> + Abs,
    {
        let mut dot = self.dot(other);
        let target = if dot < T::ZERO {
            dot = -dot;
            -other
        } else {
            other
        };

        if dot > T::ONE - T::EPSILON.sqrt() {
            Self::new(
                self.scalar + t * (target.scalar - self.scalar),
                self.vector + (target.vector - self.vector) * t,
            )
            .normalize()
        } else {
            let sin_theta = (T::ONE - dot * dot).sqrt();
            let theta = sin_theta.atan2(dot);
            let s0 = ((T::ONE - t) * theta).sin() / sin_theta;
            let s1 = (t * theta).sin() / sin_theta;

            Self::new(
                self.scalar * s0 + target.scalar * s1,
                self.vector * s0 + target.vector * s1,
            )
        }
    }

    /// Spherical quadrangle interpolation between two rotations.
    ///
    /// `control_self` and `control_other` are the endpoint control rotations.
    /// Values of `t` outside `[0, 1]` extrapolate.
    #[inline]
    pub fn squad(self, other: Self, control_self: Self, control_other: Self, t: T) -> Self
    where
        T: Sqrt<Output = T> + Sin<Output = T> + Atan2<Output = T> + Abs,
    {
        let endpoints = self.slerp(other, t);
        let controls = control_self.slerp(control_other, t);
        endpoints.slerp(controls, (T::ONE + T::ONE) * t * (T::ONE - t))
    }

    /// Returns whether this quaternion has approximately unit length.
    ///
    /// Uses `sqrt(EPSILON)` as the default tolerance.
    #[inline]
    pub fn is_normalized(self) -> bool
    where
        T: Sqrt<Output = T> + Abs,
    {
        self.is_normalized_with_tolerance(T::EPSILON.sqrt())
    }

    /// Returns whether this quaternion has approximately unit length
    /// within the specified tolerance.
    ///
    /// Returns `false` if the tolerance is negative or non-finite,
    /// or if the quaternion contains non-finite values.
    #[inline]
    pub fn is_normalized_with_tolerance(self, tolerance: T) -> bool
    where
        T: Abs,
    {
        if !tolerance.is_finite() || tolerance < T::ZERO {
            return false;
        }

        let norm_squared = self.norm_squared();

        norm_squared.is_finite() && (norm_squared - T::ONE).abs() <= tolerance
    }
}

impl<T: Float> Mul for Quaternion<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(
            self.scalar * rhs.scalar - self.vector.dot(rhs.vector),
            rhs.vector * self.scalar + self.vector * rhs.scalar + self.vector.cross(rhs.vector),
        )
    }
}

impl<T: Float> Neg for Quaternion<T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self::new(-self.scalar, -self.vector)
    }
}

impl<T: Float> Mul<T> for Quaternion<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        Self::new(self.scalar * rhs, self.vector * rhs)
    }
}

impl<T: Float> Div<T> for Quaternion<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: T) -> Self::Output {
        Self::new(self.scalar / rhs, self.vector / rhs)
    }
}

impl<T: Float> From<[T; 4]> for Quaternion<T> {
    #[inline]
    fn from(arr: [T; 4]) -> Self {
        Self::from_array(arr)
    }
}

impl<T: Float> From<Quaternion<T>> for [T; 4] {
    #[inline]
    fn from(quaternion: Quaternion<T>) -> Self {
        quaternion.as_array()
    }
}

/// A quaternion with `f32` components.
pub type QuatF32 = Quaternion<f32>;

/// A quaternion with `f64` components.
pub type QuatF64 = Quaternion<f64>;

impl From<Quaternion<f32>> for Quaternion<f64> {
    #[inline]
    fn from(value: Quaternion<f32>) -> Self {
        Self::new(value.w() as f64, Vec3f64::from(value.vector))
    }
}

impl From<Quaternion<f64>> for Quaternion<f32> {
    #[inline]
    fn from(value: Quaternion<f64>) -> Self {
        Self::new(value.w() as f32, Vec3f32::from(value.vector))
    }
}

impl<T: Float> Norm for Quaternion<T>
where
    T: Sqrt<Output = T> + Abs,
{
    type Output = T;
    #[inline]
    fn norm(self) -> T {
        Quaternion::norm(self)
    }
}
impl<T: Float> Normalize for Quaternion<T>
where
    T: Abs + Sqrt<Output = T>,
{
    #[inline]
    fn try_normalize(self) -> Option<Self> {
        Vector::<T, 4>::from_array(self.as_array())
            .try_normalize()
            .map(|v| Self::from_array(v.into_array()))
    }
}
