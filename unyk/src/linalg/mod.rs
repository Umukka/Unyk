//! Fixed-size vectors, matrices, and quaternions.
#[cfg(feature = "vectors")]
mod exact_dot;
#[cfg(feature = "matrices")]
pub mod mat;
#[cfg(feature = "quaternions")]
pub mod quat;
#[cfg(feature = "vectors")]
pub mod vec;

#[cfg(feature = "matrices")]
pub use mat::{Mat2, Mat2f32, Mat2f64, Mat3, Mat3f32, Mat3f64, Mat4, Mat4f32, Mat4f64, Matrix};
#[cfg(feature = "quaternions")]
pub use quat::{QuatF32, QuatF64, Quaternion};
#[cfg(feature = "vectors")]
pub use vec::{
    Norm, Normalize, Vec2, Vec2f32, Vec2f64, Vec3, Vec3f32, Vec3f64, Vec4, Vec4f32, Vec4f64, Vec5,
    Vec5f32, Vec5f64, Vec6, Vec6f32, Vec6f64, VecN, Vector,
};
