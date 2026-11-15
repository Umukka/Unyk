//! Geometric invariants, rectangular dimensions, and rotation conversions.
#![cfg(feature = "vectors")]
use unyk::linalg::{Vec3f64, Vector};
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 1e-11 * (1.0 + a.abs().max(b.abs())),
        "{a} != {b}"
    );
}
#[test]
fn normalization_preserves_direction_across_extreme_scales() {
    for scale in [1e-300, 1.0, 1e300] {
        let v = Vec3f64::new(3.0 * scale, 4.0 * scale, 0.0);
        let n = v.try_normalize().unwrap();
        close(n.x(), 0.6);
        close(n.y(), 0.8);
        close(n.norm(), 1.0);
    }
    assert!(Vec3f64::ZERO.try_normalize().is_none());
    assert!(Vec3f64::new(f64::NAN, 1.0, 0.0).try_normalize().is_none());
    assert!(Vector::<f64, 0>::from_array([]).try_normalize().is_none());
}
#[test]
fn projection_and_reflection_respect_nonunit_directions() {
    let v = Vec3f64::new(2.0, 3.0, 4.0);
    let axis = Vec3f64::new(0.0, 100.0, 0.0);
    assert_eq!(v.project(axis), Vec3f64::new(0.0, 3.0, 0.0));
    assert_eq!(v.reflect(axis), Vec3f64::new(2.0, -3.0, 4.0));
    let a = Vec3f64::new(1.0, 2.0, 3.0);
    let b = Vec3f64::new(-2.0, 4.0, 1.0);
    let c = a.cross(b);
    close(c.dot(a), 0.0);
    close(c.dot(b), 0.0);
}
#[cfg(feature = "matrices")]
#[test]
fn rectangular_matrix_products_and_transposes_have_correct_dimensions() {
    use unyk::linalg::Matrix;
    let a = Matrix::from_array([[1i32, 2, 3], [4, 5, 6]]);
    let b = Matrix::from_array([[7, 8], [9, 10], [11, 12]]);
    assert_eq!((a * b).as_array(), [[58, 64], [139, 154]]);
    assert_eq!(a.transpose().transpose(), a);
    assert_eq!((a * Vector::from_array([1, 0, -1])).into_array(), [-2, -2]);
    assert_eq!(a.column(2).unwrap().into_array(), [3, 6]);
    assert!(a.get(2, 0).is_none());
}
#[cfg(feature = "quaternions")]
#[test]
fn quaternions_and_rotation_matrices_agree_and_reject_invalid_rotations() {
    use unyk::linalg::{Matrix, Quaternion};
    let q = Quaternion::from_axis_angle(Vec3f64::new(0.0, 0.0, 5.0), core::f64::consts::FRAC_PI_2);
    let x = Vec3f64::new(1.0, 0.0, 0.0);
    let y = q.rotate_vector(x);
    close(y.x(), 0.0);
    close(y.y(), 1.0);
    let matrix = q.to_rotation_matrix();
    let via_matrix = matrix * x;
    for (a, b) in y.into_array().into_iter().zip(via_matrix.into_array()) {
        close(a, b);
    }
    let recovered = Quaternion::try_from_rotation_matrix(matrix).unwrap();
    close(recovered.dot(q).abs(), 1.0);
    let identity = q * q.inverse();
    close(identity.w(), 1.0);
    close(identity.x(), 0.0);
    close(identity.y(), 0.0);
    close(identity.z(), 0.0);
    assert!(Quaternion::try_from_axis_angle(Vec3f64::ZERO, 1.0).is_none());
    assert!(
        Quaternion::try_from_rotation_matrix(Matrix::from_array([
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]))
        .is_none()
    );
    close(q.slerp(-q, 0.5).dot(q).abs(), 1.0);
}
