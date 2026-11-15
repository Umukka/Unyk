//! Serialization must preserve public invariants and reject invalid lengths or values.
#![cfg(feature = "serde")]
#[cfg(feature = "fixed-vec")]
#[test]
fn fixed_vector_roundtrip_and_capacity_limit() {
    use unyk::collections::FixedVec;
    let mut values = FixedVec::<u32, 3>::new();
    values.extend_from_slice(&[1, 2]);
    assert_eq!(serde_json::to_string(&values).unwrap(), "[1,2]");
    assert_eq!(
        serde_json::from_str::<FixedVec<u32, 3>>("[1,2]")
            .unwrap()
            .as_slice(),
        &[1, 2]
    );
    assert!(serde_json::from_str::<FixedVec<u32, 3>>("[1,2,3,4]").is_err());
}
#[cfg(feature = "vectors")]
#[test]
fn vectors_require_exact_dimensions() {
    use unyk::linalg::Vector;
    assert_eq!(
        serde_json::from_str::<Vector<i32, 3>>("[1,2,3]")
            .unwrap()
            .into_array(),
        [1, 2, 3]
    );
    assert!(serde_json::from_str::<Vector<i32, 3>>("[1,2]").is_err());
    assert!(serde_json::from_str::<Vector<i32, 3>>("[1,2,3,4]").is_err());
    assert_eq!(
        serde_json::from_str::<Vector<i32, 0>>("[]")
            .unwrap()
            .into_array(),
        [0i32; 0]
    );
}
#[cfg(feature = "time")]
#[test]
fn compound_time_deserialization_rejects_unnormalized_ticks() {
    use unyk::time::{compound::Compound, subsec::Millis};
    let value = Compound::<i32, Millis>::new(-1, 999);
    let json = serde_json::to_string(&value).unwrap();
    assert_eq!(
        serde_json::from_str::<Compound<i32, Millis>>(&json).unwrap(),
        value
    );
    assert!(serde_json::from_str::<Compound<i32, Millis>>("[-1,1000]").is_err());
}
