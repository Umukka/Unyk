//! Signed normalization, exact resolution changes, and clock-domain arithmetic.
#![cfg(feature = "time")]
use unyk::time::{
    compound::Compound,
    duration::Duration,
    instant::Instant,
    sec::Seconds,
    subsec::{Micros, Millis, Subsecs},
    unit::{FromUnits, IntoUnits},
};
#[test]
fn negative_ticks_normalize_to_floor_seconds_and_round_trip() {
    for ticks in [
        -1_000_001i64,
        -1001,
        -1000,
        -999,
        -1,
        0,
        1,
        999,
        1000,
        1001,
        1_000_001,
    ] {
        let value = Subsecs::<i64, Millis>::new(ticks)
            .checked_to_compound()
            .unwrap();
        assert_eq!(value.secs(), ticks.div_euclid(1000));
        assert_eq!(i64::from(value.subsecs()), ticks.rem_euclid(1000));
        assert_eq!(value.checked_to_subsecs().unwrap().inner(), ticks);
        assert_eq!(
            value
                .checked_neg()
                .unwrap()
                .checked_to_subsecs()
                .unwrap()
                .inner(),
            -ticks
        );
    }
}
#[test]
fn fractional_carry_can_cancel_signed_overflow() {
    let a = Compound::<i8, Millis>::new(i8::MIN, 900);
    let b = Compound::new(-1, 200);
    assert_eq!(a.checked_add(b).unwrap().into_parts(), (i8::MIN, 100));
    assert!(
        Compound::<i8, Millis>::new(i8::MAX, 999)
            .checked_add(Compound::new(0, 1))
            .is_none()
    );
    assert!(
        Compound::<i8, Millis>::new(i8::MIN, 0)
            .checked_neg()
            .is_none()
    );
    assert_eq!(
        Compound::<i8, Millis>::new(i8::MIN, 500)
            .checked_neg()
            .unwrap()
            .into_parts(),
        (127, 500)
    );
    assert!(Compound::<u8, Millis>::new(0, 1).checked_neg().is_none());
}
#[test]
fn resolution_conversion_rejects_precision_loss_and_flooring_is_signed() {
    let exact = Subsecs::<i64, Millis>::new(-1234)
        .checked_convert::<Micros>()
        .unwrap();
    assert_eq!(exact.inner(), -1_234_000);
    assert_eq!(exact.checked_convert::<Millis>().unwrap().inner(), -1234);
    assert!(
        Subsecs::<i64, Micros>::new(-1)
            .checked_convert::<Millis>()
            .is_none()
    );
    let fine = Subsecs::<i64, Micros>::new(-1)
        .checked_to_compound()
        .unwrap();
    assert!(fine.checked_convert::<Millis>().is_none());
    assert_eq!(fine.floor_to::<Millis>().unwrap().into_parts(), (-1, 999));
}
#[test]
fn compound_products_and_division_match_tick_arithmetic() {
    for ticks in [-2345i64, -1, 0, 1, 2345] {
        for factor in [-7i64, -1, 1, 7] {
            let value = Subsecs::<i64, Millis>::new(ticks)
                .checked_to_compound()
                .unwrap();
            assert_eq!(
                value
                    .checked_mul(factor)
                    .unwrap()
                    .checked_to_subsecs()
                    .unwrap()
                    .inner(),
                ticks * factor
            );
            assert_eq!(
                value
                    .checked_mul(factor)
                    .unwrap()
                    .checked_div(factor)
                    .unwrap(),
                value
            );
            assert!(value.checked_div(0).is_none());
        }
    }
}
#[test]
fn finite_seconds_and_instant_duration_arithmetic() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Seconds::checked_new(value).is_none());
    }
    let start = Instant::from_units(Seconds::new(10.0f64));
    let duration = Duration::from_units(Seconds::new(2.5));
    let end = start + duration;
    assert_eq!((end - start).into_units().into_inner(), 2.5);
    assert_eq!((end - duration).into_units().into_inner(), 10.0);
}
