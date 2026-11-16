//! Representation boundaries, exact rational arithmetic, and multiword products.
use unyk::num::{Float, Wide};

#[test]
fn identity_queries_borrow_non_copy_values() {
    use unyk::num::{AdditiveIdentity, MultiplicativeIdentity};

    struct Components([u8; 2]);

    impl AdditiveIdentity for Components {
        const ZERO: Self = Self([0, 0]);
        fn is_zero(&self) -> bool {
            self.0 == Self::ZERO.0
        }
    }
    impl MultiplicativeIdentity for Components {
        const ONE: Self = Self([1, 1]);
        fn is_one(&self) -> bool {
            self.0 == Self::ONE.0
        }
    }

    for (value, zero, one) in [
        (Components::ZERO, true, false),
        (Components::ONE, false, true),
        (Components([2, 3]), false, false),
    ] {
        assert_eq!(value.is_zero(), zero);
        assert_eq!(value.is_one(), one);
        assert_eq!(AdditiveIdentity::is_zero(&value), zero);
        assert_eq!(MultiplicativeIdentity::is_one(&value), one);
        // The non-Copy value remains owned by the caller after every query.
        let Components(parts) = value;
        assert_eq!(parts == [0, 0], zero);
        assert_eq!(parts == [1, 1], one);
    }
}

#[test]
fn float_representation_constants_and_rounding_are_consistent() {
    fn check<F: Float>() {
        assert_eq!(
            F::BITS,
            1 + F::MANTISSA_BITS as u32 + F::EXPONENT_BITS as u32
        );
        let value = F::from_f64(1.5);
        assert!(F::from_bits(value.to_bits()) == value);
        assert!(value.trunc() == F::ONE);
        assert!(F::from_f64(2.5).round_ties_even() == F::from_f64(2.0));
        assert!(F::from_f64(-2.5).round() == F::from_f64(-3.0));
        assert!(F::ONE.next_up().next_down() == F::ONE);
        assert!(F::ZERO.next_up() > F::ZERO);
        assert!(F::ZERO.next_down() < F::ZERO);
        assert!(F::INFINITY.next_up() == F::INFINITY);
        assert!(F::NAN.next_down().is_nan());
    }
    check::<f32>();
    check::<f64>();
    #[cfg(feature = "half")]
    {
        check::<unyk::num::f16>();
        check::<unyk::num::bf16>();
    }
    assert_eq!(Float::trunc(-0.25f64).to_bits(), (-0.0f64).to_bits());
    assert_eq!(
        Float::round_ties_even(-0.5f64).to_bits(),
        (-0.0f64).to_bits()
    );
}
#[test]
fn wide_products_and_division_match_wider_native_arithmetic() {
    for a in [0u64, 1, 255, 65536, u64::MAX] {
        for b in [0u64, 1, 12345, u64::MAX] {
            for carry in [0u64, 1, u64::MAX] {
                let expected = u128::from(a) * u128::from(b) + u128::from(carry);
                let product = Wide::<u64, 2>::product_add(a, b, carry);
                assert_eq!(product.to_u128(), Some(expected));
                for divisor in [1u128, 3, u64::MAX as u128, u128::MAX] {
                    let (q, r) = product.checked_div_rem(Wide::from_u128(divisor)).unwrap();
                    assert_eq!(q.to_u128(), Some(expected / divisor));
                    assert_eq!(r.to_u128(), Some(expected % divisor));
                }
            }
        }
    }
    assert!(
        Wide::<u64, 2>::from_word(1)
            .checked_div_rem(Wide::ZERO)
            .is_none()
    );
    assert_eq!(Wide::<u8, 0>::from_u128(0).to_u128(), Some(0));
}
#[cfg(feature = "rationals")]
mod rational {
    use unyk::num::Rational;
    fn pair(value: Rational<i32>) -> (i32, u32) {
        let value = value.normalized();
        (value.numer(), value.denom().get())
    }
    #[test]
    fn arithmetic_matches_integer_cross_products() {
        for a in -8..=8 {
            for b in 1..=8u32 {
                for c in -8..=8 {
                    for d in 1..=8u32 {
                        let x = Rational::new(a, b).unwrap();
                        let y = Rational::new(c, d).unwrap();
                        let sum = x + y;
                        assert_eq!(
                            sum.numer() as i64 * (b * d) as i64,
                            (a * d as i32 + c * b as i32) as i64 * sum.denom().get() as i64
                        );
                        let product = x * y;
                        assert_eq!(
                            product.numer() as i64 * (b * d) as i64,
                            (a * c) as i64 * product.denom().get() as i64
                        );
                        assert_eq!(x.cmp(&y), (a * d as i32).cmp(&(c * b as i32)));
                        if c != 0 {
                            assert_eq!((x / y) * y, x);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn reduction_rescues_overflow_and_preserves_numeric_hashing() {
        use std::{
            collections::hash_map::DefaultHasher,
            hash::{Hash, Hasher},
        };
        let a = Rational::<i8>::new(127, 127).unwrap();
        assert_eq!(a.checked_mul_unnormalized(a), None);
        assert_eq!(a.checked_mul(a).unwrap(), Rational::from_int(1));
        assert_eq!(
            Rational::<i8>::new(i8::MIN, 128).unwrap().normalized(),
            Rational::from_int(-1)
        );
        assert!(Rational::<i32>::new(1, 0).is_none());
        let x = Rational::new(2i32, 4).unwrap();
        let y = Rational::new(1i32, 2).unwrap();
        let mut hx = DefaultHasher::new();
        let mut hy = DefaultHasher::new();
        x.hash(&mut hx);
        y.hash(&mut hy);
        assert_eq!(hx.finish(), hy.finish());
        assert_eq!(pair(x + y), (1, 1));
    }
    #[test]
    fn rounding_and_euclidean_remainder_handle_negative_fractions() {
        let x = Rational::<i32>::new(-7, 2).unwrap();
        assert_eq!(x.floor().to_int(), Some(-4));
        assert_eq!(x.ceil().to_int(), Some(-3));
        assert_eq!(x.round().to_int(), Some(-4));
        assert_eq!(x.round_ties_even().to_int(), Some(-4));
        let y = Rational::from_int(2);
        let (q, r) = x.checked_div_rem_euclid(y).unwrap();
        assert_eq!(q * y + r, x);
        assert!(r >= Rational::from_int(0) && r < y);
        assert_eq!(
            Rational::<i32>::new(1, 2).unwrap().checked_inv().unwrap(),
            Rational::from_int(2)
        );
    }
}
