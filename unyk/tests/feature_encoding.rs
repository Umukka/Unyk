//! Encoders compose in declaration order and initialize only their advertised prefix.
#![cfg(feature = "ml")]
use core::mem::MaybeUninit;
use unyk::{mem::OutputBuffer, ml::FeatureEncoding};
#[test]
fn nested_arrays_and_references_preserve_order_and_tail() {
    let values = [[1i32, -2], [3, 4]];
    let borrowed = &values;
    let mut slots = [MaybeUninit::new(99f64); 5];
    borrowed.write_feature_encoding(OutputBuffer::new(&mut slots));
    // SAFETY: every slot started initialized and encoding only overwrites the fixed prefix.
    assert_eq!(
        slots.map(|x| unsafe { x.assume_init() }),
        [1.0, -2.0, 3.0, 4.0, 99.0]
    );
}
#[test]
fn short_array_output_fails_before_any_write() {
    let mut slots = [MaybeUninit::new(99f64); 1];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || [1u32, 2].write_feature_encoding(OutputBuffer::new(&mut slots))
        ))
        .is_err()
    );
    assert_eq!(unsafe { slots[0].assume_init() }, 99.0);
}
#[cfg(feature = "fixed-vec")]
#[test]
fn fixed_vector_requires_its_full_fixed_encoding_size() {
    use unyk::collections::FixedVec;
    let mut values = FixedVec::<u32, 2>::new();
    values.push(1);
    let mut slots = [MaybeUninit::<f32>::uninit(); 2];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || values.write_feature_encoding(OutputBuffer::new(&mut slots))
        ))
        .is_err()
    );
    values.push(2);
    values.write_feature_encoding(OutputBuffer::new(&mut slots));
    assert_eq!(slots.map(|x| unsafe { x.assume_init() }), [1.0, 2.0]);
}
#[cfg(feature = "derive")]
mod derive {
    use super::*;
    #[derive(unyk::FeatureEncoding)]
    struct Named<'a, T, const N: usize>
    where
        T: Copy,
    {
        values: &'a [T; N],
        tail: f64,
    }
    #[derive(unyk::FeatureEncoding)]
    struct Tuple(u32, [f32; 2]);
    #[derive(unyk::FeatureEncoding)]
    struct Empty;
    #[test]
    fn lifetime_const_and_type_generics_and_unit_structs() {
        let values = [1.0f32, 2.0];
        let sample = Named {
            values: &values,
            tail: 3.0,
        };
        let mut slots = [MaybeUninit::new(99.0f64); 4];
        sample.write_feature_encoding(OutputBuffer::new(&mut slots));
        assert_eq!(
            slots.map(|x| unsafe { x.assume_init() }),
            [1.0, 2.0, 3.0, 99.0]
        );
        let mut tuple = [MaybeUninit::<f32>::uninit(); 3];
        Tuple(5, [6.0, 7.0]).write_feature_encoding(OutputBuffer::new(&mut tuple));
        assert_eq!(tuple.map(|x| unsafe { x.assume_init() }), [5.0, 6.0, 7.0]);
        Empty.write_feature_encoding::<f32>(OutputBuffer::new(&mut []));
        assert_eq!(Empty::FEATURE_SIZE, 0);
    }
    #[cfg(feature = "half")]
    #[test]
    fn derived_output_accepts_both_half_formats() {
        let sample = Tuple(3, [1.5, -2.0]);
        let mut slots = [MaybeUninit::<unyk::num::f16>::uninit(); 3];
        sample.write_feature_encoding(OutputBuffer::new(&mut slots));
        assert_eq!(
            slots.map(|x| unsafe { x.assume_init() }.to_f32()),
            [3.0, 1.5, -2.0]
        );
        let mut slots = [MaybeUninit::<unyk::num::bf16>::uninit(); 3];
        sample.write_feature_encoding(OutputBuffer::new(&mut slots));
        assert_eq!(
            slots.map(|x| unsafe { x.assume_init() }.to_f32()),
            [3.0, 1.5, -2.0]
        );
    }
}

#[test]
fn zero_length_arrays_do_not_touch_output_storage() {
    let mut slots = [MaybeUninit::new(42f32); 1];
    [0u32; 0].write_feature_encoding(OutputBuffer::new(&mut slots));
    assert_eq!(unsafe { slots[0].assume_init() }, 42.0);
}
