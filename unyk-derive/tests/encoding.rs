//! Consumer-side checks of generated code without enabling unyk's derive feature.
use core::mem::MaybeUninit;
use unyk::{mem::OutputBuffer, ml::FeatureEncoding};
#[derive(unyk_derive::FeatureEncoding)]
struct Generic<'a, T, const N: usize> {
    values: &'a [T; N],
    count: u16,
}
#[derive(unyk_derive::FeatureEncoding)]
struct Tuple(f32, f64);
#[derive(unyk_derive::FeatureEncoding)]
struct Unit;
mod renamed {
    pub use unyk::ml::{FeatureEncoding, FeatureFloat, OutputBuffer};
}
#[derive(unyk_derive::FeatureEncoding)]
#[feature_encoding(crate = "crate::renamed")]
struct CustomPath {
    value: u32,
}
#[test]
fn generics_and_renamed_paths_compile_and_encode() {
    let values = [1i32, -2];
    let item = Generic {
        values: &values,
        count: 3,
    };
    let mut slots = [MaybeUninit::new(99f64); 4];
    item.write_feature_encoding(OutputBuffer::new(&mut slots));
    assert_eq!(
        slots.map(|x| unsafe { x.assume_init() }),
        [1.0, -2.0, 3.0, 99.0]
    );
    let mut tuple = [MaybeUninit::<f32>::uninit(); 2];
    Tuple(4.0, 5.0).write_feature_encoding(OutputBuffer::new(&mut tuple));
    assert_eq!(tuple.map(|x| unsafe { x.assume_init() }), [4.0, 5.0]);
    Unit.write_feature_encoding::<f64>(OutputBuffer::new(&mut []));
    let mut one = [MaybeUninit::<f64>::uninit(); 1];
    CustomPath { value: 7 }.write_feature_encoding(OutputBuffer::new(&mut one));
    assert_eq!(unsafe { one[0].assume_init() }, 7.0);
}

#[derive(unyk_derive::FeatureEncoding)]
struct GenericNameCollision<__UnykFeatureFloat, __UnykFeatureFloat1>(
    __UnykFeatureFloat,
    __UnykFeatureFloat1,
);
#[test]
fn caller_generic_names_do_not_conflict_with_generated_method_parameters() {
    let value = GenericNameCollision(1u32, 2f32);
    let mut slots = [MaybeUninit::<f64>::uninit(); 2];
    value.write_feature_encoding(OutputBuffer::new(&mut slots));
    assert_eq!(slots.map(|slot| unsafe { slot.assume_init() }), [1.0, 2.0]);
}

#[test]
fn field_encoders_do_not_need_copy_or_float_bounds() {
    use unyk::num::Float;
    struct Label(String);
    impl FeatureEncoding for Label {
        const FEATURE_SIZE: usize = 1;
        fn write_feature_encoding<F: Float>(&self, mut out: OutputBuffer<'_, F>) {
            out.write(0, F::from_f64(self.0.len() as f64));
        }
    }
    let labels = [Label("abc".into()), Label("de".into())];
    let value = Generic {
        values: &labels,
        count: 7,
    };
    let mut slots = [MaybeUninit::<f64>::uninit(); 3];
    value.write_feature_encoding(OutputBuffer::new(&mut slots));
    assert_eq!(
        slots.map(|slot| unsafe { slot.assume_init() }),
        [3.0, 2.0, 7.0]
    );
}
