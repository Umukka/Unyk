//! Generic scalar feature encodings and implementations for arrays and references.

use crate::{mem::OutputBuffer, num::float::Float};

/// Encodes a value into a fixed number of floating-point features.
/// Implementations initialize the first `FEATURE_SIZE` elements and panic if
/// the output is shorter. Remaining elements are untouched.
pub trait FeatureEncoding {
    /// Number of scalar slots initialized by a successful encoding.
    const FEATURE_SIZE: usize;
    /// Encodes into the first [`Self::FEATURE_SIZE`] slots of `out`.
    /// Remaining slots are untouched, and output conversion follows the selected
    /// scalar implementation. Primitive encodings convert through `f64`.
    ///
    /// # Panics
    /// Panics if the buffer is shorter than `FEATURE_SIZE`. A panic may leave a
    /// partially written prefix; the buffer does not track initialization.
    fn write_feature_encoding<F: Float>(&self, out: OutputBuffer<'_, F>);
}

/// Implements one-feature encodings by converting primitive scalar values through binary64.
macro_rules! impl_numeric_encoding {
    ($($ty:ty),+ $(,)?) => { $(
        impl FeatureEncoding for $ty {
            const FEATURE_SIZE: usize = 1;
            #[inline]
            fn write_feature_encoding<F: Float>(&self, mut out: OutputBuffer<'_, F>) {
                out.write(0, F::from_f64(*self as f64));
            }
        }
    )+ };
}
impl_numeric_encoding!(
    f32, f64, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
#[cfg(feature = "half")]
/// Implements one-feature encodings for optional half-precision scalar types.
macro_rules! impl_half_encoding {
    ($($ty:ty),+) => { $(
        impl FeatureEncoding for $ty {
            const FEATURE_SIZE: usize = 1;
            #[inline]
            fn write_feature_encoding<F: Float>(&self, mut out: OutputBuffer<'_, F>) {
                out.write(0, F::from_f64(self.to_f64()));
            }
        }
    )+ };
}
#[cfg(feature = "half")]
impl_half_encoding!(half::f16, half::bf16);

impl<T: FeatureEncoding, const N: usize> FeatureEncoding for [T; N] {
    const FEATURE_SIZE: usize = T::FEATURE_SIZE * N;
    fn write_feature_encoding<F: Float>(&self, mut out: OutputBuffer<'_, F>) {
        assert!(out.len() >= Self::FEATURE_SIZE);
        for item in self {
            let (field, rest) = out.split_at_mut(T::FEATURE_SIZE);
            item.write_feature_encoding(field);
            out = rest;
        }
    }
}
impl<T: FeatureEncoding + ?Sized> FeatureEncoding for &T {
    const FEATURE_SIZE: usize = T::FEATURE_SIZE;
    #[inline]
    fn write_feature_encoding<F: Float>(&self, out: OutputBuffer<'_, F>) {
        T::write_feature_encoding(self, out);
    }
}
