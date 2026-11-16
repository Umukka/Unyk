//! Primitive casts and value-preserving integer conversions.

/// Casts between primitive numeric types using Rust's `as` conversion rules.
///
/// This conversion is infallible but may lose precision or range. Floating-point
/// to integer casts follow Rust's saturating `as` behavior; floating-point casts
/// may produce infinity or NaN. With the `half` feature, casts to or from `f16`
/// and `bf16` use their `f64` conversion methods.
pub trait PrimitiveCast<Target>: Sized {
    /// Performs the primitive cast.
    fn pcast(self) -> Target;
}

macro_rules! impl_primitive_casts {
    ($source:ty => $($target:ty),+ $(,)?) => {
        $(
            impl PrimitiveCast<$target> for $source {
                #[inline]
                fn pcast(self) -> $target {
                    self as $target
                }
            }
        )+
    };
}

macro_rules! primitive_numeric_types {
    ($macro:ident) => {
        $macro!(i8 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(i16 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(i32 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(i64 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(i128 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(isize => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(u8 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(u16 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(u32 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(u64 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(u128 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(usize => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(f32 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
        $macro!(f64 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
    };
}

primitive_numeric_types!(impl_primitive_casts);

#[cfg(feature = "half")]
macro_rules! impl_primitive_to_half_casts {
    ($target:ty) => {
        impl_primitive_to_half_casts!(@from i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64 => $target);
    };
    (@from $($source:ty),+ => $target:ty) => {
        $(
            impl PrimitiveCast<$target> for $source {
                #[inline]
                fn pcast(self) -> $target {
                    <$target>::from_f64(self as f64)
                }
            }
        )+
    };
}

#[cfg(feature = "half")]
impl_primitive_to_half_casts!(half::f16);
#[cfg(feature = "half")]
impl_primitive_to_half_casts!(half::bf16);

#[cfg(feature = "half")]
macro_rules! impl_half_to_primitive_casts {
    ($source:ty) => {
        impl_half_to_primitive_casts_for_source!($source => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);
    };
}

#[cfg(feature = "half")]
macro_rules! impl_half_to_primitive_casts_for_source {
    ($source:ty => $($target:ty),+ $(,)?) => {
        $(
            impl PrimitiveCast<$target> for $source {
                #[inline]
                fn pcast(self) -> $target {
                    self.to_f64() as $target
                }
            }
        )+
    };
}

#[cfg(feature = "half")]
impl_half_to_primitive_casts!(half::f16);
#[cfg(feature = "half")]
impl_half_to_primitive_casts!(half::bf16);

#[cfg(feature = "half")]
impl PrimitiveCast<half::bf16> for half::f16 {
    #[inline]
    fn pcast(self) -> half::bf16 {
        half::bf16::from_f64(self.to_f64())
    }
}

#[cfg(feature = "half")]
impl PrimitiveCast<half::f16> for half::f16 {
    #[inline]
    fn pcast(self) -> half::f16 {
        self
    }
}

#[cfg(feature = "half")]
impl PrimitiveCast<half::bf16> for half::bf16 {
    #[inline]
    fn pcast(self) -> half::bf16 {
        self
    }
}

#[cfg(feature = "half")]
impl PrimitiveCast<half::f16> for half::bf16 {
    #[inline]
    fn pcast(self) -> half::f16 {
        half::f16::from_f64(self.to_f64())
    }
}

/// Conversion to an integer of the same signedness and no greater width.
///
/// Implementations are provided only for equal-width or narrowing pairs.
pub trait Truncate<Target>: Sized {
    /// Discards high bits, preserving the low bits as in an integer `as` cast.
    fn truncate(self) -> Target;

    /// Returns `None` when truncation would change the mathematical value.
    fn checked_truncate(self) -> Option<Target>;
}

/// Implements equal-width or narrowing casts for an explicitly listed same-signedness pair.
macro_rules! impl_truncate {
    ($source:ty => $($target:ty),+ $(,)?) => {
        $(
            impl Truncate<$target> for $source {
                #[inline]
                fn truncate(self) -> $target {
                    self as $target
                }

                #[inline]
                fn checked_truncate(self) -> Option<$target> {
                    <$target>::try_from(self).ok()
                }
            }
        )+
    };
}

impl_truncate!(i8 => i8);
impl_truncate!(i16 => i8, i16);
impl_truncate!(i32 => i8, i16, i32);
impl_truncate!(i64 => i8, i16, i32, i64);
impl_truncate!(i128 => i8, i16, i32, i64, i128);
impl_truncate!(isize => isize);

#[cfg(target_pointer_width = "16")]
impl_truncate!(isize => i8, i16);
#[cfg(target_pointer_width = "16")]
impl_truncate!(i16 => isize);
#[cfg(target_pointer_width = "16")]
impl_truncate!(i32 => isize);
#[cfg(target_pointer_width = "16")]
impl_truncate!(i64 => isize);
#[cfg(target_pointer_width = "16")]
impl_truncate!(i128 => isize);

#[cfg(target_pointer_width = "32")]
impl_truncate!(isize => i8, i16, i32);
#[cfg(target_pointer_width = "32")]
impl_truncate!(i32 => isize);
#[cfg(target_pointer_width = "32")]
impl_truncate!(i64 => isize);
#[cfg(target_pointer_width = "32")]
impl_truncate!(i128 => isize);

#[cfg(target_pointer_width = "64")]
impl_truncate!(isize => i8, i16, i32, i64);
#[cfg(target_pointer_width = "64")]
impl_truncate!(i64 => isize);
#[cfg(target_pointer_width = "64")]
impl_truncate!(i128 => isize);

impl_truncate!(u8 => u8);
impl_truncate!(u16 => u8, u16);
impl_truncate!(u32 => u8, u16, u32);
impl_truncate!(u64 => u8, u16, u32, u64);
impl_truncate!(u128 => u8, u16, u32, u64, u128);
impl_truncate!(usize => usize);

#[cfg(target_pointer_width = "16")]
impl_truncate!(usize => u8, u16);
#[cfg(target_pointer_width = "16")]
impl_truncate!(u16 => usize);
#[cfg(target_pointer_width = "16")]
impl_truncate!(u32 => usize);
#[cfg(target_pointer_width = "16")]
impl_truncate!(u64 => usize);
#[cfg(target_pointer_width = "16")]
impl_truncate!(u128 => usize);

#[cfg(target_pointer_width = "32")]
impl_truncate!(usize => u8, u16, u32);
#[cfg(target_pointer_width = "32")]
impl_truncate!(u32 => usize);
#[cfg(target_pointer_width = "32")]
impl_truncate!(u64 => usize);
#[cfg(target_pointer_width = "32")]
impl_truncate!(u128 => usize);

#[cfg(target_pointer_width = "64")]
impl_truncate!(usize => u8, u16, u32, u64);
#[cfg(target_pointer_width = "64")]
impl_truncate!(u64 => usize);
#[cfg(target_pointer_width = "64")]
impl_truncate!(u128 => usize);
