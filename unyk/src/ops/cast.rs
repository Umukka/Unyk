//! Value-preserving checks and low-bit truncation between integer widths.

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
