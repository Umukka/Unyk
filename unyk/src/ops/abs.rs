//! Absolute values and absolute differences, with explicit signed overflow policies.

/// Absolute value in the original numeric type.
pub trait Abs {
    /// Returns the absolute value. Primitive signed integers follow their native
    /// overflow behavior for `MIN`; use an explicit policy trait to choose a policy.
    fn abs(self) -> Self;
}

/// Absolute value in an associated output type, including unsigned integer magnitudes.
pub trait UnsignedAbs {
    /// Type used to represent the nonnegative magnitude.
    type Output;

    /// Returns the magnitude; primitive signed integers return their unsigned counterpart
    /// and can represent the magnitude of `MIN` without overflow.
    fn unsigned_abs(self) -> Self::Output;
}

/// Absolute value that reports an unrepresentable result.
pub trait CheckedAbs: Abs + Sized {
    /// Returns `None` if the absolute value cannot be represented.
    fn checked_abs(self) -> Option<Self>;
}

/// Absolute value with caller-verified representability.
///
/// # Safety
/// Implementors must make `unchecked_abs` agree with absolute value for valid
/// operands and document any additional validity requirements.
pub unsafe trait UncheckedAbs: Abs {
    /// Returns the absolute value without checking for overflow.
    ///
    /// # Safety
    /// The absolute value must be representable. For primitive signed integers,
    /// `self` must not be `MIN`.
    unsafe fn unchecked_abs(self) -> Self;
}

/// Absolute difference with an independently selected result type.
pub trait AbsDiff<Rhs = Self> {
    /// Type that can represent the nonnegative difference.
    type Output;

    /// Returns the nonnegative distance between the operands. Primitive integer
    /// implementations use an unsigned output and do not overflow.
    fn abs_diff(self, rhs: Rhs) -> Self::Output;
}

/// Signed absolute value with wrapping overflow behavior.
pub trait WrappingAbs: Sized {
    /// Returns the absolute value using wrapping overflow semantics.
    fn wrapping_abs(self) -> Self;
}
/// Signed absolute value with saturating overflow behavior.
pub trait SaturatingAbs: Sized {
    /// Returns the absolute value using saturating overflow semantics.
    fn saturating_abs(self) -> Self;
}
/// Signed absolute value with strict overflow behavior.
pub trait StrictAbs: Sized {
    /// Returns the absolute value using strict overflow semantics.
    fn strict_abs(self) -> Self;
}
/// Signed absolute value with overflowing overflow behavior.
pub trait OverflowingAbs: Sized {
    /// Returns the absolute value using overflowing overflow semantics.
    fn overflowing_abs(self) -> (Self, bool);
}

/// Forwards signed absolute-value policies and signed/unsigned distances to integer primitives.
macro_rules! impl_int_abs {
    ($(($signed:ty, $unsigned:ty)),+ $(,)?) => {
        $(
        impl Abs for $signed {
            #[inline]
            fn abs(self) -> Self {
                self.abs()
            }
        }

        impl UnsignedAbs for $signed {
            type Output = $unsigned;

            #[inline]
            fn unsigned_abs(self) -> Self::Output {
                <$signed>::unsigned_abs(self)
            }
        }

        impl CheckedAbs for $signed {
            #[inline]
            fn checked_abs(self) -> Option<Self> {
                <$signed>::checked_abs(self)
            }
        }

        unsafe impl UncheckedAbs for $signed {
            #[inline]
            unsafe fn unchecked_abs(self) -> Self {
                // SAFETY: the caller excludes signed MIN.
                if self < 0 { unsafe { <$signed>::unchecked_neg(self) } } else { self }
            }
        }

        impl AbsDiff for $signed {
            type Output = $unsigned;
            #[inline]
            fn abs_diff(self, rhs: Self) -> $unsigned { <$signed>::abs_diff(self, rhs) }
        }
        impl AbsDiff for $unsigned {
            type Output = Self;
            #[inline]
            fn abs_diff(self, rhs: Self) -> Self { <$unsigned>::abs_diff(self, rhs) }
        }

        impl WrappingAbs for $signed {
            #[inline]
            fn wrapping_abs(self) -> Self {
                <$signed>::wrapping_abs(self)
            }
        }

        impl SaturatingAbs for $signed {
            #[inline]
            fn saturating_abs(self) -> Self {
                <$signed>::saturating_abs(self)
            }
        }

        impl StrictAbs for $signed {
            #[inline]
            fn strict_abs(self) -> Self {
                <$signed>::checked_abs(self).expect("absolute value overflow")
            }
        }

        impl OverflowingAbs for $signed {
            #[inline]
            fn overflowing_abs(self) -> (Self, bool) {
                <$signed>::overflowing_abs(self)
            }
        }
        )+
    };
}

impl_int_abs!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize),
);

/// Forwards absolute value for native floating-point types.
macro_rules! impl_float_abs {
    ($($t:ty),+ $(,)?) => {
        $(
            impl Abs for $t {
                #[inline]
                fn abs(self) -> Self {
                    <$t>::abs(self)
                }
            }
        )+
    };
}

impl_float_abs!(f32, f64);
#[cfg(feature = "half")]
/// Computes optional half-precision absolute values by clearing the sign bit.
macro_rules! impl_half_abs {
    ($($ty:ty),+) => { $(
        impl Abs for $ty {
            #[inline]
            fn abs(self) -> Self { <$ty>::from_bits(self.to_bits() & 0x7fff) }
        }
    )+ };
}
#[cfg(feature = "half")]
impl_half_abs!(half::f16, half::bf16);
