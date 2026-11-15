//! Sign queries and signum operations for signed scalar types.

use crate::num::identity::AdditiveIdentity;
#[cfg(feature = "half")]
use half::{bf16, f16};

/// A numeric type with a negative sign.
pub trait Signed {
    /// Returns whether this value is negative.
    ///
    /// For floating-point values, this tests the sign bit, so negative zero
    /// returns `true`.
    fn sign(self) -> bool;

    /// Returns whether the value is strictly less than zero.
    fn is_negative(self) -> bool;

    /// Returns whether the value is strictly greater than zero.
    fn is_positive(self) -> bool;

    /// Returns the sign according to primitive Rust conventions.
    ///
    /// For floats, follows Rust's primitive convention: NaN remains NaN,
    /// positive zero returns one, and negative zero returns negative one.
    fn signum(self) -> Self;
}

/// Implements signed scalar operations for the supplied primitive types.
macro_rules! impl_signed {
    ($method:ident, $($ty:ty),+ $(,)?) => {
        $(
            impl Signed for $ty {
                #[inline]
                fn sign(self) -> bool {
                    self.$method()
                }

                #[inline]
                fn is_negative(self) -> bool {
                    self < Self::ZERO
                }

                #[inline]
                fn is_positive(self) -> bool {
                    self > Self::ZERO
                }

                #[inline]
                fn signum(self) -> Self {
                    <$ty>::signum(self)
                }

            }
        )+
    };
}

impl_signed!(is_negative, i8, i16, i32, i64, i128, isize);
impl_signed!(is_sign_negative, f32, f64);
#[cfg(feature = "half")]
impl_signed!(is_sign_negative, f16, bf16);
