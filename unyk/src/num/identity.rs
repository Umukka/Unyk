//! Additive and multiplicative identities independent of arithmetic policies.

#[cfg(feature = "half")]
use half::{bf16, f16};

/// A type with an additive identity and a zero test.
pub trait AdditiveIdentity {
    /// The additive identity.
    const ZERO: Self;

    /// Returns whether this value is the additive identity without consuming it.
    fn is_zero(&self) -> bool;
}

/// A type with a multiplicative identity and a one test.
pub trait MultiplicativeIdentity: Sized {
    /// The multiplicative identity.
    const ONE: Self;

    /// Returns whether this value is the multiplicative identity without consuming it.
    fn is_one(&self) -> bool;
}

/// Provides zero and one constants and predicates for primitive scalar representations.
macro_rules! impl_identities {
    ($($ty:ty => ($zero:expr, $one:expr)),+ $(,)?) => {
        $(
            impl AdditiveIdentity for $ty {
                const ZERO: Self = $zero;

                #[inline]
                fn is_zero(&self) -> bool {
                    *self == Self::ZERO
                }
            }

            impl MultiplicativeIdentity for $ty {
                const ONE: Self = $one;

                #[inline]
                fn is_one(&self) -> bool {
                    *self == Self::ONE
                }
            }
        )+
    };
}

impl_identities!(
    f32 => (0.0, 1.0),
    f64 => (0.0, 1.0),
    i8 => (0, 1),
    i16 => (0, 1),
    i32 => (0, 1),
    i64 => (0, 1),
    i128 => (0, 1),
    isize => (0, 1),
    u8 => (0, 1),
    u16 => (0, 1),
    u32 => (0, 1),
    u64 => (0, 1),
    u128 => (0, 1),
    usize => (0, 1),
);
#[cfg(feature = "half")]
impl_identities!(f16 => (f16::ZERO, f16::ONE), bf16 => (bf16::ZERO, bf16::ONE));
