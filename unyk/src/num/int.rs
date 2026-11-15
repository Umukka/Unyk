//! Fundamental integer contracts; operation capabilities use explicit bounds.
pub use crate::num::nonzero::NonZeroInt;
use crate::{
    num::{
        identity::{AdditiveIdentity, MultiplicativeIdentity},
        nonzero::NonZero,
    },
    ops::{CheckedLcm, Gcd, Lcm},
};
use core::fmt::Debug;
use core::hash::Hash;

use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

/// Shared integer representation properties and core arithmetic operators.
///
/// Additional overflow policies and bit operations require their own trait bounds.
/// Implementations may represent all integers of a width or only nonzero values.
pub trait Int:
    Debug
    + Copy
    + Eq
    + Ord
    + MultiplicativeIdentity
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + RemAssign
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + BitAndAssign
    + BitOrAssign
    + BitXorAssign
    + Shl<Output = Self>
    + Shr<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
    + ShlAssign
    + ShrAssign
    + ShlAssign<u32>
    + ShrAssign<u32>
{
    /// Unsigned counterpart of the same width and representation family.
    type Unsigned: UnsignedInt;
    /// Number of bits in the underlying integer representation.
    const BITS: u32;
    /// Smallest representable value of this type.
    const MIN: Self;
    /// Largest representable value of this type.
    const MAX: Self;
}

/// An integer representation that includes zero and can construct a nonzero counterpart.
pub trait ZeroableInt: Int<Unsigned = Self::ZeroableUnsigned> + AdditiveIdentity {
    /// Unsigned, zeroable counterpart, equal to [`Int::Unsigned`].
    /// The equality witness propagates zeroability without recursive supertrait bounds.
    type ZeroableUnsigned: UnsignedInt + ZeroableInt<ZeroableUnsigned = Self::ZeroableUnsigned>;
    /// Storage for the nonzero wrapper; primitive implementations use core niche types.
    type NonZeroStorage: Copy + Eq + Ord + Debug + Hash;
    /// Nonzero wrapper whose underlying representation is `Self`.
    type NonZero: NonZeroInt<Inner = Self>;
    /// Constructs the nonzero counterpart, returning `None` exactly for zero.
    fn make_nonzero(self) -> Option<Self::NonZero>;
    /// # Safety
    /// The value must not be zero.
    unsafe fn make_nonzero_unchecked(self) -> Self::NonZero;
}

/// A signed integer and its unsigned counterpart, with representation-preserving casts.
pub trait SignedInt: Int<Unsigned: UnsignedInt<Signed = Self>> + Neg<Output = Self> {
    /// Reinterprets the integer bits as the corresponding unsigned type.
    fn cast_unsigned(self) -> Self::Unsigned;
}

/// An unsigned integer and its corresponding signed representation.
pub trait UnsignedInt: Int<Unsigned = Self> {
    /// Signed counterpart with the same bit width and this unsigned counterpart.
    type Signed: SignedInt<Unsigned = Self>;
    /// Returns whether exactly one bit is set; zero returns `false`.
    fn is_power_of_two(self) -> bool;
    /// Returns whether `self` is a multiple of `rhs`.
    /// Only zero is a multiple of zero.
    fn is_multiple_of(self, rhs: Self) -> bool;
    /// Reinterprets the integer bits as the corresponding signed type.
    fn cast_signed(self) -> Self::Signed;
}

/// Builds niche-preserving nonzero wrappers from primitive integer values.
macro_rules! impl_nonzero_construction {
    ($ty:ty) => {
        #[inline]
        fn make_nonzero(self) -> Option<Self::NonZero> {
            core::num::NonZero::<$ty>::new(self).map(NonZero::from)
        }
        #[inline]
        unsafe fn make_nonzero_unchecked(self) -> Self::NonZero {
            // SAFETY: the caller guarantees that self is nonzero.
            NonZero::from(unsafe { core::num::NonZero::<$ty>::new_unchecked(self) })
        }
    };
}

/// Connects signed and unsigned integer representations and nonzero storage types.
macro_rules! impl_int_pairs {
    ($(($signed:ty, $unsigned:ty)),+ $(,)?) => {
        $(
            impl ZeroableInt for $signed {
                type ZeroableUnsigned=$unsigned;
 type NonZeroStorage=core::num::NonZero<$signed>;
 type NonZero=NonZero<$signed>;
 impl_nonzero_construction!($signed);
}
impl Int for $signed {

                type Unsigned=$unsigned;

                const BITS: u32 = <$signed>::BITS;
                const MIN: Self = <$signed>::MIN;
                const MAX: Self = <$signed>::MAX;

            }

            impl SignedInt for $signed {

                #[inline]
                fn cast_unsigned(self) -> Self::Unsigned {
                    <$signed>::cast_unsigned(self)
                }
            }

            impl ZeroableInt for $unsigned {
                type ZeroableUnsigned=$unsigned;
 type NonZeroStorage=core::num::NonZero<$unsigned>;
 type NonZero=NonZero<$unsigned>;
 impl_nonzero_construction!($unsigned);
}
impl Int for $unsigned {

                type Unsigned=Self;

                const BITS: u32 = <$unsigned>::BITS;
                const MIN: Self = <$unsigned>::MIN;
                const MAX: Self = <$unsigned>::MAX;

            }

            impl UnsignedInt for $unsigned {

                type Signed = $signed;

                #[inline]
                fn is_power_of_two(self) -> bool {
                    <$unsigned>::is_power_of_two(self)
                }

                #[inline]
                fn is_multiple_of(self, rhs: Self) -> bool {
                    <$unsigned>::is_multiple_of(self, rhs)
                }
                #[inline]
                fn cast_signed(self) -> Self::Signed {
                    <$unsigned>::cast_signed(self)
                }
            }

            impl Gcd for $unsigned {
                type Output = Self;
                fn gcd(mut self, mut rhs: Self) -> Self {
                    while rhs != 0 {
                        let remainder = self % rhs;
                        self = rhs;
                        rhs = remainder;
                    }
                    self
                }
            }

            impl CheckedLcm for $unsigned {
                type Output = Self;
                #[inline]
                fn checked_lcm(self, rhs: Self) -> Option<Self> {
                    if self == 0 || rhs == 0 {
                        Some(0)
                    } else {
                        (self / Gcd::gcd(self, rhs)).checked_mul(rhs)
                    }
                }
            }

            impl Lcm for $unsigned {
                type Output = Self;
                #[inline]
                fn lcm(self, rhs: Self) -> Self {
                    CheckedLcm::checked_lcm(self, rhs).expect("unsigned lcm overflow")
                }
            }
        )+
    };
}

impl_int_pairs!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize),
);
