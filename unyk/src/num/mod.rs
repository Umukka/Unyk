//! Fundamental numeric contracts and numeric representations.
pub mod complex;
pub mod float;
pub mod identity;
pub mod int;
pub mod nonzero;
#[cfg(feature = "rationals")]
pub mod ratio;
pub mod wide;

pub use complex::{Complex, Complex32, Complex64};
pub use float::Float;
#[cfg(feature = "half")]
pub use half::{bf16, f16};
pub use identity::{AdditiveIdentity, MultiplicativeIdentity};
pub use int::{Int, SignedInt, UnsignedInt, ZeroableInt};
pub use nonzero::{NonZero, NonZeroInt, ZeroError};
#[cfg(feature = "rationals")]
pub use ratio::Rational;
pub use wide::Wide;
