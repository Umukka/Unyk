//! Scalar capability traits, integer overflow policies, and their implementations.
//!
//! Import only the capabilities a generic algorithm uses. Numeric contracts in
//! [`crate::num`] do not imply every operation in this module.

pub mod abs;
pub mod bits;
pub mod cast;
pub mod cmp;
pub mod euclid;
pub mod exp;
pub mod hyperbolic;
pub mod inv;
pub mod log;
pub mod mul_add;
pub mod multiple;
pub mod pow;
pub mod root;
pub mod sign;
pub mod special;
pub mod sqrt;
pub mod trig;

mod arithmetic;
pub use arithmetic::*;
