//! Deterministic noncryptographic hashing utilities.

#[cfg(feature = "fnv1a64")]
mod fnv1a64;

#[cfg(feature = "fnv1a64")]
pub use fnv1a64::Fnv1a64;
