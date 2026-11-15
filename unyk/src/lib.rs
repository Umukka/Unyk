//! Utilities, numeric types, and time representations for `no_std` Rust.
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Fixed-capacity, rolling, and slab-based collections.
#[cfg(any(
    feature = "rolling-buffer",
    feature = "fixed-vec",
    feature = "slab-array",
    feature = "slab-pool"
))]
pub mod collections;

/// Hashing utilities.
#[cfg(feature = "fnv1a64")]
pub mod hash;

/// Generic floating-point feature encoding.
#[cfg(feature = "ml")]
pub mod ml;

/// Uninitialized output buffers.
#[cfg(any(feature = "mem", feature = "output-buffer"))]
pub mod mem;

/// Fixed-size vectors, matrices, and quaternions.
#[cfg(feature = "vectors")]
pub mod linalg;
/// Fundamental numeric contracts and representations.
pub mod num;

pub mod ops;

pub mod approx;
pub(crate) mod kernels;
/// Borrowed base-pointer utilities.
pub mod ptr;
#[cfg(feature = "time")]
pub mod time;
#[cfg(feature = "derive")]
pub use unyk_derive::FeatureEncoding;
