//! Utilities, numeric types, and time representations for `no_std` Rust.
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(
    feature = "bitset",
    feature = "rolling-buffer",
    feature = "fixed-vec",
    feature = "slab-array",
    feature = "slab-pool",
    feature = "vec-pool",
    feature = "slab-vec",
    feature = "small-vec",
    feature = "raw-vec"
))]
pub mod collections;

#[cfg(feature = "fnv1a64")]
pub mod hash;

#[cfg(feature = "ml")]
pub mod ml;

#[cfg(any(feature = "mem", feature = "output-buffer"))]
pub mod mem;

#[cfg(any(feature = "vectors", feature = "matrices", feature = "quaternions"))]
pub mod linalg;
pub mod num;

pub mod ops;

pub mod approx;
pub(crate) mod kernels;
pub mod ptr;
#[cfg(feature = "time")]
pub mod time;
#[cfg(feature = "derive")]
pub use unyk_derive::FeatureEncoding;

pub mod marker;
