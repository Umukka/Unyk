//! Deterministic, non-cryptographic hashing using FNV-1a.
//!
//! FNV-1a is suitable for general-purpose non-cryptographic hashing, including
//! content checksums and Rust's [`core::hash::Hash`] trait. It is not suitable
//! for authentication or for hash tables exposed to adversarial inputs.
//! Callers hashing multiple values into one stream should use unambiguous framing.

use core::hash::Hasher;

/// Incremental 64-bit FNV-1a hash, stable across platforms and process launches.
#[derive(Clone, Copy, Debug)]
pub struct Fnv1a64(u64);

impl Default for Fnv1a64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv1a64 {
    /// Start with the standard FNV-1a offset basis.
    #[inline]
    pub const fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    /// Append bytes in order. Splitting a stream into chunks does not change its hash.
    pub fn update(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
        }
    }

    /// Return the current hash without resetting the accumulator.
    #[inline]
    pub const fn finish(&self) -> u64 {
        self.0
    }

    /// Hash a complete byte slice.
    #[inline]
    pub fn hash(bytes: &[u8]) -> u64 {
        let mut hash = Self::new();
        hash.update(bytes);
        hash.finish()
    }
}

impl Hasher for Fnv1a64 {
    #[inline]
    fn finish(&self) -> u64 {
        Fnv1a64::finish(self)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.update(bytes);
    }
}
