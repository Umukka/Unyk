//! Fixed-capacity sets represented by compact bit arrays.

use core::iter::FusedIterator;

/// A fixed-capacity set of integer indices stored in `N` bytes.
///
/// The set contains `8 * N` possible indices, numbered from zero. It uses no
/// allocation. Out-of-range indices passed to [`contains`](Self::contains),
/// [`insert`](Self::insert), or [`remove`](Self::remove) panic.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BitSet<const N: usize>([u8; N]);

impl<const N: usize> BitSet<N> {
    /// The number of indices represented by this bitset.
    pub const CAPACITY: usize = N.saturating_mul(u8::BITS as usize);

    /// Creates an empty bitset.
    #[inline]
    pub const fn new() -> Self {
        Self([0; N])
    }

    /// Creates a bitset from its byte representation.
    #[inline]
    pub const fn from_bytes(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    /// Returns the stored bytes.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; N] {
        &self.0
    }

    /// Returns whether `index` is present.
    ///
    /// # Panics
    /// Panics if `index` is greater than or equal to [`CAPACITY`](Self::CAPACITY).
    #[inline]
    pub fn contains(&self, index: usize) -> bool {
        let (byte, mask) = Self::byte_and_mask(index);
        self.0[byte] & mask != 0
    }

    /// Inserts `index`, returning `true` if it was newly added.
    ///
    /// # Panics
    /// Panics if `index` is greater than or equal to [`CAPACITY`](Self::CAPACITY).
    #[inline]
    pub fn insert(&mut self, index: usize) -> bool {
        let (byte, mask) = Self::byte_and_mask(index);
        let was_absent = self.0[byte] & mask == 0;
        self.0[byte] |= mask;
        was_absent
    }

    /// Removes `index`, returning `true` if it was present.
    ///
    /// # Panics
    /// Panics if `index` is greater than or equal to [`CAPACITY`](Self::CAPACITY).
    #[inline]
    pub fn remove(&mut self, index: usize) -> bool {
        let (byte, mask) = Self::byte_and_mask(index);
        let was_present = self.0[byte] & mask != 0;
        self.0[byte] &= !mask;
        was_present
    }

    /// Removes every index from the set.
    #[inline]
    pub fn clear(&mut self) {
        self.0.fill(0);
    }

    /// Returns the number of indices in the set.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.iter().map(|byte| byte.count_ones() as usize).sum()
    }

    /// Returns whether the set contains no indices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&byte| byte == 0)
    }

    /// Returns an iterator over present indices in ascending order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = usize> + FusedIterator + '_ {
        BitSetIter {
            bytes: &self.0,
            next_byte: 0,
            current_byte: 0,
            remaining_bits: 0,
            remaining: self.len(),
        }
    }

    /// Returns the union of this set and `other`.
    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    /// Returns the intersection of this set and `other`.
    #[inline]
    pub fn intersection(&self, other: &Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    /// Returns the indices in this set that are absent from `other`.
    #[inline]
    pub fn difference(&self, other: &Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] & !other.0[i]))
    }

    /// Returns the symmetric difference of this set and `other`.
    #[inline]
    pub fn symmetric_difference(&self, other: &Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] ^ other.0[i]))
    }

    /// Returns whether every index in this set is also in `other`.
    #[inline]
    pub fn is_subset(&self, other: &Self) -> bool {
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(&left, &right)| left & !right == 0)
    }

    /// Returns whether this set and `other` have no indices in common.
    #[inline]
    pub fn is_disjoint(&self, other: &Self) -> bool {
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(&left, &right)| left & right == 0)
    }

    #[inline]
    fn byte_and_mask(index: usize) -> (usize, u8) {
        let byte = index / u8::BITS as usize;
        assert!(byte < N, "bitset index out of bounds");
        (byte, 1 << (index % u8::BITS as usize))
    }
}

impl<const N: usize> Default for BitSet<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FromIterator<usize> for BitSet<N> {
    fn from_iter<I: IntoIterator<Item = usize>>(indices: I) -> Self {
        let mut set = Self::new();
        set.extend(indices);
        set
    }
}

impl<const N: usize> Extend<usize> for BitSet<N> {
    fn extend<I: IntoIterator<Item = usize>>(&mut self, indices: I) {
        for index in indices {
            self.insert(index);
        }
    }
}

/// A fixed-capacity set containing any subset of the 256 possible `u8` values.
///
/// This alias uses 32 bytes, with each `u8` value selecting one bit.
pub type BitSetU8 = BitSet<32>;

impl<T: Copy + Into<u8>> From<&[T]> for BitSetU8 {
    fn from(values: &[T]) -> Self {
        let mut set = Self::new();
        set.extend(values.iter().map(|value| (*value).into()));
        set
    }
}

impl FromIterator<u8> for BitSetU8 {
    fn from_iter<I: IntoIterator<Item = u8>>(values: I) -> Self {
        let mut set = Self::new();
        set.extend(values);
        set
    }
}

impl Extend<u8> for BitSetU8 {
    fn extend<I: IntoIterator<Item = u8>>(&mut self, values: I) {
        for value in values {
            self.insert(value as usize);
        }
    }
}

struct BitSetIter<'a, const N: usize> {
    bytes: &'a [u8; N],
    next_byte: usize,
    current_byte: usize,
    remaining_bits: u8,
    remaining: usize,
}

impl<const N: usize> Iterator for BitSetIter<'_, N> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.remaining_bits != 0 {
                let bit = self.remaining_bits.trailing_zeros() as usize;
                self.remaining_bits &= self.remaining_bits - 1;
                self.remaining -= 1;
                return Some(self.current_byte * u8::BITS as usize + bit);
            }

            if self.next_byte == N {
                return None;
            }

            self.current_byte = self.next_byte;
            self.remaining_bits = self.bytes[self.next_byte];
            self.next_byte += 1;
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<const N: usize> ExactSizeIterator for BitSetIter<'_, N> {}
impl<const N: usize> FusedIterator for BitSetIter<'_, N> {}
