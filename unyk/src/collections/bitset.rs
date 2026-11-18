//! Inline and heap-backed bitsets, with borrowed views over existing bit storage.

use core::iter::FusedIterator;

/// A fixed-capacity set of integer indices stored in `N` bytes.
///
/// The set contains `8 * N` possible indices, numbered from zero. It uses no
/// allocation. Out-of-range indices passed to [`contains`](Self::contains),
/// [`insert`](Self::insert), or [`remove`](Self::remove) panic.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FixedBitSet<const N: usize>([u8; N]);

impl<const N: usize> FixedBitSet<N> {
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

    /// Borrows the inline storage as a bit view.
    pub fn as_bits(&self) -> BitSlice<'_> {
        BitSlice::new(&self.0, Self::CAPACITY)
    }

    /// Exclusively borrows the inline storage as a bit view.
    pub fn as_bits_mut(&mut self) -> BitSliceMut<'_> {
        BitSliceMut::new(&mut self.0, Self::CAPACITY)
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
    pub fn iter(&self) -> BitIter<'_> {
        self.as_bits().iter()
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

impl<const N: usize> Default for FixedBitSet<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FromIterator<usize> for FixedBitSet<N> {
    fn from_iter<I: IntoIterator<Item = usize>>(indices: I) -> Self {
        let mut set = Self::new();
        set.extend(indices);
        set
    }
}

impl<const N: usize> Extend<usize> for FixedBitSet<N> {
    fn extend<I: IntoIterator<Item = usize>>(&mut self, indices: I) {
        for index in indices {
            self.insert(index);
        }
    }
}

/// A fixed-capacity set containing any subset of the 256 possible `u8` values.
///
/// This alias uses 32 bytes, with each `u8` value selecting one bit.
pub type BitSetU8 = FixedBitSet<32>;

/// Inline bitset for the complete u8 domain.
pub type FixedBitSetU8 = FixedBitSet<32>;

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

/// Shared view of a zero-based range of bits in existing bytes.
/// Bit zero is the least significant bit of the first byte. Trailing padding
/// bits are ignored by queries and iteration.
#[derive(Clone, Copy, Debug)]
pub struct BitSlice<'a> {
    bytes: &'a [u8],
    capacity: usize,
}
impl<'a> BitSlice<'a> {
    /// Borrows capacity bits; panics if the byte slice is too short.
    pub fn new(bytes: &'a [u8], capacity: usize) -> Self {
        let needed = capacity.div_ceil(8);
        assert!(needed <= bytes.len(), "bit storage too short");
        Self {
            bytes: &bytes[..needed],
            capacity,
        }
    }
    /// Number of addressable bits, independently of membership.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }
    /// Underlying bytes, including padding in the last byte.
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// Tests a bit; panics outside the view.
    pub fn contains(&self, index: usize) -> bool {
        assert!(index < self.capacity, "bitset index out of bounds");
        self.bytes[index / 8] & (1 << (index % 8)) != 0
    }
    /// Number of set bits, excluding trailing padding.
    pub fn len(&self) -> usize {
        self.bytes
            .iter()
            .enumerate()
            .map(|(i, &byte)| {
                let valid = (self.capacity - i * 8).min(8);
                (byte & (u8::MAX >> (8 - valid))).count_ones() as usize
            })
            .sum()
    }
    /// Whether all addressable bits are clear.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Iterates over set indices from either end, skipping padding.
    pub fn iter(&self) -> BitIter<'a> {
        BitIter {
            bytes: self.bytes,
            front: 0,
            back: self.capacity,
            remaining: self.len(),
        }
    }
}

/// Exclusive bit view. Mutations preserve bits outside the logical view,
/// including padding in its last byte.
#[derive(Debug)]
pub struct BitSliceMut<'a> {
    bytes: &'a mut [u8],
    capacity: usize,
}
impl<'a> BitSliceMut<'a> {
    /// Borrows capacity bits exclusively; panics if storage is too short.
    pub fn new(bytes: &'a mut [u8], capacity: usize) -> Self {
        let needed = capacity.div_ceil(8);
        assert!(needed <= bytes.len(), "bit storage too short");
        Self {
            bytes: &mut bytes[..needed],
            capacity,
        }
    }
    /// Creates a shared view with a shorter borrow.
    pub fn as_bits(&self) -> BitSlice<'_> {
        BitSlice::new(self.bytes, self.capacity)
    }
    /// Number of addressable bits.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }
    /// Number of set bits.
    pub fn len(&self) -> usize {
        self.as_bits().len()
    }
    /// Whether every addressable bit is clear.
    pub fn is_empty(&self) -> bool {
        self.as_bits().is_empty()
    }
    /// Tests a bit, panicking outside the view.
    pub fn contains(&self, index: usize) -> bool {
        self.as_bits().contains(index)
    }
    /// Iterates over set indices without permitting mutation during iteration.
    pub fn iter(&self) -> BitIter<'_> {
        self.as_bits().iter()
    }
    /// Sets a bit; returns true if it was previously clear. Panics out of bounds.
    pub fn insert(&mut self, index: usize) -> bool {
        let previous = self.contains(index);
        self.bytes[index / 8] |= 1 << (index % 8);
        !previous
    }
    /// Clears a bit; returns its previous value. Panics out of bounds.
    pub fn remove(&mut self, index: usize) -> bool {
        let previous = self.contains(index);
        self.bytes[index / 8] &= !(1 << (index % 8));
        previous
    }
    /// Clears every addressable bit, preserving padding.
    pub fn clear(&mut self) {
        self.fill(false);
    }
    /// Sets every addressable bit to value, preserving padding.
    pub fn fill(&mut self, value: bool) {
        for (i, byte) in self.bytes.iter_mut().enumerate() {
            let valid = (self.capacity - i * 8).min(8);
            let mask = u8::MAX >> (8 - valid);
            if value {
                *byte |= mask;
            } else {
                *byte &= !mask;
            }
        }
    }
}

/// Double-ended iterator over the set indices in a bit view.
#[derive(Clone, Debug)]
pub struct BitIter<'a> {
    bytes: &'a [u8],
    front: usize,
    back: usize,
    remaining: usize,
}
impl Iterator for BitIter<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        while self.front < self.back {
            let byte_index = self.front / 8;
            let mut bits = self.bytes[byte_index] & (u8::MAX << (self.front % 8));
            if byte_index == (self.back - 1) / 8 {
                bits &= u8::MAX >> (7 - (self.back - 1) % 8);
            }
            if bits != 0 {
                let index = byte_index * 8 + bits.trailing_zeros() as usize;
                self.front = index + 1;
                self.remaining -= 1;
                return Some(index);
            }
            self.front = self.front.saturating_add(8 - self.front % 8).min(self.back);
        }
        None
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl DoubleEndedIterator for BitIter<'_> {
    fn next_back(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        while self.front < self.back {
            let byte_index = (self.back - 1) / 8;
            let mut bits = self.bytes[byte_index] & (u8::MAX >> (7 - (self.back - 1) % 8));
            if byte_index == self.front / 8 {
                bits &= u8::MAX << (self.front % 8);
            }
            if bits != 0 {
                let index = byte_index * 8 + 7 - bits.leading_zeros() as usize;
                self.back = index;
                self.remaining -= 1;
                return Some(index);
            }
            self.back = byte_index * 8;
        }
        None
    }
}
impl ExactSizeIterator for BitIter<'_> {}
impl FusedIterator for BitIter<'_> {}

/// Heap-backed growable set of zero-based integer indices.
/// Inserting beyond capacity grows the set; querying or removing an out-of-range
/// index returns false. Capacity counts addressable bits; len counts set bits.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, Default)]
pub struct BitSet {
    bytes: alloc::vec::Vec<u8>,
    capacity: usize,
}
#[cfg(feature = "alloc")]
impl BitSet {
    /// Creates an empty set without allocating.
    pub const fn new() -> Self {
        Self {
            bytes: alloc::vec::Vec::new(),
            capacity: 0,
        }
    }
    /// Creates an empty set with capacity addressable bits.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: alloc::vec![0; capacity.div_ceil(8)],
            capacity,
        }
    }
    /// Borrows the bit storage.
    pub fn as_bits(&self) -> BitSlice<'_> {
        BitSlice::new(&self.bytes, self.capacity)
    }
    /// Exclusively borrows the bit storage.
    pub fn as_bits_mut(&mut self) -> BitSliceMut<'_> {
        BitSliceMut::new(&mut self.bytes, self.capacity)
    }
    /// Number of addressable bits without growing logical storage.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }
    /// Number of set bits.
    pub fn len(&self) -> usize {
        self.as_bits().len()
    }
    /// Whether the set has no members.
    pub fn is_empty(&self) -> bool {
        self.as_bits().is_empty()
    }
    /// Tests membership; out-of-range indices are absent.
    pub fn contains(&self, index: usize) -> bool {
        index < self.capacity && self.as_bits().contains(index)
    }
    /// Inserts an index, growing as necessary; returns true for a new member.
    pub fn insert(&mut self, index: usize) -> bool {
        if index >= self.capacity {
            self.resize(index.checked_add(1).expect("bitset capacity overflow"));
        }
        self.as_bits_mut().insert(index)
    }
    /// Removes an index, returning whether it was present.
    pub fn remove(&mut self, index: usize) -> bool {
        index < self.capacity && self.as_bits_mut().remove(index)
    }
    /// Clears all members while retaining capacity.
    pub fn clear(&mut self) {
        self.bytes.fill(0);
    }
    /// Changes logical capacity, clearing removed bits and initializing new bits to zero.
    pub fn resize(&mut self, capacity: usize) {
        self.bytes.resize(capacity.div_ceil(8), 0);
        self.capacity = capacity;
        if capacity % 8 != 0 {
            *self.bytes.last_mut().unwrap() &= u8::MAX >> (8 - capacity % 8);
        }
    }
    /// Reserves additional addressable bits, initializing them to zero.
    pub fn reserve(&mut self, additional: usize) {
        self.resize(
            self.capacity
                .checked_add(additional)
                .expect("bitset capacity overflow"),
        );
    }
    /// Releases unused allocation capacity; the addressable bit range is unchanged.
    pub fn shrink_to_fit(&mut self) {
        self.bytes.shrink_to_fit();
    }
    /// Iterates over members in ascending or descending order.
    pub fn iter(&self) -> BitIter<'_> {
        self.as_bits().iter()
    }
    fn combine(&self, other: &Self, capacity: usize, f: impl Fn(u8, u8) -> u8) -> Self {
        let mut result = Self::with_capacity(capacity);
        for (i, byte) in result.bytes.iter_mut().enumerate() {
            *byte = f(
                self.bytes.get(i).copied().unwrap_or(0),
                other.bytes.get(i).copied().unwrap_or(0),
            );
        }
        result.resize(capacity);
        result
    }
    /// Returns the union, using the larger logical capacity.
    pub fn union(&self, other: &Self) -> Self {
        self.combine(other, self.capacity.max(other.capacity), |a, b| a | b)
    }
    /// Returns the intersection, using the smaller logical capacity.
    pub fn intersection(&self, other: &Self) -> Self {
        self.combine(other, self.capacity.min(other.capacity), |a, b| a & b)
    }
    /// Returns members absent from other, retaining self's capacity.
    pub fn difference(&self, other: &Self) -> Self {
        self.combine(other, self.capacity, |a, b| a & !b)
    }
    /// Returns members present in exactly one set.
    pub fn symmetric_difference(&self, other: &Self) -> Self {
        self.combine(other, self.capacity.max(other.capacity), |a, b| a ^ b)
    }
    /// Whether every member is also present in other.
    pub fn is_subset(&self, other: &Self) -> bool {
        self.iter().all(|index| other.contains(index))
    }
    /// Whether there are no common members.
    pub fn is_disjoint(&self, other: &Self) -> bool {
        self.iter().all(|index| !other.contains(index))
    }
}
#[cfg(feature = "alloc")]
impl Extend<usize> for BitSet {
    fn extend<I: IntoIterator<Item = usize>>(&mut self, values: I) {
        for value in values {
            self.insert(value);
        }
    }
}
#[cfg(feature = "alloc")]
impl FromIterator<usize> for BitSet {
    fn from_iter<I: IntoIterator<Item = usize>>(values: I) -> Self {
        let mut set = Self::new();
        set.extend(values);
        set
    }
}
#[cfg(feature = "alloc")]
impl PartialEq for BitSet {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}
#[cfg(feature = "alloc")]
impl Eq for BitSet {}
#[cfg(feature = "alloc")]
impl core::hash::Hash for BitSet {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::hash::Hash::hash(&self.len(), state);
        for index in self.iter() {
            core::hash::Hash::hash(&index, state);
        }
    }
}
