//! A vector with inline storage and a compile-time capacity.

#[cfg(feature = "ml")]
use crate::num::float::Float;

use core::{
    cmp, fmt,
    hash::{Hash, Hasher},
    iter::FusedIterator,
    mem::{ManuallyDrop, MaybeUninit},
    ops::{Deref, DerefMut},
    ptr, slice,
};

/// Returned when an operation would exceed the buffer's capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityError;

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("insufficient capacity")
    }
}

impl core::error::Error for CapacityError {}

/// A stack-allocated vector with capacity `N`.
///
/// The buffer stores only its initialized prefix and dereferences to a slice of
/// that prefix. Inserting beyond capacity panics unless using a fallible method.
pub struct FixedVec<T, const N: usize> {
    /// Inline storage; only the owned initialized range may be read or dropped.
    buffer: [MaybeUninit<T>; N],
    /// Number of initialized elements owned by the vector.
    length: usize,
}

impl<T, const N: usize> FixedVec<T, N> {
    /// Creates an empty buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buffer: [const { MaybeUninit::uninit() }; N],
            length: 0,
        }
    }

    /// Returns the number of initialized elements.
    #[inline]
    pub const fn len(&self) -> usize {
        self.length
    }

    /// Returns whether the buffer contains no elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Returns whether the buffer has reached its fixed capacity.
    #[inline]
    pub const fn is_full(&self) -> bool {
        self.length == N
    }

    /// Returns the fixed capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns the number of additional elements the buffer can hold.
    #[inline]
    pub const fn remaining_cap(&self) -> usize {
        N - self.length
    }

    /// Pushes a value.
    ///
    /// # Panics
    /// Panics if the buffer is full.
    #[inline]
    pub fn push(&mut self, value: T) {
        assert!(self.length < N, "FixedVec overflow: capacity is {N}");
        self.buffer[self.length].write(value);
        self.length += 1;
    }

    /// Pushes a value, handing it back if the buffer is full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        if self.length == N {
            return Err(value);
        }
        self.buffer[self.length].write(value);
        self.length += 1;
        Ok(())
    }

    /// Removes and returns the last element, or `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.length == 0 {
            None
        } else {
            self.length -= 1;
            // SAFETY: the slot at the old `length - 1` was initialized, and
            // `length` has already been decremented so it won't be read again.
            Some(unsafe { self.buffer[self.length].assume_init_read() })
        }
    }

    /// Removes the element at `idx` and replaces it with the last element.
    ///
    /// # Panics
    /// Panics if `idx >= len`.
    pub fn swap_remove(&mut self, idx: usize) -> T {
        let len = self.length;
        assert!(
            idx < len,
            "swap_remove index (is {idx}) should be < len (is {len})"
        );
        // SAFETY: `idx < len`, so both `idx` and `len - 1` are initialized.
        // `ptr::copy` tolerates `idx == len - 1` (same location).
        unsafe {
            let base = self.buffer.as_mut_ptr().cast::<T>();
            let removed = ptr::read(base.add(idx));
            ptr::copy(base.add(len - 1), base.add(idx), 1);
            self.length = len - 1;
            removed
        }
    }

    /// Removes the element at `idx`, shifting all later elements down.
    ///
    /// # Panics
    /// Panics if `idx >= len`.
    #[inline]
    pub fn shift_remove(&mut self, idx: usize) -> T {
        let len = self.length;
        assert!(
            idx < len,
            "shift_remove index (is {idx}) should be < len (is {len})"
        );
        // SAFETY: `idx < len`, so the read and the `len - idx - 1` element
        // move stay inside the initialized prefix.
        unsafe {
            let p = self.buffer.as_mut_ptr().cast::<T>().add(idx);
            let removed = ptr::read(p);
            ptr::copy(p.add(1), p, len - idx - 1);
            self.length = len - 1;
            removed
        }
    }

    /// Drops elements after `new_len`; does nothing if `new_len >= len()`.
    pub fn truncate(&mut self, new_len: usize) {
        let old_len = self.length;
        if new_len >= old_len {
            return;
        }
        // Set the length *first*: if an element's `Drop` panics, the elements
        // are already out of the live range and can't be dropped again.
        self.length = new_len;
        // SAFETY: `new_len..old_len` was initialized and is now unowned.
        // Slice drop glue keeps dropping the remaining elements even if one panics.
        unsafe {
            let tail = ptr::slice_from_raw_parts_mut(
                self.buffer.as_mut_ptr().cast::<T>().add(new_len),
                old_len - new_len,
            );
            ptr::drop_in_place(tail);
        }
    }

    /// Removes and drops all elements.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Clones `slice` onto the end of the buffer.
    ///
    /// # Panics
    /// Panics before modifying the buffer if the slice does not fit.
    pub fn extend_from_slice(&mut self, slice: &[T])
    where
        T: Clone,
    {
        assert!(
            slice.len() <= self.remaining_cap(),
            "FixedVec overflow: need {}, have {}",
            slice.len(),
            self.remaining_cap()
        );
        // `push` bumps `length` per element, so a panicking `clone` is safe.
        for item in slice {
            self.push(item.clone());
        }
    }

    /// Like [`extend_from_slice`](Self::extend_from_slice) but returns an
    /// error (without modifying the buffer) if the slice doesn't fit.
    /// On capacity failure the buffer is unchanged.
    #[inline]
    pub fn try_extend_from_slice(&mut self, slice: &[T]) -> Result<(), CapacityError>
    where
        T: Clone,
    {
        if slice.len() > self.remaining_cap() {
            return Err(CapacityError);
        }
        self.extend_from_slice(slice);
        Ok(())
    }

    /// Copies `slice` onto the end of the buffer.
    ///
    /// # Panics
    /// Panics before modifying the buffer if the slice does not fit.
    pub fn append(&mut self, slice: &[T])
    where
        T: Copy,
    {
        assert!(
            slice.len() <= self.remaining_cap(),
            "FixedVec overflow: need {}, have {}",
            slice.len(),
            self.remaining_cap()
        );
        // SAFETY: capacity was checked, `T: Copy` makes a bitwise copy a valid
        // duplicate, and `&[T]` can't overlap our exclusively borrowed buffer.
        unsafe {
            let dst = self.buffer.as_mut_ptr().cast::<T>().add(self.length);
            ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len());
        }
        self.length += slice.len();
    }

    /// Returns the initialized elements as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `buffer[..length]` is initialized.
        unsafe { slice::from_raw_parts(self.buffer.as_ptr().cast::<T>(), self.length) }
    }

    /// Returns the initialized elements as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `buffer[..length]` is initialized and we hold `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.buffer.as_mut_ptr().cast::<T>(), self.length) }
    }
}

// `get`, `get_mut`, `get_unchecked(_mut)`, `Index` and `IndexMut` (for
// `usize` and every range type) all come from `Deref<Target = [T]>`.

impl<T, const N: usize> Deref for FixedVec<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> DerefMut for FixedVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const N: usize> AsRef<[T]> for FixedVec<T, N> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> AsMut<[T]> for FixedVec<T, N> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const N: usize> Default for FixedVec<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, const N: usize> Clone for FixedVec<T, N> {
    fn clone(&self) -> Self {
        let mut cloned = Self::new();
        for item in self.as_slice() {
            cloned.push(item.clone());
        }
        cloned
    }
}

impl<T, const N: usize> Drop for FixedVec<T, N> {
    fn drop(&mut self) {
        self.clear();
    }
}

impl<T: fmt::Debug, const N: usize> fmt::Debug for FixedVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: fmt::Display, const N: usize> fmt::Display for FixedVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, item) in self.as_slice().iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt::Display::fmt(item, f)?;
        }
        f.write_str("]")
    }
}

impl<T, const N: usize> From<[T; N]> for FixedVec<T, N> {
    #[inline]
    fn from(array: [T; N]) -> Self {
        Self {
            buffer: array.map(MaybeUninit::new),
            length: N,
        }
    }
}

impl<T: Clone, const N: usize> TryFrom<&[T]> for FixedVec<T, N> {
    type Error = CapacityError;

    #[inline]
    fn try_from(slice: &[T]) -> Result<Self, Self::Error> {
        let mut buf = Self::new();
        buf.try_extend_from_slice(slice)?;
        Ok(buf)
    }
}

impl<T: PartialEq, const N: usize, const M: usize> PartialEq<FixedVec<T, M>> for FixedVec<T, N> {
    #[inline]
    fn eq(&self, other: &FixedVec<T, M>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T]> for FixedVec<T, N> {
    #[inline]
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq, const N: usize> PartialEq<FixedVec<T, N>> for [T] {
    #[inline]
    fn eq(&self, other: &FixedVec<T, N>) -> bool {
        self == other.as_slice()
    }
}

impl<T: PartialEq, const N: usize, const M: usize> PartialEq<[T; M]> for FixedVec<T, N> {
    #[inline]
    fn eq(&self, other: &[T; M]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq, const N: usize> Eq for FixedVec<T, N> {}

impl<T: PartialOrd, const N: usize> PartialOrd for FixedVec<T, N> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
    }
}

impl<T: Ord, const N: usize> Ord for FixedVec<T, N> {
    #[inline]
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl<T: Hash, const N: usize> Hash for FixedVec<T, N> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// # Panics
/// Panics if the iterator yields more than the remaining capacity.
impl<T, const N: usize> Extend<T> for FixedVec<T, N> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for item in iter {
            self.push(item);
        }
    }
}

/// # Panics
/// Panics if the iterator yields more than `N` items.
impl<T, const N: usize> FromIterator<T> for FixedVec<T, N> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut buf = Self::new();
        buf.extend(iter);
        buf
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a FixedVec<T, N> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a mut FixedVec<T, N> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

/// Owning iterator. Elements in `buffer[start..end]` are still alive.
///
/// Created by consuming a [`FixedVec`].
pub struct IntoIter<T, const N: usize> {
    /// Inline storage; only the owned initialized range may be read or dropped.
    buffer: [MaybeUninit<T>; N],
    /// Inclusive beginning of the iterator's remaining initialized range.
    start: usize,
    /// Exclusive end of the iterator's remaining initialized range.
    end: usize,
}

impl<T, const N: usize> IntoIter<T, N> {
    /// The elements not yet yielded.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `start..end` is initialized and in bounds.
        unsafe {
            slice::from_raw_parts(
                self.buffer.as_ptr().cast::<T>().add(self.start),
                self.end - self.start,
            )
        }
    }
}

impl<T, const N: usize> IntoIterator for FixedVec<T, N> {
    type Item = T;
    type IntoIter = IntoIter<T, N>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        // Suppress `FixedVec::drop`; `IntoIter` takes over ownership.
        let this = ManuallyDrop::new(self);
        IntoIter {
            // SAFETY: `this` is never used or dropped again, so this is a move.
            buffer: unsafe { ptr::read(&this.buffer) },
            start: 0,
            end: this.length,
        }
    }
}

impl<T, const N: usize> Iterator for IntoIter<T, N> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.start < self.end {
            let i = self.start;
            self.start += 1;
            // SAFETY: `i` was in the live range and is now excluded from it.
            Some(unsafe { self.buffer[i].assume_init_read() })
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.end - self.start;
        (n, Some(n))
    }
}

impl<T, const N: usize> DoubleEndedIterator for IntoIter<T, N> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        if self.start < self.end {
            self.end -= 1;
            // SAFETY: as in `next`, from the back.
            Some(unsafe { self.buffer[self.end].assume_init_read() })
        } else {
            None
        }
    }
}

impl<T, const N: usize> ExactSizeIterator for IntoIter<T, N> {}
impl<T, const N: usize> FusedIterator for IntoIter<T, N> {}

impl<T: fmt::Debug, const N: usize> fmt::Debug for IntoIter<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("IntoIter").field(&self.as_slice()).finish()
    }
}

impl<T, const N: usize> Drop for IntoIter<T, N> {
    fn drop(&mut self) {
        // SAFETY: exactly `start..end` is still owned by us.
        unsafe {
            let rest = ptr::slice_from_raw_parts_mut(
                self.buffer.as_mut_ptr().cast::<T>().add(self.start),
                self.end - self.start,
            );
            ptr::drop_in_place(rest);
        }
    }
}

#[cfg(feature = "serde")]
use core::marker::PhantomData;
#[cfg(feature = "serde")]
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{Error as _, SeqAccess, Visitor},
};

#[cfg(feature = "ml")]
use crate::ml::FeatureEncoding;

#[cfg(feature = "serde")]
impl<T: Serialize, const N: usize> Serialize for FixedVec<T, N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for FixedVec<T, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BufVisitor<T, const N: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for BufVisitor<T, N> {
            type Value = FixedVec<T, N>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a sequence of at most {N} elements")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut buf = FixedVec::new();
                while let Some(value) = seq.next_element::<T>()? {
                    if buf.is_full() {
                        return Err(A::Error::invalid_length(N + 1, &self));
                    }
                    buf.push(value);
                }
                Ok(buf)
            }
        }

        deserializer.deserialize_seq(BufVisitor::<T, N>(PhantomData))
    }
}

#[cfg(feature = "ml")]
use crate::mem::OutputBuffer;

#[cfg(feature = "ml")]
impl<T: FeatureEncoding, const N: usize> FeatureEncoding for FixedVec<T, N> {
    const FEATURE_SIZE: usize = T::FEATURE_SIZE * N;

    fn write_feature_encoding<F: Float>(&self, mut out: OutputBuffer<'_, F>) {
        assert!(self.len() == N, "FixedVec must contain {N} items");
        assert!(out.len() >= Self::FEATURE_SIZE);
        for item in self.as_slice() {
            let (field, rest) = out.split_at_mut(T::FEATURE_SIZE);
            item.write_feature_encoding(field);
            out = rest;
        }
    }
}
