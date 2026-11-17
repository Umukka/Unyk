//! Contiguous vectors with inline storage and automatic heap spill.
use crate::collections::{ReserveError, raw_vec::RawVec};
use core::{
    fmt,
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
    ptr, slice,
};

/// A zero-based vector that stores up to `N` elements inline before spilling.
/// Clearing or removing elements retains the current storage. `shrink_to_fit`
/// moves the elements back inline when they fit.
pub struct SmallVec<T, const N: usize> {
    inner: Inner<T, N>,
    length: usize,
}
enum Inner<T, const N: usize> {
    Inline([MaybeUninit<T>; N]),
    Heap(RawVec<T>),
}
impl<T, const N: usize> SmallVec<T, N> {
    /// Creates an empty inline vector without allocating.
    pub const fn new() -> Self {
        Self {
            inner: Inner::Inline([const { MaybeUninit::uninit() }; N]),
            length: 0,
        }
    }
    /// Creates an empty vector with at least the requested capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut out = Self::new();
        out.reserve_exact(capacity);
        out
    }
    /// Constructs elements in zero-based index order.
    pub fn from_fn(length: usize, mut f: impl FnMut(usize) -> T) -> Self {
        let mut out = Self::with_capacity(length);
        for i in 0..length {
            out.push(f(i));
        }
        out
    }
    /// Number of initialized elements.
    pub const fn len(&self) -> usize {
        self.length
    }
    /// Whether the vector has no elements.
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }
    /// Number of elements that fit without growing storage.
    pub fn capacity(&self) -> usize {
        match &self.inner {
            Inner::Inline(_) => N,
            Inner::Heap(raw) => raw.capacity(),
        }
    }
    /// Whether storage has spilled to the heap.
    pub fn is_spilled(&self) -> bool {
        matches!(self.inner, Inner::Heap(_))
    }
    /// Pointer to the first slot. Growth and movement of inline vectors may invalidate it.
    pub fn as_ptr(&self) -> *const T {
        match &self.inner {
            Inner::Inline(values) => values.as_ptr().cast(),
            Inner::Heap(raw) => raw.as_ptr(),
        }
    }
    /// Mutable pointer to the first slot; unused capacity is uninitialized.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        match &mut self.inner {
            Inner::Inline(values) => values.as_mut_ptr().cast(),
            Inner::Heap(raw) => raw.as_ptr(),
        }
    }
    /// Returns the initialized prefix as a slice.
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: precisely length elements are initialized and borrowed through self.
        unsafe { slice::from_raw_parts(self.as_ptr(), self.length) }
    }
    /// Returns the initialized prefix as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: the exclusive borrow covers precisely the initialized prefix.
        unsafe { slice::from_raw_parts_mut(self.as_mut_ptr(), self.length) }
    }
    /// Reserves space for additional elements, using geometric heap growth.
    pub fn reserve(&mut self, additional: usize) {
        self.try_reserve(additional)
            .unwrap_or_else(|error| error.abort());
    }
    /// Reserves additional space without deliberately overallocating.
    pub fn reserve_exact(&mut self, additional: usize) {
        self.try_reserve_exact(additional)
            .unwrap_or_else(|error| error.abort());
    }
    /// Fallible reservation; failure leaves the vector unchanged.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), ReserveError> {
        self.reserve_inner(additional, false)
    }
    /// Fallible exact reservation; failure leaves the vector unchanged.
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), ReserveError> {
        self.reserve_inner(additional, true)
    }
    fn reserve_inner(&mut self, additional: usize, exact: bool) -> Result<(), ReserveError> {
        let required = self
            .length
            .checked_add(additional)
            .ok_or(ReserveError::CapacityOverflow)?;
        if required <= self.capacity() {
            return Ok(());
        }
        if let Inner::Heap(raw) = &mut self.inner {
            return raw.try_reserve(self.length, additional, exact);
        }
        let mut raw = RawVec::new();
        raw.try_reserve(self.length, additional, exact)?;
        // SAFETY: the fresh allocation is disjoint, fits length initialized values,
        // and ownership transfers to the heap without dropping the old inline bytes.
        unsafe { ptr::copy_nonoverlapping(self.as_ptr(), raw.as_ptr(), self.length) };
        self.inner = Inner::Heap(raw);
        Ok(())
    }
    /// Appends a value, spilling or growing if needed.
    pub fn push(&mut self, value: T) {
        self.reserve(1);
        // SAFETY: the next slot is allocated and uninitialized.
        unsafe { self.as_mut_ptr().add(self.length).write(value) };
        self.length += 1;
    }
    /// Removes the last element.
    pub fn pop(&mut self) -> Option<T> {
        if self.length == 0 {
            return None;
        }
        self.length -= 1;
        // SAFETY: the removed slot was initialized and is no longer owned by self.
        Some(unsafe { self.as_ptr().add(self.length).read() })
    }
    /// Inserts before a zero-based index, or at len to append. Panics out of bounds.
    pub fn insert(&mut self, index: usize, value: T) {
        assert!(
            index <= self.length,
            "SmallVec insertion index out of bounds"
        );
        self.reserve(1);
        // SAFETY: the overlapping shift stays within capacity; the insertion slot is overwritten.
        unsafe {
            let base = self.as_mut_ptr();
            ptr::copy(base.add(index), base.add(index + 1), self.length - index);
            base.add(index).write(value);
        }
        self.length += 1;
    }
    /// Removes a zero-based element, shifting later elements left. Panics out of bounds.
    pub fn remove(&mut self, index: usize) -> T {
        assert!(index < self.length, "SmallVec removal index out of bounds");
        // SAFETY: index is initialized; the shift transfers ownership of later values.
        unsafe {
            let base = self.as_mut_ptr();
            let value = base.add(index).read();
            ptr::copy(
                base.add(index + 1),
                base.add(index),
                self.length - index - 1,
            );
            self.length -= 1;
            value
        }
    }
    /// Removes a zero-based element by replacing it with the last element.
    pub fn swap_remove(&mut self, index: usize) -> T {
        assert!(index < self.length, "SmallVec removal index out of bounds");
        // SAFETY: both slots are initialized; copying the last element transfers its ownership.
        unsafe {
            let base = self.as_mut_ptr();
            let value = base.add(index).read();
            self.length -= 1;
            ptr::copy(base.add(self.length), base.add(index), 1);
            value
        }
    }
    /// Drops elements beyond new_len while retaining capacity.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.length {
            return;
        }
        let old_len = self.length;
        self.length = new_len;
        // SAFETY: removed elements form an initialized slice. Slice drop glue handles
        // remaining elements even if one destructor panics; length already excludes them.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.as_mut_ptr().add(new_len),
                old_len - new_len,
            ))
        };
    }
    /// Drops all elements while retaining capacity.
    pub fn clear(&mut self) {
        self.truncate(0);
    }
    /// Grows using a callback, or truncates if shorter.
    pub fn resize_with(&mut self, new_len: usize, mut f: impl FnMut() -> T) {
        if new_len > self.length {
            self.reserve(new_len - self.length);
            while self.length < new_len {
                self.push(f());
            }
        } else {
            self.truncate(new_len);
        }
    }
    /// Grows by cloning value, or truncates if shorter.
    pub fn resize(&mut self, new_len: usize, value: T)
    where
        T: Clone,
    {
        self.resize_with(new_len, || value.clone());
    }
    /// Clones and appends a slice.
    pub fn extend_from_slice(&mut self, values: &[T])
    where
        T: Clone,
    {
        self.reserve(values.len());
        for value in values {
            self.push(value.clone());
        }
    }
    /// Moves all elements out of other and appends them, retaining other's capacity.
    pub fn append<const M: usize>(&mut self, other: &mut SmallVec<T, M>) {
        self.reserve(other.length);
        // SAFETY: separate vectors own disjoint storage. Ownership transfers without callbacks.
        unsafe {
            ptr::copy_nonoverlapping(
                other.as_ptr(),
                self.as_mut_ptr().add(self.length),
                other.length,
            )
        };
        self.length += other.length;
        other.length = 0;
    }
    /// Splits at a zero-based boundary, retaining the first at elements.
    pub fn split_off(&mut self, at: usize) -> Self {
        assert!(at <= self.length, "SmallVec split index out of bounds");
        let mut out = Self::with_capacity(self.length - at);
        // SAFETY: the tail is initialized, and the destination is disjoint and large enough.
        unsafe {
            ptr::copy_nonoverlapping(self.as_ptr().add(at), out.as_mut_ptr(), self.length - at)
        };
        out.length = self.length - at;
        self.length = at;
        out
    }
    /// Shrinks heap capacity or moves back inline if all values fit there.
    pub fn shrink_to_fit(&mut self) {
        self.shrink_to(self.length);
    }
    /// Shrinks while keeping at least min_capacity slots and room for all values.
    pub fn shrink_to(&mut self, min_capacity: usize) {
        let required = self.length.max(min_capacity);
        if required >= self.capacity() {
            return;
        }
        if required <= N {
            let mut inline = [const { MaybeUninit::uninit() }; N];
            // SAFETY: the new inline storage is disjoint and large enough. Replacing
            // the old RawVec only frees its allocation, without dropping moved values.
            unsafe {
                ptr::copy_nonoverlapping(self.as_ptr(), inline.as_mut_ptr().cast(), self.length)
            };
            self.inner = Inner::Inline(inline);
        } else if let Inner::Heap(raw) = &mut self.inner {
            raw.shrink_to(required);
        }
    }
    /// Keeps elements accepted by the predicate, preserving their order.
    pub fn retain(&mut self, mut f: impl FnMut(&T) -> bool) {
        self.retain_mut(|value| f(value));
    }
    /// Keeps elements accepted by a mutable predicate, preserving order.
    /// If the predicate panics, unvisited elements remain in the vector.
    pub fn retain_mut(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        let original = self.length;
        self.length = 0;
        let mut guard = Backshift {
            vec: self,
            original,
            processed: 0,
            deleted: 0,
        };
        while guard.processed < original {
            let base = guard.vec.as_mut_ptr();
            // SAFETY: the current slot is initialized and hasn't yet been moved or dropped.
            let keep = f(unsafe { &mut *base.add(guard.processed) });
            let current = guard.processed;
            guard.processed += 1;
            if keep {
                if guard.deleted != 0 {
                    // SAFETY: the destination was vacated; ownership moves out of current.
                    unsafe { ptr::copy(base.add(current), base.add(current - guard.deleted), 1) };
                }
            } else {
                guard.deleted += 1;
                // SAFETY: bookkeeping excludes this slot before invoking its destructor.
                unsafe { ptr::drop_in_place(base.add(current)) };
            }
        }
    }
    /// Removes consecutive equal elements, keeping the first of each run.
    pub fn dedup(&mut self)
    where
        T: PartialEq,
    {
        self.dedup_by(|a, b| a == b);
    }
    /// Removes consecutive elements with equal keys.
    pub fn dedup_by_key<K: PartialEq>(&mut self, mut key: impl FnMut(&mut T) -> K) {
        self.dedup_by(|a, b| key(a) == key(b));
    }
    /// Removes consecutive matches. The first argument is the later element.
    pub fn dedup_by(&mut self, mut same: impl FnMut(&mut T, &mut T) -> bool) {
        if self.length < 2 {
            return;
        }
        let original = self.length;
        self.length = 0;
        let mut guard = Backshift {
            vec: self,
            original,
            processed: 1,
            deleted: 0,
        };
        while guard.processed < original {
            let base = guard.vec.as_mut_ptr();
            let current = guard.processed;
            let previous = current - guard.deleted - 1;
            // SAFETY: these are distinct initialized slots: the current source
            // and the last retained destination. No references survive the callback.
            let duplicate = unsafe { same(&mut *base.add(current), &mut *base.add(previous)) };
            guard.processed += 1;
            if duplicate {
                guard.deleted += 1;
                // SAFETY: this slot is excluded from guard ownership before dropping.
                unsafe { ptr::drop_in_place(base.add(current)) };
            } else if guard.deleted != 0 {
                // SAFETY: the earlier destination was vacated; move ownership there.
                unsafe { ptr::copy(base.add(current), base.add(current - guard.deleted), 1) };
            }
        }
    }
    /// Removes a zero-based range and yields its elements from either end.
    /// Removal and compaction happen immediately. Removed values use separate
    /// inline or heap storage, which is released when the iterator is dropped.
    pub fn drain(&mut self, range: impl core::ops::RangeBounds<usize>) -> SmallVecDrain<'_, T, N> {
        let range = super::vector_range(range, 0, self.length);
        let count = range.end - range.start;
        let mut removed = Self::with_capacity(count);
        // SAFETY: the removed range is initialized and destination storage is disjoint.
        // Compaction transfers the tail left; no user code runs during these moves.
        unsafe {
            let base = self.as_mut_ptr();
            ptr::copy_nonoverlapping(base.add(range.start), removed.as_mut_ptr(), count);
            removed.length = count;
            ptr::copy(
                base.add(range.end),
                base.add(range.start),
                self.length - range.end,
            );
        }
        self.length -= count;
        SmallVecDrain {
            inner: removed.into_iter(),
            _borrow: core::marker::PhantomData,
        }
    }
    /// Borrows distinct zero-based indices, failing for duplicates or invalid indices.
    pub fn get_many_mut<const K: usize>(&mut self, indices: [usize; K]) -> Option<[&mut T; K]> {
        if indices
            .iter()
            .enumerate()
            .any(|(i, &index)| index >= self.length || indices[..i].contains(&index))
        {
            return None;
        }
        // SAFETY: indices were checked for bounds and pairwise distinctness.
        Some(unsafe { self.get_many_mut_unchecked(indices) })
    }
    /// Borrows distinct zero-based indices, panicking for invalid requests.
    pub fn get_many_mut_strict<const K: usize>(&mut self, indices: [usize; K]) -> [&mut T; K] {
        self.get_many_mut(indices)
            .expect("SmallVec indices must be valid and distinct")
    }
    /// Borrows distinct zero-based indices without validating them.
    ///
    /// # Safety
    /// Every index must be less than len and all indices must be distinct.
    pub unsafe fn get_many_mut_unchecked<const K: usize>(
        &mut self,
        indices: [usize; K],
    ) -> [&mut T; K] {
        let base = self.as_mut_ptr();
        // SAFETY: the caller guarantees each reference selects a distinct initialized element.
        core::array::from_fn(|i| unsafe { &mut *base.add(indices[i]) })
    }
}
impl<T, const N: usize> Default for SmallVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T, const N: usize> Deref for SmallVec<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}
impl<T, const N: usize> DerefMut for SmallVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}
impl<T, const N: usize> Drop for SmallVec<T, N> {
    fn drop(&mut self) {
        self.clear();
    }
}
impl<T: Clone, const N: usize> Clone for SmallVec<T, N> {
    fn clone(&self) -> Self {
        self.iter().cloned().collect()
    }
}
impl<T: fmt::Debug, const N: usize> fmt::Debug for SmallVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}
impl<T: PartialEq, const N: usize, const M: usize> PartialEq<SmallVec<T, M>> for SmallVec<T, N> {
    fn eq(&self, other: &SmallVec<T, M>) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl<T: Eq, const N: usize> Eq for SmallVec<T, N> {}
impl<T, const N: usize> Extend<T> for SmallVec<T, N> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for value in iter {
            self.push(value);
        }
    }
}
impl<T, const N: usize> FromIterator<T> for SmallVec<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut out = Self::new();
        out.extend(iter);
        out
    }
}
impl<T, const N: usize, const M: usize> From<[T; M]> for SmallVec<T, N> {
    fn from(values: [T; M]) -> Self {
        values.into_iter().collect()
    }
}
impl<'a, T, const N: usize> IntoIterator for &'a SmallVec<T, N> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a, T, const N: usize> IntoIterator for &'a mut SmallVec<T, N> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}
/// Owning iterator over a SmallVec, retaining its inline storage when possible.
pub struct SmallVecIntoIter<T, const N: usize> {
    vec: SmallVec<T, N>,
    front: usize,
}
impl<T, const N: usize> Iterator for SmallVecIntoIter<T, N> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        if self.front == self.vec.length {
            return None;
        }
        let index = self.front;
        self.front += 1;
        // SAFETY: index belongs to the unconsumed initialized range.
        Some(unsafe { self.vec.as_ptr().add(index).read() })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.vec.length - self.front;
        (len, Some(len))
    }
}
impl<T, const N: usize> DoubleEndedIterator for SmallVecIntoIter<T, N> {
    fn next_back(&mut self) -> Option<T> {
        if self.front == self.vec.length {
            None
        } else {
            self.vec.pop()
        }
    }
}
impl<T, const N: usize> ExactSizeIterator for SmallVecIntoIter<T, N> {}
impl<T, const N: usize> core::iter::FusedIterator for SmallVecIntoIter<T, N> {}
impl<T, const N: usize> Drop for SmallVecIntoIter<T, N> {
    fn drop(&mut self) {
        let remaining = self.vec.length - self.front;
        self.vec.length = 0;
        // SAFETY: only front..old_length still belongs to the iterator. Length is
        // cleared first so the vector frees storage without dropping consumed slots.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.vec.as_mut_ptr().add(self.front),
                remaining,
            ))
        };
    }
}
impl<T, const N: usize> IntoIterator for SmallVec<T, N> {
    type Item = T;
    type IntoIter = SmallVecIntoIter<T, N>;
    fn into_iter(self) -> Self::IntoIter {
        SmallVecIntoIter {
            vec: self,
            front: 0,
        }
    }
}

/// An owning iterator over a removed range, retaining an exclusive vector borrow.
pub struct SmallVecDrain<'a, T, const N: usize> {
    inner: SmallVecIntoIter<T, N>,
    _borrow: core::marker::PhantomData<&'a mut SmallVec<T, N>>,
}
impl<T, const N: usize> Iterator for SmallVecDrain<'_, T, N> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        self.inner.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}
impl<T, const N: usize> DoubleEndedIterator for SmallVecDrain<'_, T, N> {
    fn next_back(&mut self) -> Option<T> {
        self.inner.next_back()
    }
}
impl<T, const N: usize> ExactSizeIterator for SmallVecDrain<'_, T, N> {}
impl<T, const N: usize> core::iter::FusedIterator for SmallVecDrain<'_, T, N> {}

struct Backshift<'a, T, const N: usize> {
    vec: &'a mut SmallVec<T, N>,
    original: usize,
    processed: usize,
    deleted: usize,
}
impl<T, const N: usize> Drop for Backshift<'_, T, N> {
    fn drop(&mut self) {
        // SAFETY: processed slots have either moved or been destroyed. The
        // unvisited tail stays initialized and shifts into the vacated gap.
        unsafe {
            let base = self.vec.as_mut_ptr();
            ptr::copy(
                base.add(self.processed),
                base.add(self.processed - self.deleted),
                self.original - self.processed,
            );
        }
        self.vec.length = self.original - self.deleted;
    }
}

#[cfg(feature = "serde")]
impl<T, const N: usize> serde::Serialize for SmallVec<T, N>
where
    T: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}
#[cfg(feature = "serde")]
impl<'de, T, const N: usize> serde::Deserialize<'de> for SmallVec<T, N>
where
    T: serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<T, const N: usize>(core::marker::PhantomData<T>);
        impl<'de, T, const N: usize> serde::de::Visitor<'de> for Visitor<T, N>
        where
            T: serde::Deserialize<'de>,
        {
            type Value = SmallVec<T, N>;
            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str("a sequence of vector elements")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = SmallVec::new();
                while let Some(value) = seq.next_element()? {
                    out.push(value);
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(Visitor::<T, N>(core::marker::PhantomData))
    }
}
