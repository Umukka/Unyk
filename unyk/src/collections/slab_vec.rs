//! One-based vectors backed by nonrelocating geometric slabs.
use crate::collections::SlabArray;
use core::{
    fmt,
    mem::MaybeUninit,
    ops::{Index, IndexMut},
    ptr, slice,
};

/// A one-based vector whose existing elements stay at the same address on growth.
/// Insertion, removal, swaps, and other reordering operations may move values.
/// Slab slices expose only initialized elements; the final slice may be partial.
pub struct SlabVec<T> {
    array: SlabArray<MaybeUninit<T>>,
    length: usize,
}
impl<T> SlabVec<T> {
    /// Creates an empty vector without allocating.
    pub fn new() -> Self {
        Self {
            array: SlabArray::new(),
            length: 0,
        }
    }
    /// Creates an empty vector with at least cap slots, rounding up to complete slabs.
    pub fn with_capacity(cap: usize) -> Self {
        let mut out = Self::new();
        out.reserve(cap);
        out
    }
    /// Constructs values in ascending one-based index order, from 1 through length.
    pub fn from_fn(length: usize, mut f: impl FnMut(usize) -> T) -> Self {
        let mut out = Self::with_capacity(length);
        for i in 1..=length {
            out.push(f(i));
        }
        out
    }
    /// Number of initialized elements.
    pub const fn len(&self) -> usize {
        self.length
    }
    /// Whether no elements are initialized.
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }
    /// Number of allocated slots across all slabs.
    pub fn capacity(&self) -> usize {
        self.array.len()
    }
    /// Number of allocated slabs, including any wholly spare slabs.
    pub fn slab_count(&self) -> u8 {
        self.array.slab_count()
    }
    /// Reserves additional elements without moving existing values.
    /// Panics on capacity overflow. Allocation failure uses the global allocation handler.
    pub fn reserve(&mut self, additional: usize) {
        let required = self
            .length
            .checked_add(additional)
            .expect("slab capacity overflows usize");
        // SlabArray::len requires its power-of-two intermediate to fit usize.
        assert!(required <= usize::MAX / 2, "slab capacity overflows usize");
        while self.array.len() < required {
            self.array.grow_with(|_| MaybeUninit::uninit());
        }
    }
    /// Reserves additional elements; geometric slab boundaries determine capacity.
    pub fn reserve_exact(&mut self, additional: usize) {
        self.reserve(additional);
    }
    /// Releases wholly spare trailing slabs without moving live values.
    pub fn shrink_to_fit(&mut self) {
        self.shrink_to(self.length);
    }
    /// Releases trailing slabs while retaining min_capacity slots where possible.
    pub fn shrink_to(&mut self, min_capacity: usize) {
        let required = self.length.max(min_capacity);
        if required >= self.capacity() {
            return;
        }
        let count = (usize::BITS - required.leading_zeros()) as u8;
        self.array.truncate_slabs(count);
    }
    /// Returns a one-based element, or None outside 1..=len.
    pub fn get(&self, index: usize) -> Option<&T> {
        if index == 0 || index > self.length {
            return None;
        }
        // SAFETY: the index lies in the initialized prefix.
        Some(unsafe { self.get_unchecked(index) })
    }
    /// Returns a mutable one-based element, or None outside 1..=len.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index == 0 || index > self.length {
            return None;
        }
        // SAFETY: the index lies in the exclusively borrowed initialized prefix.
        Some(unsafe { self.get_unchecked_mut(index) })
    }
    /// Returns a one-based element, panicking out of bounds.
    pub fn get_strict(&self, index: usize) -> &T {
        self.get(index).expect("SlabVec index out of bounds")
    }
    /// Returns a mutable one-based element, panicking out of bounds.
    pub fn get_mut_strict(&mut self, index: usize) -> &mut T {
        self.get_mut(index).expect("SlabVec index out of bounds")
    }
    /// Returns an element without bounds checks.
    ///
    /// # Safety
    /// index must lie in 1..=len.
    pub unsafe fn get_unchecked(&self, index: usize) -> &T {
        // SAFETY: the caller guarantees an initialized slot.
        unsafe { self.array.get_unchecked(index).assume_init_ref() }
    }
    /// Returns a mutable element without bounds checks.
    ///
    /// # Safety
    /// index must lie in 1..=len.
    pub unsafe fn get_unchecked_mut(&mut self, index: usize) -> &mut T {
        // SAFETY: the caller guarantees an initialized slot, borrowed exclusively.
        unsafe { self.array.get_mut_unchecked(index).assume_init_mut() }
    }
    /// Returns the first element.
    pub fn first(&self) -> Option<&T> {
        self.get(1)
    }
    /// Returns the first mutable element.
    pub fn first_mut(&mut self) -> Option<&mut T> {
        self.get_mut(1)
    }
    /// Returns the last element.
    pub fn last(&self) -> Option<&T> {
        self.get(self.length)
    }
    /// Returns the last mutable element.
    pub fn last_mut(&mut self) -> Option<&mut T> {
        self.get_mut(self.length)
    }
    /// Iterates over initialized slab slices, in slab order, omitting spare slabs.
    pub fn slabs(&self) -> impl Iterator<Item = &[T]> {
        self.array.slabs().scan(self.length, |remaining, slab| {
            if *remaining == 0 {
                return None;
            }
            let len = (*remaining).min(slab.len());
            *remaining -= len;
            // SAFETY: only the initialized prefix of this slab is exposed.
            Some(unsafe { slice::from_raw_parts(slab.as_ptr().cast(), len) })
        })
    }
    /// Iterates over disjoint initialized mutable slab slices.
    pub fn slabs_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        self.array.slabs_mut().scan(self.length, |remaining, slab| {
            if *remaining == 0 {
                return None;
            }
            let len = (*remaining).min(slab.len());
            *remaining -= len;
            // SAFETY: slab allocations are disjoint and each prefix is initialized.
            Some(unsafe { slice::from_raw_parts_mut(slab.as_mut_ptr().cast(), len) })
        })
    }
    /// Returns the initialized portion of a zero-based allocated slab.
    /// Wholly spare slabs are empty slices; nonexistent slabs return None.
    pub fn get_slab(&self, index: u8) -> Option<&[T]> {
        let slab = self.array.get_slab(index)?;
        let start = SlabArray::<MaybeUninit<T>>::slab_len(index) - 1;
        let len = self.length.saturating_sub(start).min(slab.len());
        // SAFETY: length selects only this slab's initialized prefix.
        Some(unsafe { slice::from_raw_parts(slab.as_ptr().cast(), len) })
    }
    /// Returns a mutable initialized portion of a zero-based allocated slab.
    pub fn get_slab_mut(&mut self, index: u8) -> Option<&mut [T]> {
        let slab = self.array.get_slab_mut(index)?;
        let start = SlabArray::<MaybeUninit<T>>::slab_len(index) - 1;
        let len = self.length.saturating_sub(start).min(slab.len());
        // SAFETY: self exclusively borrows the initialized prefix.
        Some(unsafe { slice::from_raw_parts_mut(slab.as_mut_ptr().cast(), len) })
    }
    /// Iterates over elements in one-based index order.
    pub fn iter(&self) -> SlabVecIter<'_, T> {
        SlabVecIter {
            vec: self,
            front: 1,
            back: self.length + 1,
        }
    }
    /// Iterates over disjoint mutable elements in one-based index order.
    pub fn iter_mut(&mut self) -> SlabVecIterMut<'_, T> {
        let length = self.length;
        let count = (usize::BITS - length.leading_zeros()) as usize;
        SlabVecIterMut {
            slabs: self.array.slabs_mut().take(count),
            front: [].iter_mut(),
            back: [].iter_mut(),
            remaining: length,
            back_limit: if count == 0 {
                0
            } else {
                length + 1 - (1usize << (count - 1))
            },
        }
    }
    /// Appends a value, preserving existing element addresses.
    pub fn push(&mut self, value: T) {
        self.reserve(1);
        self.array.get_mut_strict(self.length + 1).write(value);
        self.length += 1;
    }
    /// Removes the last element without releasing storage.
    pub fn pop(&mut self) -> Option<T> {
        if self.length == 0 {
            return None;
        }
        let index = self.length;
        self.length -= 1;
        // SAFETY: index was initialized and is removed from ownership before reading.
        Some(unsafe { self.array.get_mut_unchecked(index).assume_init_read() })
    }
    /// Inserts before a one-based index; len + 1 appends. Later values move right.
    pub fn insert(&mut self, index: usize, value: T) {
        assert!(
            index > 0 && index - 1 <= self.length,
            "SlabVec insertion index out of bounds"
        );
        self.reserve(1);
        for source in (index..=self.length).rev() {
            // SAFETY: source is initialized; backward traversal leaves the destination vacant.
            let value = unsafe { self.array.get_mut_unchecked(source).assume_init_read() };
            self.array.get_mut_strict(source + 1).write(value);
        }
        self.array.get_mut_strict(index).write(value);
        self.length += 1;
    }
    /// Removes a one-based element and shifts later values left.
    pub fn remove(&mut self, index: usize) -> T {
        assert!(
            index > 0 && index <= self.length,
            "SlabVec removal index out of bounds"
        );
        // SAFETY: index is initialized; subsequent moves fill the resulting vacancy.
        let value = unsafe { self.array.get_mut_unchecked(index).assume_init_read() };
        for source in index + 1..=self.length {
            // SAFETY: source is initialized and has not previously been moved.
            let next = unsafe { self.array.get_mut_unchecked(source).assume_init_read() };
            self.array.get_mut_strict(source - 1).write(next);
        }
        self.length -= 1;
        value
    }
    /// Removes a one-based element, replacing it with the last element.
    pub fn swap_remove(&mut self, index: usize) -> T {
        assert!(
            index > 0 && index <= self.length,
            "SlabVec removal index out of bounds"
        );
        let last = self.pop().unwrap();
        if index == self.length + 1 {
            return last;
        }
        // SAFETY: index is still initialized; replace transfers ownership of both values.
        core::mem::replace(unsafe { self.get_unchecked_mut(index) }, last)
    }
    /// Swaps two valid one-based elements; panics out of bounds.
    pub fn swap(&mut self, a: usize, b: usize) {
        assert!(
            a > 0 && a <= self.length && b > 0 && b <= self.length,
            "SlabVec swap index out of bounds"
        );
        if a != b {
            let [a, b] = self.get_many_mut_strict([a, b]);
            core::mem::swap(a, b);
        }
    }
    /// Drops elements beyond new_len, retaining allocated slabs.
    /// Every removed element is dropped even if a destructor panics.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.length {
            return;
        }
        let old_len = self.length;
        self.length = new_len;
        // A guard resumes the remaining slab drops if destruction unwinds.
        struct DropTail<T, I: Iterator<Item = *mut [T]>>(I);
        impl<T, I: Iterator<Item = *mut [T]>> Drop for DropTail<T, I> {
            fn drop(&mut self) {
                for values in self.0.by_ref() {
                    // SAFETY: the iterator yields each removed initialized range once.
                    unsafe { ptr::drop_in_place(values) };
                }
            }
        }
        let mut offset = 0usize;
        let ranges = self.array.slabs_mut().filter_map(|slab| {
            let start = new_len.saturating_sub(offset).min(slab.len());
            let end = old_len.saturating_sub(offset).min(slab.len());
            offset += slab.len();
            if start >= end {
                return None;
            }
            Some(ptr::slice_from_raw_parts_mut(
                slab[start..end].as_mut_ptr().cast::<T>(),
                end - start,
            ))
        });
        let mut guard = DropTail(ranges);
        for values in guard.0.by_ref() {
            // SAFETY: each range was initialized and is excluded from length.
            unsafe { ptr::drop_in_place(values) };
        }
    }
    /// Drops all elements while retaining allocated slabs.
    pub fn clear(&mut self) {
        self.truncate(0);
    }
    /// Grows by invoking f or truncates if shorter.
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
    /// Grows by cloning value or truncates if shorter.
    pub fn resize(&mut self, new_len: usize, value: T)
    where
        T: Clone,
    {
        self.resize_with(new_len, || value.clone());
    }
    /// Clones a slice and appends its elements.
    pub fn extend_from_slice(&mut self, values: &[T])
    where
        T: Clone,
    {
        self.reserve(values.len());
        for value in values {
            self.push(value.clone());
        }
    }
    /// Moves every element from other into self, retaining other's capacity.
    pub fn append(&mut self, other: &mut Self) {
        self.reserve(other.length);
        let length = other.length;
        other.length = 0;
        for index in 1..=length {
            // SAFETY: original initialized slots transfer their ownership exactly once.
            let value = unsafe { other.array.get_mut_unchecked(index).assume_init_read() };
            self.push(value);
        }
    }
    /// Splits before the one-based index at; len + 1 returns an empty vector.
    pub fn split_off(&mut self, at: usize) -> Self {
        assert!(
            at > 0 && at - 1 <= self.length,
            "SlabVec split index out of bounds"
        );
        let mut out = Self::with_capacity(self.length - (at - 1));
        let old_len = self.length;
        self.length = at - 1;
        for index in at..=old_len {
            // SAFETY: this tail was initialized and now transfers to out.
            out.push(unsafe { self.array.get_mut_unchecked(index).assume_init_read() });
        }
        out
    }
    /// Keeps elements accepted by a mutable predicate, preserving order.
    /// If the predicate panics, unvisited values remain in the vector.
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
            let current = guard.processed + 1;
            // SAFETY: current is in the original initialized prefix and remains unvisited.
            let keep = f(unsafe { guard.vec.array.get_mut_unchecked(current).assume_init_mut() });
            guard.processed += 1;
            if keep {
                if guard.deleted != 0 {
                    // SAFETY: ownership transfers from current to a previously vacated slot.
                    let value = unsafe {
                        guard
                            .vec
                            .array
                            .get_mut_unchecked(current)
                            .assume_init_read()
                    };
                    guard
                        .vec
                        .array
                        .get_mut_strict(current - guard.deleted)
                        .write(value);
                }
            } else {
                guard.deleted += 1;
                // SAFETY: bookkeeping excludes the value before its destructor can panic.
                unsafe {
                    guard
                        .vec
                        .array
                        .get_mut_unchecked(current)
                        .assume_init_drop()
                };
            }
        }
    }
    /// Keeps elements accepted by the predicate, preserving their order.
    pub fn retain(&mut self, mut f: impl FnMut(&T) -> bool) {
        self.retain_mut(|value| f(value));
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
            let current = guard.processed + 1;
            let previous = current - guard.deleted - 1;
            // These indices select the current source and last retained destination;
            // intermediate slots can be vacant, but these two are initialized.
            let duplicate = {
                let (a, a_offset) = SlabArray::<MaybeUninit<T>>::decode_index(current);
                let (b, b_offset) = SlabArray::<MaybeUninit<T>>::decode_index(previous);
                if a == b {
                    let slab = guard.vec.array.get_slab_mut_strict(a);
                    let base = slab.as_mut_ptr();
                    // SAFETY: distinct indices into the same initialized slab prefix.
                    unsafe {
                        same(
                            (&mut *base.add(a_offset)).assume_init_mut(),
                            (&mut *base.add(b_offset)).assume_init_mut(),
                        )
                    }
                } else {
                    // Borrow each allocation once through the disjoint slab iterator.
                    let mut slabs = guard.vec.array.slabs_mut();
                    let previous_slab = slabs.nth(b as usize).unwrap();
                    let current_slab = slabs.nth((a - b - 1) as usize).unwrap();
                    // SAFETY: these are distinct initialized slots in distinct slabs.
                    unsafe {
                        same(
                            current_slab[a_offset].assume_init_mut(),
                            previous_slab[b_offset].assume_init_mut(),
                        )
                    }
                }
            };
            guard.processed += 1;
            if duplicate {
                guard.deleted += 1;
                // SAFETY: bookkeeping excludes the current slot before dropping it.
                unsafe {
                    guard
                        .vec
                        .array
                        .get_mut_unchecked(current)
                        .assume_init_drop()
                };
            } else if guard.deleted != 0 {
                // SAFETY: transfer ownership into a previously vacated destination.
                let value = unsafe {
                    guard
                        .vec
                        .array
                        .get_mut_unchecked(current)
                        .assume_init_read()
                };
                guard
                    .vec
                    .array
                    .get_mut_strict(current - guard.deleted)
                    .write(value);
            }
        }
    }
    /// Reverses element order; values may move between slabs.
    pub fn reverse(&mut self) {
        for index in 1..=self.length / 2 {
            self.swap(index, self.length + 1 - index);
        }
    }
    /// Sorts stably using temporary index storage; values may move between slabs.
    pub fn sort(&mut self)
    where
        T: Ord,
    {
        self.sort_by(T::cmp);
    }
    /// Sorts stably by key using temporary index storage.
    pub fn sort_by_key<K: Ord>(&mut self, mut key: impl FnMut(&T) -> K) {
        self.sort_by(|a, b| key(a).cmp(&key(b)));
    }
    /// Sorts stably by comparator using temporary index storage.
    /// Comparator panics leave the elements in their original order.
    pub fn sort_by(&mut self, mut compare: impl FnMut(&T, &T) -> core::cmp::Ordering) {
        let mut order: alloc::vec::Vec<usize> = (0..self.length).collect();
        order.sort_by(|&a, &b| compare(&self[a + 1], &self[b + 1]));
        let mut destination = alloc::vec![0; self.length];
        for (target, original) in order.into_iter().enumerate() {
            destination[original] = target;
        }
        for index in 0..self.length {
            while destination[index] != index {
                let target = destination[index];
                self.swap(index + 1, target + 1);
                destination.swap(index, target);
            }
        }
    }
    /// Removes a one-based range and yields its values from either end.
    /// An unbounded range removes everything. Removal and compaction happen
    /// immediately, with removed values stored in a separate slab vector.
    pub fn drain(&mut self, range: impl core::ops::RangeBounds<usize>) -> SlabVecDrain<'_, T> {
        let range = super::vector_range(range, 1, self.length + 1);
        let count = range.end - range.start;
        let mut removed = Self::with_capacity(count);
        for index in range.clone() {
            // SAFETY: the removed range is initialized; its values transfer once.
            removed.push(unsafe { self.array.get_mut_unchecked(index).assume_init_read() });
        }
        if count != 0 {
            for index in range.end..=self.length {
                // SAFETY: forward traversal transfers the tail into the vacant range.
                let value = unsafe { self.array.get_mut_unchecked(index).assume_init_read() };
                self.array.get_mut_strict(index - count).write(value);
            }
        }
        self.length -= count;
        SlabVecDrain {
            inner: removed.into_iter(),
            _borrow: core::marker::PhantomData,
        }
    }
    /// Borrows distinct one-based indices, failing for duplicates or invalid indices.
    pub fn get_many_mut<const K: usize>(&mut self, indices: [usize; K]) -> Option<[&mut T; K]> {
        if indices
            .iter()
            .enumerate()
            .any(|(i, &index)| index == 0 || index > self.length || indices[..i].contains(&index))
        {
            return None;
        }
        // SAFETY: bounds and pairwise distinctness were checked.
        Some(unsafe { self.get_many_mut_unchecked(indices) })
    }
    /// Borrows distinct one-based indices, panicking for invalid requests.
    pub fn get_many_mut_strict<const K: usize>(&mut self, indices: [usize; K]) -> [&mut T; K] {
        self.get_many_mut(indices)
            .expect("SlabVec indices must be valid and distinct")
    }
    /// Borrows distinct one-based indices without validation.
    ///
    /// # Safety
    /// All indices must lie in 1..=len and be pairwise distinct.
    pub unsafe fn get_many_mut_unchecked<const K: usize>(
        &mut self,
        indices: [usize; K],
    ) -> [&mut T; K] {
        let mut pointers = [ptr::null_mut(); K];
        let mut offset = 0;
        // Each slab is borrowed only once, and references are created only after
        // all raw pointers have been derived from disjoint mutable slab borrows.
        for slab in self.slabs_mut() {
            let base = slab.as_mut_ptr();
            for (i, &index) in indices.iter().enumerate() {
                if index > offset && index - offset <= slab.len() {
                    // SAFETY: the index selects an initialized slot in this slab.
                    pointers[i] = unsafe { base.add(index - offset - 1) };
                }
            }
            offset += slab.len();
        }
        // SAFETY: the caller guarantees every pointer was set and refers to a distinct element.
        core::array::from_fn(|i| unsafe { &mut *pointers[i] })
    }
}
impl<T> Default for SlabVec<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Drop for SlabVec<T> {
    fn drop(&mut self) {
        self.clear();
    }
}
impl<T> Index<usize> for SlabVec<T> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        self.get_strict(index)
    }
}
impl<T> IndexMut<usize> for SlabVec<T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        self.get_mut_strict(index)
    }
}
impl<T: fmt::Debug> fmt::Debug for SlabVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}
impl<T: Clone> Clone for SlabVec<T> {
    fn clone(&self) -> Self {
        self.iter().cloned().collect()
    }
}
impl<T: PartialEq> PartialEq for SlabVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}
impl<T: Eq> Eq for SlabVec<T> {}
impl<T> Extend<T> for SlabVec<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for value in iter {
            self.push(value);
        }
    }
}
impl<T> FromIterator<T> for SlabVec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut out = Self::new();
        out.extend(iter);
        out
    }
}
impl<T, const N: usize> From<[T; N]> for SlabVec<T> {
    fn from(values: [T; N]) -> Self {
        values.into_iter().collect()
    }
}

/// Owning iterator over a slab vector, supporting consumption from either end.
pub struct SlabVecIntoIter<T> {
    vec: SlabVec<T>,
    front: usize,
}
impl<T> Iterator for SlabVecIntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        if self.front > self.vec.length {
            return None;
        }
        let index = self.front;
        self.front += 1;
        // SAFETY: the selected slot belongs to the remaining initialized range.
        Some(unsafe { self.vec.array.get_mut_unchecked(index).assume_init_read() })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = (self.vec.length + 1) - self.front;
        (len, Some(len))
    }
}
impl<T> DoubleEndedIterator for SlabVecIntoIter<T> {
    fn next_back(&mut self) -> Option<T> {
        if self.front > self.vec.length {
            None
        } else {
            self.vec.pop()
        }
    }
}
impl<T> ExactSizeIterator for SlabVecIntoIter<T> {}
impl<T> core::iter::FusedIterator for SlabVecIntoIter<T> {}
impl<T> Drop for SlabVecIntoIter<T> {
    fn drop(&mut self) {
        // Replace consumed front slots with uninitialized storage, and drop only
        // the remaining range via slab slices, with an unwind guard for later slabs.
        let end = self.vec.length;
        self.vec.length = 0;
        struct Remaining<I: Iterator<Item = *mut [T]>, T>(I, core::marker::PhantomData<T>);
        impl<I: Iterator<Item = *mut [T]>, T> Drop for Remaining<I, T> {
            fn drop(&mut self) {
                for values in self.0.by_ref() {
                    unsafe { ptr::drop_in_place(values) };
                }
            }
        }
        let mut offset = 0;
        let ranges = self.vec.array.slabs_mut().filter_map(|slab| {
            let start = (self.front - 1).saturating_sub(offset).min(slab.len());
            let stop = end.saturating_sub(offset).min(slab.len());
            offset += slab.len();
            if start >= stop {
                None
            } else {
                Some(ptr::slice_from_raw_parts_mut(
                    slab[start..stop].as_mut_ptr().cast::<T>(),
                    stop - start,
                ))
            }
        });
        let mut guard = Remaining(ranges, core::marker::PhantomData);
        for values in guard.0.by_ref() {
            // SAFETY: only the unconsumed initialized range is yielded, once.
            unsafe { ptr::drop_in_place(values) };
        }
    }
}
impl<T> IntoIterator for SlabVec<T> {
    type Item = T;
    type IntoIter = SlabVecIntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        SlabVecIntoIter {
            vec: self,
            front: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SlabVec;
    #[test]
    fn capacity_covers_requests_at_slab_boundaries() {
        for requested in [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32] {
            let vec = SlabVec::<u8>::with_capacity(requested);
            assert_eq!(vec.length, 0);
            assert!(vec.capacity() >= requested);
            if requested == 0 {
                assert_eq!(vec.slab_count(), 0);
            } else {
                assert!(vec.capacity() / 2 < requested);
            }
        }
    }
    #[test]
    #[should_panic(expected = "slab capacity overflows usize")]
    fn impossible_capacity_is_rejected_before_allocating() {
        let _ = SlabVec::<()>::with_capacity(usize::MAX);
    }
}

/// Shared iterator in one-based element order, supporting both ends.
pub struct SlabVecIter<'a, T> {
    vec: &'a SlabVec<T>,
    front: usize,
    back: usize,
}
impl<'a, T> Iterator for SlabVecIter<'a, T> {
    type Item = &'a T;
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        Some(self.vec.get_strict(index))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }
}
impl<T> DoubleEndedIterator for SlabVecIter<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        Some(self.vec.get_strict(self.back))
    }
}
impl<T> ExactSizeIterator for SlabVecIter<'_, T> {}
impl<T> core::iter::FusedIterator for SlabVecIter<'_, T> {}

/// Mutable iterator over disjoint elements, supporting both ends without allocation.
pub struct SlabVecIterMut<'a, T> {
    slabs: core::iter::Take<super::slab_array::SlabArraySlabsMut<'a, MaybeUninit<T>>>,
    front: slice::IterMut<'a, T>,
    back: slice::IterMut<'a, T>,
    remaining: usize,
    back_limit: usize,
}
impl<'a, T> Iterator for SlabVecIterMut<'a, T> {
    type Item = &'a mut T;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(value) = self.front.next() {
                self.remaining -= 1;
                return Some(value);
            }
            if let Some(slab) = self.slabs.next() {
                let len = slab.len().min(self.remaining - self.back.len());
                // SAFETY: these are initialized slots in a distinct slab, borrowed once.
                self.front =
                    unsafe { slice::from_raw_parts_mut(slab.as_mut_ptr().cast(), len) }.iter_mut();
            } else {
                let value = self.back.next()?;
                self.remaining -= 1;
                return Some(value);
            }
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl<T> DoubleEndedIterator for SlabVecIterMut<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(value) = self.back.next_back() {
                self.remaining -= 1;
                return Some(value);
            }
            if let Some(slab) = self.slabs.next_back() {
                let len = slab.len().min(self.back_limit);
                self.back_limit = usize::MAX;
                // SAFETY: this slab has not been visited from either end; its prefix is initialized.
                self.back =
                    unsafe { slice::from_raw_parts_mut(slab.as_mut_ptr().cast(), len) }.iter_mut();
            } else {
                let value = self.front.next_back()?;
                self.remaining -= 1;
                return Some(value);
            }
        }
    }
}
impl<T> ExactSizeIterator for SlabVecIterMut<'_, T> {}
impl<T> core::iter::FusedIterator for SlabVecIterMut<'_, T> {}
impl<'a, T> IntoIterator for &'a SlabVec<T> {
    type Item = &'a T;
    type IntoIter = SlabVecIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a, T> IntoIterator for &'a mut SlabVec<T> {
    type Item = &'a mut T;
    type IntoIter = SlabVecIterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// Iterator over a removed one-based range, retaining an exclusive vector borrow.
pub struct SlabVecDrain<'a, T> {
    inner: SlabVecIntoIter<T>,
    _borrow: core::marker::PhantomData<&'a mut SlabVec<T>>,
}
impl<T> Iterator for SlabVecDrain<'_, T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        self.inner.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}
impl<T> DoubleEndedIterator for SlabVecDrain<'_, T> {
    fn next_back(&mut self) -> Option<T> {
        self.inner.next_back()
    }
}
impl<T> ExactSizeIterator for SlabVecDrain<'_, T> {}
impl<T> core::iter::FusedIterator for SlabVecDrain<'_, T> {}

struct Backshift<'a, T> {
    vec: &'a mut SlabVec<T>,
    original: usize,
    processed: usize,
    deleted: usize,
}
impl<T> Drop for Backshift<'_, T> {
    fn drop(&mut self) {
        if self.deleted != 0 {
            for index in self.processed + 1..=self.original {
                // SAFETY: this is the unvisited initialized tail. Forward
                // traversal moves it into the gap, without overwriting live values.
                let value = unsafe { self.vec.array.get_mut_unchecked(index).assume_init_read() };
                self.vec
                    .array
                    .get_mut_strict(index - self.deleted)
                    .write(value);
            }
        }
        self.vec.length = self.original - self.deleted;
    }
}

#[cfg(feature = "serde")]
impl<T> serde::Serialize for SlabVec<T>
where
    T: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}
#[cfg(feature = "serde")]
impl<'de, T> serde::Deserialize<'de> for SlabVec<T>
where
    T: serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<T>(core::marker::PhantomData<T>);
        impl<'de, T> serde::de::Visitor<'de> for Visitor<T>
        where
            T: serde::Deserialize<'de>,
        {
            type Value = SlabVec<T>;
            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str("a sequence of vector elements")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = SlabVec::new();
                while let Some(value) = seq.next_element()? {
                    out.push(value);
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(Visitor::<T>(core::marker::PhantomData))
    }
}
