//! A pool with contiguous slot storage and reusable handles.

use super::{BitIter, BitSet, raw_vec::RawVec};
use core::{
    mem::ManuallyDrop,
    ops::{Index, IndexMut},
    ptr,
};

union Slot<T> {
    value: ManuallyDrop<T>,
    next_free: usize,
}

/// A pool of values addressed by one-based handles.
///
/// Insertion takes amortized O(1) time. Removal and occupancy checks take O(1)
/// time. Growth can relocate values, but their handles stay valid. A freed
/// handle can be reused for a different value.
pub struct VecPool<T> {
    slots: RawVec<Slot<T>>,
    occupied: BitSet,
    // Every slot below this count holds either a value or a free list link.
    initialized_slots: usize,
    // Zero marks the end of the list. Links are stored in vacant slots.
    free_head: usize,
    len: usize,
}

impl<T> VecPool<T> {
    /// Creates an empty pool without allocating.
    pub const fn new() -> Self {
        Self {
            slots: RawVec::new(),
            occupied: BitSet::new(),
            initialized_slots: 0,
            free_head: 0,
            len: 0,
        }
    }

    /// Returns the number of live values.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns whether the pool has no live values.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns whether the handle currently refers to a live value.
    pub fn is_occupied(&self, handle: usize) -> bool {
        handle != 0 && self.occupied.contains(handle - 1)
    }

    /// Returns the live value at the handle, if present.
    pub fn get(&self, handle: usize) -> Option<&T> {
        if !self.is_occupied(handle) {
            return None;
        }
        // SAFETY: occupancy proves the slot is in bounds and holds a live value.
        Some(unsafe { &*self.slots.as_ptr().add(handle - 1).cast::<T>() })
    }

    /// Returns an exclusive reference to the live value at the handle, if present.
    pub fn get_mut(&mut self, handle: usize) -> Option<&mut T> {
        if !self.is_occupied(handle) {
            return None;
        }
        // SAFETY: occupancy proves the slot holds a live value, and self is exclusive.
        Some(unsafe { &mut *self.slots.as_ptr().add(handle - 1).cast::<T>() })
    }

    /// Inserts a value and returns its handle, reusing a vacant slot when possible.
    pub fn acquire(&mut self, value: T) -> usize {
        let handle = if self.free_head == 0 {
            self.slots
                .try_reserve(self.initialized_slots, 1, false)
                .unwrap_or_else(|error| error.abort());
            if self.occupied.capacity() < self.slots.capacity() {
                self.occupied.resize(self.slots.capacity());
            }
            self.initialized_slots += 1;
            self.initialized_slots
        } else {
            let handle = self.free_head;
            // SAFETY: the free head names an initialized vacant slot containing a link.
            self.free_head = unsafe { (*self.slots.as_ptr().add(handle - 1)).next_free };
            handle
        };
        // SAFETY: the slot is in bounds and contains no live value.
        unsafe {
            self.slots.as_ptr().add(handle - 1).write(Slot {
                value: ManuallyDrop::new(value),
            });
        }
        self.occupied.insert(handle - 1);
        self.len += 1;
        handle
    }

    /// Removes and returns the live value at the handle, if present.
    pub fn take(&mut self, handle: usize) -> Option<T> {
        let index = handle.checked_sub(1)?;
        if !self.occupied.remove(index) {
            return None;
        }
        // SAFETY: the cleared bit proves the slot held a live value. Move it out
        // and replace it with the next free handle before publishing the slot.
        let value = unsafe {
            let slot = self.slots.as_ptr().add(index);
            let value = slot.cast::<T>().read();
            slot.write(Slot {
                next_free: self.free_head,
            });
            value
        };
        self.free_head = handle;
        self.len -= 1;
        Some(value)
    }

    /// Removes and drops the value, returning whether a live value was present.
    ///
    /// The handle becomes vacant before the value's destructor runs.
    pub fn release(&mut self, handle: usize) -> bool {
        self.take(handle).is_some()
    }

    /// Iterates over live handles and values in ascending handle order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (usize, &T)> {
        self.occupied.iter().map(|index| {
            // SAFETY: the bitmap yields only indices with initialized values.
            (index + 1, unsafe {
                &*self.slots.as_ptr().add(index).cast::<T>()
            })
        })
    }

    /// Iterates over live handles and mutable values in ascending handle order.
    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (usize, &mut T)> {
        let slots = self.slots.as_ptr();
        self.occupied.iter().map(move |index| {
            // SAFETY: the bitmap yields each occupied index at most once, and
            // the iterator exclusively borrows the pool.
            (index + 1, unsafe { &mut *slots.add(index).cast::<T>() })
        })
    }
}

impl<T> Default for VecPool<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Index<usize> for VecPool<T> {
    type Output = T;

    fn index(&self, handle: usize) -> &T {
        self.get(handle)
            .expect("VecPool handle is vacant or invalid")
    }
}

impl<T> IndexMut<usize> for VecPool<T> {
    fn index_mut(&mut self, handle: usize) -> &mut T {
        self.get_mut(handle)
            .expect("VecPool handle is vacant or invalid")
    }
}

struct RemainingValues<'a, T> {
    slots: *mut Slot<T>,
    occupied: BitIter<'a>,
}

impl<T> RemainingValues<'_, T> {
    fn drop_remaining(&mut self) {
        for index in self.occupied.by_ref() {
            // SAFETY: each yielded slot holds a value and is visited once.
            unsafe { ptr::drop_in_place(self.slots.add(index).cast::<T>()) };
        }
    }
}

impl<T> Drop for RemainingValues<'_, T> {
    fn drop(&mut self) {
        self.drop_remaining();
    }
}

impl<T> Drop for VecPool<T> {
    fn drop(&mut self) {
        // The guard resumes at the next occupied slot if a destructor panics.
        let mut remaining = RemainingValues {
            slots: self.slots.as_ptr(),
            occupied: self.occupied.iter(),
        };
        remaining.drop_remaining();
    }
}
