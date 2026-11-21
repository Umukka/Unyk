//! Stable-address storage in geometrically growing, independently allocated slabs.

use alloc::{
    alloc::{alloc, dealloc, handle_alloc_error},
    vec::{Drain, Vec},
};
use core::{
    alloc::Layout,
    iter::Enumerate,
    mem::{self, MaybeUninit},
    ops::{Index, IndexMut},
    ptr::{self, NonNull},
};

/// Owns an allocation while its initialized prefix is being constructed or dropped.
struct SlabInitGuard<T> {
    /// Allocation base, or an aligned dangling pointer for zero-sized elements.
    ptr: NonNull<T>,
    /// Exact layout used to allocate and free the slab.
    layout: Layout,
    /// Number of owned initialized elements at the beginning of the allocation.
    initialized: usize,
}

impl<T> SlabInitGuard<T> {
    /// Allocates an empty slab with room for `length` elements; no elements are initialized.
    fn new(length: usize) -> Self {
        let layout = Layout::array::<T>(length).expect("slab allocation layout overflows");
        let ptr = if layout.size() == 0 {
            NonNull::dangling()
        } else {
            // SAFETY: the layout is nonzero and was validated by Layout::array.
            let raw = unsafe { alloc(layout) }.cast::<T>();
            NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(layout))
        };
        Self {
            ptr,
            layout,
            initialized: 0,
        }
    }
}

/// This separate guard also frees the allocation if a value's destructor panics.
struct AllocationGuard {
    /// Base address of the allocation that this guard must free.
    ptr: NonNull<u8>,
    /// Original allocation layout, including zero-sized allocation handling.
    layout: Layout,
}

impl Drop for AllocationGuard {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: this pointer was allocated with this exact layout and has
            // not been deallocated. Zero-sized slabs never call the allocator.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

impl<T> Drop for SlabInitGuard<T> {
    fn drop(&mut self) {
        let _allocation = AllocationGuard {
            ptr: self.ptr.cast(),
            layout: self.layout,
        };
        // SAFETY: only the prefix tracked by initialized contains owned T values.
        // Slice drop glue destroys the remaining values if a destructor panics.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.initialized,
            ));
        }
    }
}

/// The iterator advances before destroying a slab. If destruction panics, this
/// guard destroys the remaining slabs during unwinding.
struct RemainingSlabs<'a, T> {
    /// Owned slab pointers or the remaining ownership transfers being drained in slab order.
    slabs: Enumerate<Drain<'a, NonNull<T>>>,
}

/// Drops all elements and frees a slab using its geometric size.
///
/// # Safety
/// `ptr` must transfer ownership of one fully initialized slab allocated with
/// `SlabArray::slab_len(slab)` elements and its matching allocation layout.
#[inline]
unsafe fn drop_slab<T>(slab: usize, ptr: NonNull<T>) {
    let length = SlabArray::<T>::slab_len(slab as u8);
    let layout = Layout::array::<T>(length).expect("existing slab has a valid layout");
    // SAFETY: the caller transfers ownership of a fully initialized slab with
    // the same length and layout used at allocation.
    drop(SlabInitGuard {
        ptr,
        layout,
        initialized: length,
    });
}

impl<T> Drop for RemainingSlabs<'_, T> {
    fn drop(&mut self) {
        for (slab, ptr) in self.slabs.by_ref() {
            // SAFETY: each drained pointer owns exactly one slab and is visited once.
            unsafe { drop_slab(slab, ptr) };
        }
    }
}

/// An array stored in independently allocated slabs of lengths 1, 2, 4, ... .
///
/// Global indices are **one-based** (`1..=len()`); slab numbers and offsets are
/// zero-based. Growth initializes an entire new slab and preserves the addresses
/// of all existing elements. Values are dropped when the array is dropped.
///
/// The array is `Send` when `T: Send` and `Sync` when `T: Sync`. Growth and
/// mutable element access require an exclusive borrow.
///
/// Non-sendable elements prevent transferring ownership between threads:
/// ```compile_fail
/// use std::rc::Rc;
/// use unyk::{collections::SlabArray};
/// fn require_send<T: Send>() {}
/// require_send::<SlabArray<Rc<u8>>>();
/// ```
/// Non-shareable elements prevent sharing the array between threads:
/// ```compile_fail
/// use std::cell::Cell;
/// use unyk::{collections::SlabArray};
/// fn require_sync<T: Sync>() {}
/// require_sync::<SlabArray<Cell<u8>>>();
/// ```
#[derive(Debug)]
pub struct SlabArray<T> {
    /// Owned slab pointers or the remaining ownership transfers being drained in slab order.
    slabs: Vec<NonNull<T>>,
}

// SAFETY: the array uniquely owns every allocation and initialized T. Moving
// ownership transfers those values without accessing them through another owner;
// T: Send permits their use and destruction on the receiving thread.
unsafe impl<T: Send> Send for SlabArray<T> {}

// SAFETY: shared methods only read allocation metadata and expose shared T
// references. Growth, mutation, and destruction require exclusive access, so
// T: Sync is sufficient for sharing the array across threads.
unsafe impl<T: Sync> Sync for SlabArray<T> {}

impl<T> SlabArray<T> {
    /// Iterates over complete allocated slabs in index order.
    pub fn slabs(&self) -> impl DoubleEndedIterator<Item = &[T]> + ExactSizeIterator {
        self.slabs.iter().enumerate().map(|(index, pointer)| {
            // SAFETY: every stored pointer owns a complete initialized slab.
            unsafe { core::slice::from_raw_parts(pointer.as_ptr(), Self::slab_len(index as u8)) }
        })
    }

    /// Iterates over disjoint mutable slabs in index order.
    pub fn slabs_mut(&mut self) -> SlabArraySlabsMut<'_, T> {
        SlabArraySlabsMut {
            inner: self.slabs.iter_mut().enumerate(),
        }
    }

    /// Removes and drops the last allocated slab, if one exists.
    ///
    /// The array's length is reduced by the size of that slab. Callers must
    /// ensure that removing the slab is appropriate for their use of the array.
    pub fn shrink(&mut self) {
        let Some(pointer) = self.slabs.pop() else {
            return;
        };
        let index = self.slabs.len();
        // SAFETY: the popped pointer owns the complete final slab and its values.
        unsafe { drop_slab(index, pointer) };
    }

    /// Removes trailing slabs until at most `count` slabs remain.
    ///
    /// Each removed slab and all of its elements are dropped. If `count` is
    /// greater than or equal to the current slab count, the array is unchanged.
    ///
    /// If an element's destructor panics, truncation stops during unwinding
    /// after the slab currently being dropped has been removed.
    pub fn truncate_slabs(&mut self, count: u8) {
        while self.slabs.len() > count as usize {
            self.shrink();
        }
    }

    /// Creates an empty slab array.
    #[inline]
    pub fn new() -> Self {
        SlabArray { slabs: Vec::new() }
    }

    /// Creates a slab array containing only `first`.
    pub fn with_first(first: T) -> Self {
        // Reserve before allocating the slab so publishing its pointer cannot
        // allocate or unwind while the raw allocation is temporarily unowned.
        let mut slabs = Vec::with_capacity(1);
        let layout = Layout::array::<T>(1).expect("slab allocation layout overflows");
        let ptr = if layout.size() == 0 {
            NonNull::dangling()
        } else {
            // SAFETY: the nonzero layout is valid for one T.
            let raw = unsafe { alloc(layout) }.cast::<T>();
            NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(layout))
        };
        // SAFETY: this allocation has one slot, which is not initialized yet.
        unsafe { ptr.as_ptr().write(first) };
        // Capacity was reserved above, and pushing NonNull cannot panic.
        slabs.push(ptr);
        Self { slabs }
    }

    /// Splits a one-based global index into a zero-based slab and offset.
    ///
    /// # Panics
    /// Panics if `idx` is zero.
    #[inline]
    pub fn decode_index(idx: usize) -> (u8, usize) {
        let slab = idx.ilog2() as u8;
        let offset = idx ^ (1usize << slab);
        (slab, offset)
    }

    /// Returns whether the array contains no elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    /// Returns the number of allocated slabs.
    #[inline]
    pub const fn slab_count(&self) -> u8 {
        self.slabs.len() as u8
    }

    /// Length of the zero-based slab `idx`.
    ///
    /// # Panics
    /// Panics if the slab length cannot be represented by `usize`.
    #[inline]
    pub const fn slab_len(idx: u8) -> usize {
        assert!((idx as u32) < usize::BITS, "slab length overflows usize");
        1usize << idx
    }

    /// Returns the number of elements currently stored.
    #[inline]
    pub const fn len(&self) -> usize {
        2usize.pow(self.slab_count() as u32) - 1
    }

    /// Returns the complete slab at the zero-based index `idx`.
    ///
    /// # Panics
    /// Panics if `idx >= self.slab_count()`.
    #[inline]
    pub fn get_slab_strict(&self, idx: u8) -> &[T] {
        self.get_slab(idx)
            .expect("SlabArray slab index out of bounds")
    }

    /// Returns the complete slab at the zero-based index `idx`, or `None` if
    /// the slab does not exist.
    #[inline]
    pub fn get_slab(&self, idx: u8) -> Option<&[T]> {
        let ptr = *self.slabs.get(idx as usize)?;
        // SAFETY: the checked slab index selects an owned allocation containing
        // exactly slab_len(idx) initialized values, borrowed through self.
        Some(unsafe { core::slice::from_raw_parts(ptr.as_ptr(), Self::slab_len(idx)) })
    }

    /// Returns the complete slab at the zero-based index `idx`.
    ///
    /// # Safety
    /// `idx` must be less than `self.slab_count()`.
    #[inline]
    pub unsafe fn get_slab_unchecked(&self, idx: u8) -> &[T] {
        let ptr = unsafe { *self.slabs.get_unchecked(idx as usize) };
        // SAFETY: the caller guarantees the slab exists; each stored pointer
        // owns a fully initialized slab of the corresponding length.
        unsafe { core::slice::from_raw_parts(ptr.as_ptr(), Self::slab_len(idx)) }
    }

    /// Returns a mutable complete slab at the zero-based index `idx`.
    ///
    /// # Panics
    /// Panics if `idx >= self.slab_count()`.
    #[inline]
    pub fn get_slab_mut_strict(&mut self, idx: u8) -> &mut [T] {
        self.get_slab_mut(idx)
            .expect("SlabArray slab index out of bounds")
    }

    /// Returns a mutable complete slab at the zero-based index `idx`, or
    /// `None` if the slab does not exist.
    #[inline]
    pub fn get_slab_mut(&mut self, idx: u8) -> Option<&mut [T]> {
        let ptr = *self.slabs.get(idx as usize)?;
        // SAFETY: the checked slab index selects initialized storage, and the
        // exclusive borrow of self prevents overlapping accesses to its values.
        Some(unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr(), Self::slab_len(idx)) })
    }

    /// Returns a mutable complete slab at the zero-based index `idx`.
    ///
    /// # Safety
    /// `idx` must be less than `self.slab_count()`.
    #[inline]
    pub unsafe fn get_slab_mut_unchecked(&mut self, idx: u8) -> &mut [T] {
        let ptr = unsafe { *self.slabs.get_unchecked(idx as usize) };
        // SAFETY: the caller guarantees the slab exists, and the exclusive
        // borrow of self prevents overlapping mutable accesses.
        unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr(), Self::slab_len(idx)) }
    }

    /// Returns a shared reference to the element at the one-based index.
    ///
    /// Returns `None` if the index is outside `1..=len()`.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<&T> {
        if idx == 0 {
            return None;
        }
        let (slab, offset) = Self::decode_index(idx);
        self.get_from_parts(slab, offset)
    }

    /// Returns a reference to the element at the one-based index.
    ///
    /// # Panics
    /// Panics if the index is outside `1..=len()`.
    #[inline]
    pub fn get_strict(&self, idx: usize) -> &T {
        self.get(idx).expect("SlabArray index out of bounds")
    }

    /// # Safety
    /// `idx` must be in `1..=self.len()`.
    #[inline]
    pub unsafe fn get_unchecked(&self, idx: usize) -> &T {
        debug_assert!(idx > 0 && idx <= self.len());
        let (slab, offset) = Self::decode_index(idx);
        unsafe { self.get_from_parts_unchecked(slab, offset) }
    }

    /// Returns a mutable reference to the element at the one-based index.
    ///
    /// Returns `None` if the index is outside `1..=len()`.
    #[inline]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        if idx == 0 {
            return None;
        }
        let (slab, offset) = Self::decode_index(idx);
        self.get_mut_from_parts(slab, offset)
    }

    /// Returns a mutable reference to the element at the one-based index.
    ///
    /// # Panics
    /// Panics if the index is outside `1..=len()`.
    #[inline]
    pub fn get_mut_strict(&mut self, idx: usize) -> &mut T {
        self.get_mut(idx).expect("SlabArray index out of bounds")
    }

    /// # Safety
    /// `idx` must be in `1..=self.len()`.
    #[inline]
    pub unsafe fn get_mut_unchecked(&mut self, idx: usize) -> &mut T {
        debug_assert!(idx > 0 && idx <= self.len());
        let (slab, offset) = Self::decode_index(idx);
        unsafe { self.get_mut_from_parts_unchecked(slab, offset) }
    }

    /// Returns an element by zero-based slab number and offset.
    ///
    /// Returns `None` if the slab or offset is not present.
    #[inline]
    pub fn get_from_parts(&self, slab: u8, offset: usize) -> Option<&T> {
        self.get_slab(slab)?.get(offset)
    }

    /// # Safety
    /// `slab` must be less than `self.slab_count()`, and `offset` must be less
    /// than `Self::slab_len(slab)`.
    #[inline]
    pub unsafe fn get_from_parts_unchecked(&self, slab: u8, offset: usize) -> &T {
        unsafe { self.get_slab_unchecked(slab).get_unchecked(offset) }
    }

    /// Returns a mutable element by zero-based slab number and offset.
    ///
    /// Returns `None` if the slab or offset is not present.
    #[inline]
    pub fn get_mut_from_parts(&mut self, slab: u8, offset: usize) -> Option<&mut T> {
        self.get_slab_mut(slab)?.get_mut(offset)
    }

    /// # Safety
    /// `slab` must be less than `self.slab_count()`, and `offset` must be less
    /// than `Self::slab_len(slab)`.
    #[inline]
    pub unsafe fn get_mut_from_parts_unchecked(&mut self, slab: u8, offset: usize) -> &mut T {
        unsafe { self.get_slab_mut_unchecked(slab).get_unchecked_mut(offset) }
    }

    /// Adds one slab by cloning `values` in order.
    /// Uses bulk copying for types with trivial cloning, including primitives.
    ///
    /// # Panics
    /// Panics unless `values.len()` equals `Self::slab_len(self.slab_count())`,
    /// if the new length or allocation layout overflows, or if cloning panics.
    /// A failed initialization leaves the existing values and slab count intact.
    pub fn grow_with_values(&mut self, values: &[T])
    where
        T: Clone,
    {
        let length = Self::slab_len(self.slab_count());
        assert_eq!(
            values.len(),
            length,
            "values must fill exactly one new slab"
        );
        self.slabs.reserve(1);
        let mut slab = SlabInitGuard::<T>::new(length);
        // SAFETY: this fresh allocation has room for length T values, is aligned,
        // and is exclusively owned by the guard. MaybeUninit permits unwritten slots.
        let slots = unsafe {
            core::slice::from_raw_parts_mut(slab.ptr.as_ptr().cast::<MaybeUninit<T>>(), length)
        };
        // core's bulk slice initialization permits memcpy optimization for simple
        // types and drops partial clones if Clone panics. The guard then frees
        // the allocation. Non-Copy values retain their Clone ownership semantics.
        slots.write_clone_of_slice(values);
        slab.initialized = length;
        self.slabs.push(slab.ptr);
        // Ownership transfers to self only after the complete slab is published.
        mem::forget(slab);
    }

    /// Adds one slab, invoking `f` in ascending **one-based global index** order.
    ///
    /// The new slab has `Self::slab_len(self.slab_count())` elements. If `f`
    /// panics, already initialized new values are dropped and the existing array
    /// is unchanged. Panics if the new length or allocation layout overflows.
    pub fn grow_with(&mut self, mut f: impl FnMut(usize) -> T) {
        let length = Self::slab_len(self.slab_count());
        let start = self.len() + 1;
        self.slabs.reserve(1);
        let mut slab = SlabInitGuard::<T>::new(length);
        for offset in 0..length {
            let value = f(start + offset);
            // SAFETY: offset is in bounds and this slot is not initialized yet.
            unsafe { slab.ptr.as_ptr().add(offset).write(value) };
            slab.initialized += 1;
        }
        self.slabs.push(slab.ptr);
        // The allocation and all values now belong to self.
        mem::forget(slab);
    }

    /// Adds one slab filled with independently constructed default values.
    /// A failed initialization leaves the existing array unchanged.
    #[inline]
    pub fn grow_with_default(&mut self)
    where
        T: Default,
    {
        self.grow_with(|_| T::default());
    }
}

impl<T> Drop for SlabArray<T> {
    fn drop(&mut self) {
        let mut remaining = RemainingSlabs {
            slabs: self.slabs.drain(..).enumerate(),
        };
        for (slab, ptr) in remaining.slabs.by_ref() {
            // SAFETY: each pointer owns one complete slab and is removed once.
            unsafe { drop_slab(slab, ptr) };
        }
    }
}

impl<T> Default for SlabArray<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Index<usize> for SlabArray<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        self.get_strict(index)
    }
}

impl<T> IndexMut<usize> for SlabArray<T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.get_mut_strict(index)
    }
}

/// Iterator over disjoint mutable allocations owned by a slab array.
pub struct SlabArraySlabsMut<'a, T> {
    inner: core::iter::Enumerate<core::slice::IterMut<'a, NonNull<T>>>,
}
impl<'a, T> Iterator for SlabArraySlabsMut<'a, T> {
    type Item = &'a mut [T];
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(index, pointer)| {
            // SAFETY: every allocation is fully initialized and visited exactly once.
            unsafe {
                core::slice::from_raw_parts_mut(
                    pointer.as_ptr(),
                    SlabArray::<T>::slab_len(index as u8),
                )
            }
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}
impl<T> DoubleEndedIterator for SlabArraySlabsMut<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|(index, pointer)| {
            // SAFETY: the double-ended iterator never visits an allocation twice.
            unsafe {
                core::slice::from_raw_parts_mut(
                    pointer.as_ptr(),
                    SlabArray::<T>::slab_len(index as u8),
                )
            }
        })
    }
}
impl<T> ExactSizeIterator for SlabArraySlabsMut<'_, T> {}
impl<T> core::iter::FusedIterator for SlabArraySlabsMut<'_, T> {}
