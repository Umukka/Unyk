//! A growable object pool built from slabs of geometrically increasing size.
//!
//! # Layout
//!
//! The pool owns a list of slabs. Slab `i` holds `2^i` slots, so `n` slabs hold
//! `2^n - 1` slots in total and existing slabs never move or get reallocated
//! (pointers to values stay stable while the value is alive).
//!
//! Every slab is a single heap allocation:
//!
//! ```text
//! +-------------+--------------------------------------+
//! | SlabHeader | occupancy bytes | aligned Slot<T> * 2^i |
//! +-------------+--------------------------------------+
//! ```
//!
//! # Indices
//!
//! A slot is addressed by a single `usize` index: `(1 << slab) + offset`.
//! Equivalently, the slab is `ilog2(index)` and the offset is the index with its
//! highest set bit cleared. Index `0` is therefore never valid.
//!
//! # Free lists
//!
//! Free space is tracked with two intrusive singly linked lists:
//!
//! * **Slot list (per slab):** `SlabHeader::free_head` is the offset of the
//!   first free slot; each free slot stores the offset of the next one in
//!   `Slot::next_free`. The last free slot points at itself. A slab with no
//!   free slots stores [`SlabHeader::FULL`] in `free_head`.
//! * **Slab list (per pool):** `SlabPool::free_head` is the first slab that has
//!   at least one free slot; `SlabHeader::next_free` links to the next such
//!   slab. The last slab in the list points at itself. Full slabs are not in
//!   the list.
//!
//! An embedded occupancy bitmap records allocated slots independently of the free
//! lists, allowing constant-time checks and allocation-free traversal.

use super::bitset::{BitIter, BitSlice, BitSliceMut};
use alloc::{
    alloc::{alloc, dealloc, handle_alloc_error},
    vec::Vec,
};
use core::{
    alloc::Layout,
    marker::PhantomData,
    mem::{self, ManuallyDrop, MaybeUninit},
    ptr::{self, NonNull},
};

/// A pool of `T` values that hands out stable `usize` handles.
///
/// Values are never moved once inserted. Handles are plain indices; the pool
/// does not detect stale handles, so using a handle after its slot was
/// released may refer to a newly inserted value if that slot was reused.
///
/// The pool is `Send` when `T: Send` and `Sync` when `T: Sync`. Changes to
/// allocations, free lists, and stored values require an exclusive borrow.
///
/// Non-sendable elements prevent transferring ownership between threads:
/// ```compile_fail
/// use std::rc::Rc;
/// use unyk::{collections::SlabPool};
/// fn require_send<T: Send>() {}
/// require_send::<SlabPool<Rc<u8>>>();
/// ```
/// Non-shareable elements prevent sharing the pool between threads:
/// ```compile_fail
/// use std::cell::Cell;
/// use unyk::{collections::SlabPool};
/// fn require_sync<T: Sync>() {}
/// require_sync::<SlabPool<Cell<u8>>>();
/// ```
pub struct SlabPool<T> {
    /// Base pointer of every slab. `slabs[i]` has `2^i` slots.
    slabs: Vec<NonNull<Slab<T>>>,
    /// Head of the list of slabs that still have free slots, if any.
    free_head: Option<u8>,
    /// Number of allocated slots (including unsafe, not-yet-initialized reservations).
    length: usize,
}

// SAFETY: the pool uniquely owns its allocations and live T values. Ownership
// transfer does not change their addresses or create another owner. T: Send
// permits accessing and dropping live values on the receiving thread.
unsafe impl<T: Send> Send for SlabPool<T> {}

// SAFETY: shared access only reads metadata and live values; the caller of
// unsafe get methods must establish occupancy. Free-list changes, insertion,
// removal, and mutable access require &mut self. T: Sync permits sharing &T.
unsafe impl<T: Sync> Sync for SlabPool<T> {}

/// Bookkeeping stored at the start of every slab.
struct SlabHeader {
    /// Next slab in the pool's free-slab list. Equal to this slab's own index
    /// if it is the last one in the list. Only meaningful while the slab is
    /// in the list (i.e. not full).
    next_free: u8,
    /// Offset of the first free slot, or [`SlabHeader::FULL`] if there is none.
    free_head: usize,
}

impl SlabHeader {
    /// Sentinel stored in `free_head` when every slot of the slab is occupied.
    ///
    /// It can never collide with a real offset because a slab never holds
    /// `usize::MAX` slots.
    const FULL: usize = usize::MAX;
}

/// Slab allocation: a header followed (at the offset computed by
/// [`SlabPool::slab_layout`]) by the slots. The slots are not a real field
/// because their count depends on the slab index.
#[repr(C)]
struct Slab<T> {
    /// Slab metadata placed at the beginning of the raw allocation.
    header: MaybeUninit<SlabHeader>,
    /// Tracks the trailing slot element type without allocating inline slots.
    _slots: PhantomData<[Slot<T>]>,
}

/// A single slot: either a live value or a link in the slab's free list.
///
/// `repr(C)` guarantees both fields start at offset 0, which the pointer casts
/// from `Slot<T>` to `T` rely on.
#[repr(C)]
union Slot<T> {
    /// Occupied-slot payload; destruction is controlled by the pool occupancy state.
    value: ManuallyDrop<T>,
    /// Offset of the next free slot in the same slab (self-referential at the
    /// end of the list).
    next_free: usize,
}

impl<T> SlabPool<T> {
    /// Creates an empty pool. No memory is allocated until the first insertion.
    #[inline]
    pub fn new() -> Self {
        Self {
            slabs: Vec::new(),
            free_head: None,
            length: 0,
        }
    }

    /// Returns the number of slabs currently allocated.
    ///
    /// The pool's total slot capacity is `2^slab_count - 1`.
    #[inline]
    pub const fn slab_count(&self) -> u8 {
        self.slabs.len() as u8
    }

    /// Returns a shared reference to the slab at `idx`.
    ///
    /// # Safety
    /// `idx` must be less than the number of allocated slabs.
    #[inline]
    unsafe fn slab(&self, idx: u8) -> &Slab<T> {
        unsafe { self.slabs.get_unchecked(idx as usize).as_ref() }
    }

    /// Returns a mutable reference to the slab at `idx`.
    ///
    /// # Safety
    /// `idx` must be less than the number of allocated slabs.
    #[inline]
    unsafe fn slab_mut(&mut self, idx: u8) -> &mut Slab<T> {
        unsafe { self.slabs.get_unchecked_mut(idx as usize).as_mut() }
    }

    /// Returns the header of the slab at `idx`.
    ///
    /// # Safety
    /// `idx` must be less than the number of allocated slabs. Every allocated
    /// slab has an initialized header.
    #[inline]
    unsafe fn slab_header(&self, idx: u8) -> &SlabHeader {
        unsafe { self.slab(idx).header.assume_init_ref() }
    }

    /// Returns the header of the slab at `idx` mutably.
    ///
    /// # Safety
    /// Same requirements as [`Self::slab_header`].
    #[inline]
    unsafe fn slab_header_mut(&mut self, idx: u8) -> &mut SlabHeader {
        unsafe { self.slab_mut(idx).header.assume_init_mut() }
    }

    /// Returns all slots of slab `slab_idx` as a slice.
    ///
    /// Slots may be either live values or free-list links; the caller decides
    /// which union field to read. The slice pointer is derived from the stored
    /// allocation pointer (not from a `&Slab<T>`), so it keeps provenance over
    /// the whole allocation rather than just the header.
    ///
    /// # Panics
    /// Panics if `slab_idx` is out of range.
    fn slots(&self, slab_idx: u8) -> &[Slot<T>] {
        let (_, _, offset, length) = Self::slab_layout(slab_idx);
        unsafe {
            let ptr = self.slabs[slab_idx as usize]
                .cast::<u8>()
                .add(offset)
                .cast::<Slot<T>>();
            ptr::slice_from_raw_parts(ptr.as_ptr() as *const Slot<T>, length).as_ref_unchecked()
        }
    }

    /// Mutable counterpart of [`Self::slots`].
    ///
    /// # Panics
    /// Panics if `slab_idx` is out of range.
    fn slots_mut(&mut self, slab_idx: u8) -> &mut [Slot<T>] {
        let (_, _, offset, length) = Self::slab_layout(slab_idx);
        unsafe {
            let ptr = self.slabs[slab_idx as usize]
                .cast::<u8>()
                .add(offset)
                .cast::<Slot<T>>();
            ptr::slice_from_raw_parts_mut(ptr.as_ptr(), length).as_mut_unchecked()
        }
    }

    /// Pops a free slot, allocating a new slab if every slab is full.
    ///
    /// Returns `(slab, offset)`. The slot's contents are uninitialized; the
    /// caller must write a value (or deliberately leave it for later).
    ///
    /// If the popped slot was the last free one in its slab, the slab is
    /// marked [`SlabHeader::FULL`] and unlinked from the free-slab list.
    fn allocate_slot(&mut self) -> (u8, usize) {
        let slab_idx = match self.free_head {
            Some(idx) => idx,
            None => self.allocate_slab(),
        };

        let offset = unsafe { self.slab_header(slab_idx) }.free_head;
        let candidate = unsafe { self.slots(slab_idx).get_unchecked(offset).next_free };

        if candidate == offset {
            // Last free slot of this slab: the slab is now full, so unlink it.
            let next_slab = unsafe { self.slab_header(slab_idx) }.next_free;
            self.free_head = if next_slab == slab_idx {
                None
            } else {
                Some(next_slab)
            };
            unsafe { self.slab_header_mut(slab_idx) }.free_head = SlabHeader::FULL;
        } else {
            unsafe { self.slab_header_mut(slab_idx) }.free_head = candidate;
        }
        self.bitmap_mut(slab_idx).insert(offset);
        self.length += 1;
        (slab_idx, offset)
    }

    /// Pushes a slot back onto its slab's free list.
    ///
    /// If the slab was full it is relinked at the front of the free-slab list.
    ///
    /// # Safety
    /// `slab` and `offset` must be in range, and the slot must currently be
    /// occupied with its value already moved out or dropped (otherwise the same
    /// slot would end up in the free list twice).
    unsafe fn free_slot(&mut self, slab: u8, offset: usize) {
        self.bitmap_mut(slab).remove(offset);
        self.length -= 1;
        let old_head = unsafe { self.slab_header(slab) }.free_head;
        if old_head == SlabHeader::FULL {
            // The slab becomes the new head of the free-slab list. This slot
            // is the only free one, so it terminates the slot list.
            let next_slab = self.free_head.unwrap_or(slab);
            self.slots_mut(slab)[offset] = Slot { next_free: offset };
            let header = unsafe { self.slab_header_mut(slab) };
            header.next_free = next_slab;
            header.free_head = offset;
            self.free_head = Some(slab);
        } else {
            self.slots_mut(slab)[offset] = Slot {
                next_free: old_head,
            };
            unsafe { self.slab_header_mut(slab) }.free_head = offset;
        }
    }

    /// Number of slots in slab `idx`: `2^idx`.
    #[inline]
    fn slab_len(idx: u8) -> usize {
        1usize << idx
    }

    /// Returns layout, bitmap byte offset, slot byte offset, and slot count.
    fn slab_layout(idx: u8) -> (Layout, usize, usize, usize) {
        let slot_count = 1usize
            .checked_shl(idx as u32)
            .expect("slab capacity overflow");
        let (layout, bitmap_offset) = Layout::new::<Slab<T>>()
            .extend(Layout::array::<u8>(slot_count.div_ceil(8)).unwrap())
            .unwrap();
        let (layout, slots_offset) = layout
            .extend(Layout::array::<Slot<T>>(slot_count).unwrap())
            .unwrap();
        (
            layout.pad_to_align(),
            bitmap_offset,
            slots_offset,
            slot_count,
        )
    }

    /// Borrows only the occupancy region of an existing slab.
    fn bitmap(&self, slab: u8) -> BitSlice<'_> {
        let (_, offset, _, length) = Self::slab_layout(slab);
        // SAFETY: the allocation contains this initialized, nonoverlapping byte region.
        let bytes = unsafe {
            core::slice::from_raw_parts(
                self.slabs[slab as usize].cast::<u8>().as_ptr().add(offset),
                length.div_ceil(8),
            )
        };
        BitSlice::new(bytes, length)
    }

    /// Exclusively borrows only the occupancy bytes, without borrowing live slots.
    fn bitmap_mut(&mut self, slab: u8) -> BitSliceMut<'_> {
        let (_, offset, _, length) = Self::slab_layout(slab);
        // SAFETY: self is exclusively borrowed and the bitmap region is initialized.
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                self.slabs[slab as usize].cast::<u8>().as_ptr().add(offset),
                length.div_ceil(8),
            )
        };
        BitSliceMut::new(bytes, length)
    }

    /// Allocates the next slab (index = current slab count), threads all of its
    /// slots into a free list and makes it the head of the free-slab list.
    ///
    /// Only called when no slab has free space. Returns the new slab's index.
    fn allocate_slab(&mut self) -> u8 {
        let idx = self.slab_count();
        let (layout, bitmap_offset, slots_offset, length) = Self::slab_layout(idx);
        self.slabs.reserve(1);
        let base_ptr =
            NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout));
        unsafe {
            base_ptr
                .cast::<MaybeUninit<SlabHeader>>()
                .write(MaybeUninit::new(SlabHeader {
                    next_free: self.free_head.unwrap_or(idx),
                    free_head: 0,
                }));
            // All slots start vacant; zero padding bits as well.
            base_ptr
                .add(bitmap_offset)
                .as_ptr()
                .write_bytes(0, length.div_ceil(8));
            // Slot `i` links to `i + 1`; the last slot links to itself.
            let slots_ptr = base_ptr.add(slots_offset).cast::<Slot<T>>();
            for offset in 0..(length - 1) {
                slots_ptr.add(offset).write(Slot {
                    next_free: offset + 1,
                });
            }
            slots_ptr.add(length - 1).write(Slot {
                next_free: length - 1,
            });
            self.slabs.push(base_ptr.cast::<Slab<T>>());
        }
        self.free_head = Some(idx);
        idx
    }

    /// Splits a pool index into `(slab, offset)`.
    ///
    /// # Panics
    /// Panics if `idx` is `0`, which is never a valid index.
    #[inline]
    pub fn decode_index(idx: usize) -> (u8, usize) {
        let slab = idx.ilog2() as u8;
        let offset = idx ^ (1usize << slab);
        (slab, offset)
    }

    /// Combines `(slab, offset)` into a pool index. Inverse of
    /// [`Self::decode_index`].
    #[inline]
    pub fn encode_index(slab: u8, offset: usize) -> usize {
        (1usize << slab) + offset
    }

    /// Number of occupied slots.
    pub const fn len(&self) -> usize {
        self.length
    }

    /// Whether there are no occupied slots.
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Tests occupancy in constant time; zero and out-of-range handles return false.
    pub fn is_occupied(&self, idx: usize) -> bool {
        if idx == 0 {
            return false;
        }
        let (slab, offset) = Self::decode_index(idx);
        self.is_occupied_from_parts(slab, offset)
    }

    /// Tests occupancy at zero-based slab and slot coordinates in constant time.
    pub fn is_occupied_from_parts(&self, slab: u8, offset: usize) -> bool {
        (slab as usize) < self.slabs.len()
            && offset < Self::slab_len(slab)
            && self.bitmap(slab).contains(offset)
    }

    /// Returns a live value, or None for vacant, zero, or out-of-range handles.
    pub fn get(&self, idx: usize) -> Option<&T> {
        if !self.is_occupied(idx) {
            return None;
        }
        // SAFETY: bitmap membership establishes an initialized live value.
        Some(unsafe { self.get_unchecked(idx) })
    }

    /// Mutably borrows a live value, or None for invalid or vacant handles.
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        if !self.is_occupied(idx) {
            return None;
        }
        // SAFETY: membership was checked and self is exclusively borrowed.
        Some(unsafe { self.get_unchecked_mut(idx) })
    }

    /// Returns a live value or panics if the handle is invalid or vacant.
    pub fn get_strict(&self, idx: usize) -> &T {
        self.get(idx).expect("SlabPool handle is invalid or vacant")
    }

    /// Mutably borrows a live value or panics for invalid or vacant handles.
    pub fn get_mut_strict(&mut self, idx: usize) -> &mut T {
        self.get_mut(idx)
            .expect("SlabPool handle is invalid or vacant")
    }

    /// Checks zero-based slab and slot coordinates before borrowing a value.
    pub fn get_from_parts(&self, slab: u8, offset: usize) -> Option<&T> {
        if !self.is_occupied_from_parts(slab, offset) {
            return None;
        }
        // SAFETY: membership establishes valid initialized coordinates.
        Some(unsafe { self.get_from_parts_unchecked(slab, offset) })
    }

    /// Checks zero-based slab and slot coordinates before mutably borrowing a value.
    pub fn get_mut_from_parts(&mut self, slab: u8, offset: usize) -> Option<&mut T> {
        if !self.is_occupied_from_parts(slab, offset) {
            return None;
        }
        // SAFETY: membership was checked and access is exclusive.
        Some(unsafe { self.get_mut_from_parts_unchecked(slab, offset) })
    }

    /// Borrows by coordinates, panicking for invalid or vacant slots.
    pub fn get_from_parts_strict(&self, slab: u8, offset: usize) -> &T {
        self.get_from_parts(slab, offset)
            .expect("SlabPool slot is invalid or vacant")
    }

    /// Mutably borrows by coordinates, panicking for invalid or vacant slots.
    pub fn get_mut_from_parts_strict(&mut self, slab: u8, offset: usize) -> &mut T {
        self.get_mut_from_parts(slab, offset)
            .expect("SlabPool slot is invalid or vacant")
    }

    /// Borrows a live value without checking the handle.
    ///
    /// # Safety
    /// idx must identify an initialized occupied slot, and normal aliasing rules apply.
    pub unsafe fn get_unchecked(&self, idx: usize) -> &T {
        let (slab, offset) = Self::decode_index(idx);
        // SAFETY: the caller guarantees valid live coordinates.
        unsafe { self.get_from_parts_unchecked(slab, offset) }
    }

    /// Mutably borrows a live value without checking the handle.
    ///
    /// # Safety
    /// idx must identify an initialized occupied slot, and access must be exclusive.
    pub unsafe fn get_unchecked_mut(&mut self, idx: usize) -> &mut T {
        // SAFETY: the caller establishes an initialized, exclusively borrowed slot.
        unsafe { &mut *self.get_unchecked_ptr(idx) }
    }

    /// Borrows by zero-based coordinates without checking bounds or occupancy.
    ///
    /// # Safety
    /// The slab and offset must identify an initialized occupied slot.
    pub unsafe fn get_from_parts_unchecked(&self, slab: u8, offset: usize) -> &T {
        let (_, _, start, _) = Self::slab_layout(slab);
        // SAFETY: derive directly from the allocation base, retaining full provenance.
        unsafe {
            &*self
                .slabs
                .get_unchecked(slab as usize)
                .cast::<u8>()
                .as_ptr()
                .add(start)
                .cast::<Slot<T>>()
                .add(offset)
                .cast::<T>()
        }
    }

    /// Mutably borrows by coordinates without checking bounds or occupancy.
    ///
    /// # Safety
    /// The coordinates must identify an initialized occupied slot; access is exclusive.
    pub unsafe fn get_mut_from_parts_unchecked(&mut self, slab: u8, offset: usize) -> &mut T {
        // SAFETY: the caller establishes valid live coordinates.
        unsafe { self.get_unchecked_mut(Self::encode_index(slab, offset)) }
    }

    /// Returns a raw pointer for initializing an unsafe reservation, without forming a reference to T.
    ///
    /// # Safety
    /// idx must identify an occupied slot, possibly an uninitialized reservation.
    /// Reads require initialization, and
    /// accesses through the pointer must obey the pool's borrowing and lifetime rules.
    pub unsafe fn get_unchecked_ptr(&mut self, idx: usize) -> *mut T {
        let (slab, offset) = Self::decode_index(idx);
        let (_, _, start, _) = Self::slab_layout(slab);
        // SAFETY: the caller guarantees the slab and slot exist.
        unsafe {
            self.slabs
                .get_unchecked(slab as usize)
                .cast::<u8>()
                .as_ptr()
                .add(start)
                .cast::<Slot<T>>()
                .add(offset)
                .cast::<T>()
        }
    }

    /// Iterates over (handle, value) pairs in ascending handle order, skipping vacancies.
    pub fn iter(&self) -> SlabPoolIter<'_, T> {
        SlabPoolIter {
            inner: self.occupied_slots(),
        }
    }

    /// Iterates over disjoint mutable live values and their handles, without allocating.
    pub fn iter_mut(&mut self) -> SlabPoolIterMut<'_, T> {
        SlabPoolIterMut {
            inner: self.occupied_slots(),
            _borrow: PhantomData,
        }
    }

    fn occupied_slots(&self) -> OccupiedSlots<'_, T> {
        OccupiedSlots {
            slabs: self.slabs.iter().enumerate(),
            front: None,
            back: None,
            remaining: self.length,
        }
    }

    /// Stores `value` in a free slot and returns its pool index.
    ///
    /// Amortized O(1); allocates a new slab (doubling capacity) when the pool
    /// is full.
    #[inline]
    pub fn acquire(&mut self, value: T) -> usize {
        let (slab, offset) = self.allocate_slot();
        unsafe {
            ptr::addr_of_mut!(self.slots_mut(slab)[offset].value)
                .cast::<T>()
                .write(value);
        }
        Self::encode_index(slab, offset)
    }

    /// Reserves a free slot without initializing it and returns its index.
    ///
    /// # Safety
    /// The caller must fully initialize the slot (e.g. by writing through a
    /// raw pointer) before calling anything that reads it: [`Self::get`],
    /// [`Self::take`], [`Self::release`], iteration, indexing, or dropping the pool.
    /// The bitmap marks the slot occupied immediately. Initialize via
    /// [`Self::get_unchecked_ptr`] before using any safe value access.
    #[must_use]
    #[inline]
    pub unsafe fn acquire_uninit(&mut self) -> usize {
        let (slab, offset) = self.allocate_slot();
        Self::encode_index(slab, offset)
    }

    /// Removes a live value and frees its slot, returning None for invalid or vacant handles.
    /// Reused handles refer to their current value; generations are not tracked.
    #[inline]
    pub fn take(&mut self, idx: usize) -> Option<T> {
        if !self.is_occupied(idx) {
            return None;
        }
        // SAFETY: membership establishes an initialized occupied slot.
        Some(unsafe { self.take_unchecked(idx) })
    }

    /// Removes and drops a live value, returning false for invalid or vacant handles.
    /// The slot is freed before destruction, keeping the pool consistent if Drop panics.
    #[inline]
    pub fn release(&mut self, idx: usize) -> bool {
        match self.take(idx) {
            Some(value) => {
                drop(value);
                true
            }
            None => false,
        }
    }

    /// Removes a live value, panicking if the handle is invalid or vacant.
    #[inline]
    pub fn take_strict(&mut self, idx: usize) -> T {
        self.take(idx)
            .expect("SlabPool handle is invalid or vacant")
    }

    /// Removes and drops a live value, panicking if the handle is invalid or vacant.
    /// The slot is freed before invoking the value's destructor.
    #[inline]
    pub fn release_strict(&mut self, idx: usize) {
        drop(self.take_strict(idx));
    }

    /// Removes a value without checking bounds or occupancy.
    ///
    /// # Safety
    /// idx must identify an initialized occupied slot in this pool, with no
    /// previous take or release since its most recent acquisition.
    #[inline]
    pub unsafe fn take_unchecked(&mut self, idx: usize) -> T {
        let (slab, offset) = Self::decode_index(idx);
        // SAFETY: the caller guarantees a live initialized slot. Move ownership
        // out before overwriting its storage with a free-list link.
        let value = unsafe { self.get_unchecked_ptr(idx).read() };
        unsafe { self.free_slot(slab, offset) };
        value
    }

    /// Removes and drops a value without checking bounds or occupancy.
    /// The slot is freed before invoking its destructor.
    ///
    /// # Safety
    /// idx must identify an initialized occupied slot in this pool, with no
    /// previous take or release since its most recent acquisition.
    #[inline]
    pub unsafe fn release_unchecked(&mut self, idx: usize) {
        // SAFETY: the caller establishes the requirements of take_unchecked.
        drop(unsafe { self.take_unchecked(idx) });
    }
}

impl<T> Drop for SlabPool<T> {
    /// Drops live values by scanning the bitmap, without scratch allocations.
    /// If a destructor panics, remaining values and slab allocations are leaked.
    fn drop(&mut self) {
        for i in 0..self.slabs.len() {
            let (layout, _, slots_offset, _) = Self::slab_layout(i as u8);
            let base = self.slabs[i].cast::<u8>().as_ptr();
            if mem::needs_drop::<T>() {
                for offset in self.bitmap(i as u8).iter() {
                    // SAFETY: bitmap members are initialized occupied slots; each is visited once.
                    unsafe {
                        ptr::drop_in_place(
                            base.add(slots_offset)
                                .cast::<Slot<T>>()
                                .add(offset)
                                .cast::<T>(),
                        )
                    };
                }
            }
            // SAFETY: this is the original allocation layout, including its bitmap.
            unsafe { dealloc(base, layout) };
        }
    }
}

impl<T> core::ops::Index<usize> for SlabPool<T> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        self.get_strict(index)
    }
}
impl<T> core::ops::IndexMut<usize> for SlabPool<T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        self.get_mut_strict(index)
    }
}

impl<T> Default for SlabPool<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserved_slot_can_be_initialized_before_any_typed_read() {
        let mut pool = SlabPool::<u64>::new();
        // SAFETY: the slot is initialized immediately below before a read or pool destruction.
        let index = unsafe { pool.acquire_uninit() };
        let (slab, offset) = SlabPool::<u64>::decode_index(index);
        // SAFETY: allocation returned this in-bounds union slot. Raw writes initialize
        // its payload without first constructing a reference to an uninitialized u64.
        unsafe {
            let slot = pool.slots_mut(slab).as_mut_ptr().add(offset);
            ptr::addr_of_mut!((*slot).value).cast::<u64>().write(123);
            assert_eq!(*pool.get(index).unwrap(), 123);
            assert_eq!(pool.take(index), Some(123));
        }
        assert!(!pool.is_occupied(index));
        assert_eq!(pool.acquire(456), index);
    }
    #[test]
    fn free_list_tracks_every_slot_after_alternating_take_and_reacquire() {
        let mut pool = SlabPool::<usize>::new();
        let handles = (0..64).map(|value| pool.acquire(value)).collect::<Vec<_>>();
        for (value, index) in handles.iter().copied().enumerate().step_by(2) {
            assert_eq!(pool.take(index), Some(value));
        }
        for (value, index) in handles.iter().copied().enumerate() {
            assert_eq!(pool.is_occupied(index), value % 2 == 1);
        }
        let reused = (0..32).map(|value| pool.acquire(value)).collect::<Vec<_>>();
        for index in reused {
            assert!(handles.iter().step_by(2).any(|old| *old == index));
        }
        assert!(handles.iter().all(|index| pool.is_occupied(*index)));
    }
}

struct SlabCursor<'a, T> {
    bits: BitIter<'a>,
    slots: *mut Slot<T>,
    base: usize,
}
impl<'a, T> SlabCursor<'a, T> {
    /// The allocation must remain live and its occupancy unchanged for 'a.
    unsafe fn new(index: usize, pointer: NonNull<Slab<T>>) -> Self {
        let (_, bitmap_offset, slots_offset, length) = SlabPool::<T>::slab_layout(index as u8);
        let base = pointer.cast::<u8>().as_ptr();
        // SAFETY: the caller keeps the slab borrowed; bitmap bytes are initialized
        // and disjoint from all payloads that mutable iteration may expose.
        let bytes =
            unsafe { core::slice::from_raw_parts(base.add(bitmap_offset), length.div_ceil(8)) };
        Self {
            bits: BitSlice::new(bytes, length).iter(),
            slots: unsafe { base.add(slots_offset).cast() },
            base: 1usize << index,
        }
    }
    fn next(&mut self) -> Option<(usize, *mut T)> {
        let offset = self.bits.next()?;
        // SAFETY: set bits select distinct live slots within this allocation.
        Some((self.base + offset, unsafe { self.slots.add(offset).cast() }))
    }
    fn next_back(&mut self) -> Option<(usize, *mut T)> {
        let offset = self.bits.next_back()?;
        // SAFETY: the double-ended bitmap iterator never repeats a bit.
        Some((self.base + offset, unsafe { self.slots.add(offset).cast() }))
    }
}

struct OccupiedSlots<'a, T> {
    slabs: core::iter::Enumerate<core::slice::Iter<'a, NonNull<Slab<T>>>>,
    front: Option<SlabCursor<'a, T>>,
    back: Option<SlabCursor<'a, T>>,
    remaining: usize,
}
impl<T> Iterator for OccupiedSlots<'_, T> {
    type Item = (usize, *mut T);
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(value) = self.front.as_mut().and_then(SlabCursor::next) {
                self.remaining -= 1;
                return Some(value);
            }
            if let Some((index, &pointer)) = self.slabs.next() {
                // SAFETY: the outer iterator borrows the pool for its full lifetime.
                self.front = Some(unsafe { SlabCursor::new(index, pointer) });
            } else {
                let value = self.back.as_mut()?.next()?;
                self.remaining -= 1;
                return Some(value);
            }
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl<T> DoubleEndedIterator for OccupiedSlots<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(value) = self.back.as_mut().and_then(SlabCursor::next_back) {
                self.remaining -= 1;
                return Some(value);
            }
            if let Some((index, &pointer)) = self.slabs.next_back() {
                // SAFETY: each slab is handed to one cursor, with stable metadata.
                self.back = Some(unsafe { SlabCursor::new(index, pointer) });
            } else {
                let value = self.front.as_mut()?.next_back()?;
                self.remaining -= 1;
                return Some(value);
            }
        }
    }
}
impl<T> ExactSizeIterator for OccupiedSlots<'_, T> {}
impl<T> core::iter::FusedIterator for OccupiedSlots<'_, T> {}

/// Allocation-free shared iterator over live pool entries in handle order.
pub struct SlabPoolIter<'a, T> {
    inner: OccupiedSlots<'a, T>,
}
impl<'a, T> Iterator for SlabPoolIter<'a, T> {
    type Item = (usize, &'a T);
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(index, pointer)| {
            // SAFETY: occupied slots contain initialized values, held by the shared pool borrow.
            (index, unsafe { &*pointer })
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}
impl<T> DoubleEndedIterator for SlabPoolIter<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|(index, pointer)| {
            // SAFETY: the pool remains shared-borrowed and the slot is occupied.
            (index, unsafe { &*pointer })
        })
    }
}
impl<T> ExactSizeIterator for SlabPoolIter<'_, T> {}
impl<T> core::iter::FusedIterator for SlabPoolIter<'_, T> {}

/// Allocation-free iterator over disjoint live mutable pool entries.
pub struct SlabPoolIterMut<'a, T> {
    inner: OccupiedSlots<'a, T>,
    _borrow: PhantomData<&'a mut T>,
}
impl<'a, T> Iterator for SlabPoolIterMut<'a, T> {
    type Item = (usize, &'a mut T);
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(index, pointer)| {
            // SAFETY: the exclusive pool borrow lasts for 'a. Cursors visit each
            // occupied slot once, without reborrowing payloads previously yielded.
            (index, unsafe { &mut *pointer })
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}
impl<T> DoubleEndedIterator for SlabPoolIterMut<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|(index, pointer)| {
            // SAFETY: front/back traversal never yields the same live slot twice.
            (index, unsafe { &mut *pointer })
        })
    }
}
impl<T> ExactSizeIterator for SlabPoolIterMut<'_, T> {}
impl<T> core::iter::FusedIterator for SlabPoolIterMut<'_, T> {}
impl<'a, T> IntoIterator for &'a SlabPool<T> {
    type Item = (usize, &'a T);
    type IntoIter = SlabPoolIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a, T> IntoIterator for &'a mut SlabPool<T> {
    type Item = (usize, &'a mut T);
    type IntoIter = SlabPoolIterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}
