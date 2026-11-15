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
//! | SlabHeader  | Slot<T> * 2^i  (padded to alignment) |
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

use alloc::{
    alloc::{alloc, dealloc, handle_alloc_error},
    vec,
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
/// released is a logic error (see the safety notes on [`SlabPool::get`]).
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
        let (_, offset, length) = Self::slab_layout(slab_idx);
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
        let (_, offset, length) = Self::slab_layout(slab_idx);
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

    /// Computes the allocation layout of slab `idx`.
    ///
    /// Returns `(layout, slots_offset, slot_count)` where `slots_offset` is the
    /// byte offset of the first slot from the slab base pointer.
    fn slab_layout(idx: u8) -> (Layout, usize, usize) {
        let slab_layout = Layout::new::<Slab<T>>();
        let slot_count = Self::slab_len(idx);
        let slots_layout = Layout::array::<Slot<T>>(slot_count).unwrap();
        let (layout, offset) = slab_layout.extend(slots_layout).unwrap();
        (layout.pad_to_align(), offset, slot_count)
    }

    /// Allocates the next slab (index = current slab count), threads all of its
    /// slots into a free list and makes it the head of the free-slab list.
    ///
    /// Only called when no slab has free space. Returns the new slab's index.
    fn allocate_slab(&mut self) -> u8 {
        let idx = self.slab_count();
        let (layout, slots_offset, length) = Self::slab_layout(idx);
        let base_ptr =
            NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout));
        unsafe {
            base_ptr
                .cast::<MaybeUninit<SlabHeader>>()
                .write(MaybeUninit::new(SlabHeader {
                    next_free: self.free_head.unwrap_or(idx),
                    free_head: 0,
                }));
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

    /// Returns whether the slot at pool index `idx` currently holds a value.
    ///
    /// Indices that are out of range (including `0`) are reported as not
    /// occupied. See [`Self::is_occupied_from_parts`] for the cost.
    #[inline]
    pub fn is_occupied(&self, idx: usize) -> bool {
        let (slab, offset) = Self::decode_index(idx);
        self.is_occupied_from_parts(slab, offset)
    }

    /// Returns whether slot `offset` of slab `slab` currently holds a value.
    ///
    /// Positions outside the pool are reported as not occupied.
    ///
    /// Occupancy is not stored per slot (an occupied slot holds arbitrary
    /// `T` bits), so this walks the slab's free list: **O(free slots in the
    /// slab)**. It is meant for diagnostics, assertions and tests; no other
    /// method of the pool calls it.
    pub fn is_occupied_from_parts(&self, slab: u8, offset: usize) -> bool {
        if slab as usize >= self.slabs.len() || offset >= Self::slab_len(slab) {
            return false;
        }

        let mut current = unsafe { self.slab_header(slab) }.free_head;
        if current == SlabHeader::FULL {
            return true;
        }

        let slots = self.slots(slab);
        loop {
            if current == offset {
                return false;
            }
            // Free slots always hold a valid link in `next_free`.
            let next = unsafe { slots[current].next_free };
            if next == current {
                // Reached the tail without meeting `offset`.
                return true;
            }
            current = next;
        }
    }

    /// Returns a reference to the value stored at `(slab, offset)`.
    ///
    /// Panics if `slab` or `offset` is out of range. The slot is *not*
    /// checked for occupancy; see [`Self::get`].
    #[inline]
    /// # Safety
    /// The requested slot must be occupied by a fully initialized `T` that has
    /// not been released. All references must respect the lifetime and shared or
    /// exclusive borrowing of the pool.
    pub unsafe fn get_from_parts(&self, slab: u8, offset: usize) -> &T {
        unsafe {
            ptr::addr_of!(self.slots(slab)[offset])
                .cast::<T>()
                .as_ref_unchecked()
        }
    }

    /// Mutable counterpart of [`Self::get_from_parts`].
    #[inline]
    /// # Safety
    /// The requested slot must be occupied by a fully initialized `T` that has
    /// not been released. All references must respect the lifetime and shared or
    /// exclusive borrowing of the pool.
    pub unsafe fn get_mut_from_parts(&mut self, slab: u8, offset: usize) -> &mut T {
        unsafe {
            ptr::addr_of_mut!(self.slots_mut(slab)[offset])
                .cast::<T>()
                .as_mut_unchecked()
        }
    }

    /// Returns a reference to the value at pool index `idx`.
    ///
    /// Panics if `idx` is `0` or points outside the allocated slabs.
    ///
    /// The slot must be occupied. This is not verified (that would cost a
    /// free-list walk, see [`Self::is_occupied`]); reading a released slot
    /// yields a bogus `&T`, which is undefined behavior.
    #[inline]
    /// # Safety
    /// The requested slot must be occupied by a fully initialized `T` that has
    /// not been released. All references must respect the lifetime and shared or
    /// exclusive borrowing of the pool.
    pub unsafe fn get(&self, idx: usize) -> &T {
        let (slab, offset) = Self::decode_index(idx);
        unsafe { self.get_from_parts(slab, offset) }
    }

    /// Returns a mutable reference to the value at pool index `idx`.
    ///
    /// Same requirements and panics as [`Self::get`].
    #[inline]
    /// # Safety
    /// The requested slot must be occupied by a fully initialized `T` that has
    /// not been released. All references must respect the lifetime and shared or
    /// exclusive borrowing of the pool.
    pub unsafe fn get_mut(&mut self, idx: usize) -> &mut T {
        let (slab, offset) = Self::decode_index(idx);
        unsafe { self.get_mut_from_parts(slab, offset) }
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
    /// [`Self::take`], [`Self::release`], or dropping the pool.
    #[must_use]
    #[inline]
    pub unsafe fn acquire_uninit(&mut self) -> usize {
        let (slab, offset) = self.allocate_slot();
        Self::encode_index(slab, offset)
    }

    /// Moves the value at `idx` out of the pool and frees its slot.
    ///
    /// The freed slot is reused by the next insertion into its slab. The slot
    /// must be occupied and must not be released twice; neither is checked, and
    /// violating this corrupts the free list. Panics if `idx` is `0` or out of
    /// range.
    ///
    /// # Safety
    /// `idx` must identify an initialized, occupied slot in this pool. It must
    /// not have been taken or released since its most recent acquisition.
    #[inline]
    pub unsafe fn take(&mut self, idx: usize) -> T {
        let (slab, offset) = Self::decode_index(idx);
        // Move the value out first; the slot then holds stale bits that
        // `free_slot` overwrites with a free-list link.
        let value = unsafe { ptr::read(self.get_from_parts(slab, offset)) };
        unsafe { self.free_slot(slab, offset) };
        value
    }

    /// Drops the value at `idx` and frees its slot.
    ///
    /// Same requirements as [`Self::take`]. The slot is freed before the value
    /// is dropped, so the pool stays consistent even if `T::drop` panics.
    ///
    /// # Safety
    /// `idx` must identify an initialized, occupied slot in this pool, with no
    /// previous take or release since its most recent acquisition.
    #[inline]
    pub unsafe fn release(&mut self, idx: usize) {
        drop(unsafe { self.take(idx) });
    }
}

impl<T> Drop for SlabPool<T> {
    /// Drops every live value and frees all slabs.
    ///
    /// Live slots are found by walking each slab's free list once, so the whole
    /// operation is linear in the total capacity (and skipped entirely when `T`
    /// has no drop glue). If a `T::drop` panics, the remaining values and slabs
    /// are leaked rather than risking a double panic.
    fn drop(&mut self) {
        let needs_drop = mem::needs_drop::<T>();

        for i in 0..self.slabs.len() {
            let slab = i as u8;
            let (layout, _, length) = Self::slab_layout(slab);

            if needs_drop {
                // Mark every free slot, then drop whatever is left.
                let mut is_free = vec![false; length];
                let mut current = unsafe { self.slab_header(slab) }.free_head;
                if current != SlabHeader::FULL {
                    loop {
                        is_free[current] = true;
                        let next = unsafe { self.slots(slab)[current].next_free };
                        if next == current {
                            break;
                        }
                        current = next;
                    }
                }

                for (offset, free) in is_free.iter().enumerate() {
                    if !free {
                        unsafe { ptr::drop_in_place(self.get_mut_from_parts(slab, offset)) };
                    }
                }
            }

            // SAFETY: allocated in `allocate_slab` with exactly this layout.
            unsafe { dealloc(self.slabs[i].as_ptr().cast::<u8>(), layout) };
        }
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
            assert_eq!(*pool.get(index), 123);
            assert_eq!(pool.take(index), 123);
        }
        assert!(!pool.is_occupied(index));
        assert_eq!(pool.acquire(456), index);
    }
    #[test]
    fn free_list_tracks_every_slot_after_alternating_take_and_reacquire() {
        let mut pool = SlabPool::<usize>::new();
        let handles = (0..64).map(|value| pool.acquire(value)).collect::<Vec<_>>();
        for (value, index) in handles.iter().copied().enumerate().step_by(2) {
            // SAFETY: every slot was acquired, remains occupied, and is taken once.
            assert_eq!(unsafe { pool.take(index) }, value);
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
