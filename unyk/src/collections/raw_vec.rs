//! Lengthless contiguous storage. Element initialization and destruction belong to the caller.

use alloc::alloc::{alloc, dealloc, handle_alloc_error, realloc};
use core::{alloc::Layout, marker::PhantomData, mem, ptr::NonNull};

/// Failure to reserve collection storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveError {
    /// The requested capacity exceeds the supported address space.
    CapacityOverflow,
    /// The allocator could not provide the requested allocation.
    AllocationFailed(Layout),
}

impl core::fmt::Display for ReserveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CapacityOverflow => f.write_str("collection capacity overflow"),
            Self::AllocationFailed(_) => f.write_str("collection allocation failed"),
        }
    }
}
impl core::error::Error for ReserveError {}

impl ReserveError {
    pub(crate) fn abort(self) -> ! {
        match self {
            Self::CapacityOverflow => panic!("collection capacity overflow"),
            Self::AllocationFailed(layout) => handle_alloc_error(layout),
        }
    }
}

#[derive(Debug)]
pub(crate) struct RawVec<T> {
    ptr: NonNull<T>,
    cap: usize,
    _owns: PhantomData<T>,
}

// SAFETY: this object uniquely owns its allocation. Access to elements is controlled
// by the owning collection, which imposes the corresponding T bounds.
unsafe impl<T: Send> Send for RawVec<T> {}
// SAFETY: shared access to the allocation metadata does not mutate elements.
unsafe impl<T: Sync> Sync for RawVec<T> {}

impl<T> RawVec<T> {
    pub(crate) const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            cap: if mem::size_of::<T>() == 0 {
                usize::MAX
            } else {
                0
            },
            _owns: PhantomData,
        }
    }
    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }
    pub(crate) fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }

    pub(crate) fn try_reserve(
        &mut self,
        len: usize,
        additional: usize,
        exact: bool,
    ) -> Result<(), ReserveError> {
        let required = len
            .checked_add(additional)
            .ok_or(ReserveError::CapacityOverflow)?;
        if required <= self.cap {
            return Ok(());
        }
        let capacity = if exact {
            required
        } else {
            required.max(self.cap.saturating_mul(2)).max(4)
        };
        self.resize(capacity)
    }

    #[cfg(feature = "small-vec")]
    pub(crate) fn shrink_to(&mut self, capacity: usize) {
        if mem::size_of::<T>() != 0 && capacity < self.cap {
            self.resize(capacity).unwrap_or_else(|error| error.abort());
        }
    }

    fn resize(&mut self, capacity: usize) -> Result<(), ReserveError> {
        let layout = Layout::array::<T>(capacity).map_err(|_| ReserveError::CapacityOverflow)?;
        if layout.size() > isize::MAX as usize {
            return Err(ReserveError::CapacityOverflow);
        }
        if capacity == 0 {
            if self.cap != 0 {
                // SAFETY: this is the original allocation's current layout.
                unsafe {
                    dealloc(
                        self.ptr.as_ptr().cast(),
                        Layout::array::<T>(self.cap).unwrap(),
                    )
                };
            }
            self.ptr = NonNull::dangling();
            self.cap = 0;
            return Ok(());
        }
        // SAFETY: layouts are nonzero and valid; self uniquely owns the old allocation.
        // Failed realloc preserves the old allocation and all metadata.
        let ptr = unsafe {
            if self.cap == 0 {
                alloc(layout)
            } else {
                realloc(
                    self.ptr.as_ptr().cast(),
                    Layout::array::<T>(self.cap).unwrap(),
                    layout.size(),
                )
            }
        };
        self.ptr = NonNull::new(ptr.cast()).ok_or(ReserveError::AllocationFailed(layout))?;
        self.cap = capacity;
        Ok(())
    }
}
impl<T> Drop for RawVec<T> {
    fn drop(&mut self) {
        if mem::size_of::<T>() != 0 && self.cap != 0 {
            // SAFETY: the allocation belongs to self. No T values are dropped here.
            unsafe {
                dealloc(
                    self.ptr.as_ptr().cast(),
                    Layout::array::<T>(self.cap).unwrap(),
                )
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reallocation_preserves_initialized_prefix_and_failed_reserve_preserves_storage() {
        let mut raw = RawVec::<u64>::new();
        raw.try_reserve(0, 2, true).unwrap();
        // SAFETY: both slots were allocated and have not yet been initialized.
        unsafe {
            raw.as_ptr().write(17);
            raw.as_ptr().add(1).write(29);
        }
        raw.try_reserve(2, 10, false).unwrap();
        // SAFETY: successful growth preserves the two initialized slots.
        assert_eq!(unsafe { slice_pair(raw.as_ptr()) }, (17, 29));
        let pointer = raw.as_ptr();
        let capacity = raw.capacity();
        assert_eq!(
            raw.try_reserve(2, usize::MAX, true),
            Err(ReserveError::CapacityOverflow)
        );
        assert_eq!(raw.as_ptr(), pointer);
        assert_eq!(raw.capacity(), capacity);
        raw.shrink_to(2);
        // SAFETY: shrinking to two slots preserves both initialized values.
        assert_eq!(unsafe { slice_pair(raw.as_ptr()) }, (17, 29));
    }
    unsafe fn slice_pair(pointer: *mut u64) -> (u64, u64) {
        // SAFETY: the caller guarantees two initialized elements.
        unsafe { (pointer.read(), pointer.add(1).read()) }
    }
    #[test]
    fn zero_sized_storage_and_layout_overflow_never_allocate() {
        let mut zst = RawVec::<()>::new();
        assert_eq!(zst.capacity(), usize::MAX);
        zst.try_reserve(0, usize::MAX, true).unwrap();
        assert_eq!(
            zst.try_reserve(1, usize::MAX, true),
            Err(ReserveError::CapacityOverflow)
        );
        let mut raw = RawVec::<u64>::new();
        assert_eq!(
            raw.try_reserve(0, usize::MAX / 2, true),
            Err(ReserveError::CapacityOverflow)
        );
        assert_eq!(raw.capacity(), 0);
    }
}
