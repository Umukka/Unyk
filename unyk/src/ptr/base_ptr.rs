//! Shared and exclusive borrowed pointers for caller-validated offset access.

use core::{marker::PhantomData, ops::Range, ptr::NonNull, slice};

/// A borrowed base pointer for deriving references at caller-validated offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub struct BasePtr<'a, T> {
    /// Non-null base address; individual accesses must satisfy their unsafe preconditions.
    ptr: NonNull<T>,
    /// Ties the pointer wrapper to the lifetime and shared/exclusive borrow it represents.
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T> BasePtr<'a, T> {
    /// Wraps a non-null pointer as a base pointer.
    ///
    /// The pointer must remain valid for the lifetime `'a` whenever an
    /// unsafe access method is used.
    #[inline]
    pub fn new(ptr: NonNull<T>) -> Self {
        BasePtr {
            ptr,
            _marker: PhantomData,
        }
    }

    /// Returns a shared reference at an offset from this base.
    ///
    /// # Safety
    ///
    /// `offset` must identify an initialized, properly aligned `T` within the
    /// allocation from which this base pointer was derived. The value must
    /// remain valid for `'a`.
    #[inline]
    pub unsafe fn at(self, offset: usize) -> &'a T {
        unsafe { self.ptr.add(offset).as_ref() }
    }

    /// Returns a shared slice for a range from this base.
    ///
    /// # Safety
    ///
    /// `offset.start..offset.end` must be ordered and entirely within the
    /// allocation from which this base pointer was derived. Every element
    /// must be initialized and remain valid for `'a`.
    #[inline]
    pub unsafe fn slice(self, offset: Range<usize>) -> &'a [T] {
        unsafe {
            slice::from_raw_parts(
                self.ptr.add(offset.start).as_ptr() as *const T,
                offset.end - offset.start,
            )
        }
    }
}

/// A uniquely borrowed base pointer for deriving mutable references.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub struct BasePtrMut<'a, T> {
    /// Non-null base address; individual accesses must satisfy their unsafe preconditions.
    ptr: NonNull<T>,
    /// Ties the pointer wrapper to the lifetime and shared/exclusive borrow it represents.
    _marker: PhantomData<&'a mut [T]>,
}

impl<'a, T> BasePtrMut<'a, T> {
    /// Wraps a non-null pointer as a mutable base pointer.
    ///
    /// # Safety
    ///
    /// The pointer must identify an allocation that is exclusively borrowed
    /// for `'a` whenever a mutable access method is used.
    #[inline]
    pub unsafe fn new(ptr: NonNull<T>) -> Self {
        Self {
            ptr,
            _marker: PhantomData,
        }
    }

    /// Returns a mutable reference at an offset from this base.
    ///
    /// # Safety
    ///
    /// `offset` must identify an initialized, properly aligned `T` within the
    /// exclusively borrowed allocation. No other reference may access that
    /// element for the lifetime `'a`.
    #[inline]
    pub unsafe fn at_mut(self, offset: usize) -> &'a mut T {
        unsafe { self.ptr.add(offset).as_mut() }
    }

    /// Returns a mutable slice for a range from this base.
    ///
    /// # Safety
    ///
    /// `offset.start..offset.end` must be ordered and entirely within the
    /// exclusively borrowed allocation. Every element must be initialized,
    /// and no other reference may access these elements for the lifetime
    /// `'a`.
    #[inline]
    pub unsafe fn slice_mut(self, offset: Range<usize>) -> &'a mut [T] {
        unsafe {
            slice::from_raw_parts_mut(
                self.ptr.add(offset.start).as_ptr(),
                offset.end - offset.start,
            )
        }
    }
}

impl<'a, T> From<&'a T> for BasePtr<'a, T> {
    #[inline]
    fn from(value: &'a T) -> Self {
        Self::new(NonNull::from_ref(value))
    }
}

impl<'a, T> From<&'a mut T> for BasePtr<'a, T> {
    #[inline]
    fn from(value: &'a mut T) -> Self {
        Self::new(NonNull::from_mut(value))
    }
}

impl<'a, T> From<&'a mut T> for BasePtrMut<'a, T> {
    #[inline]
    fn from(value: &'a mut T) -> Self {
        Self {
            ptr: NonNull::from_mut(value),
            _marker: PhantomData,
        }
    }
}

impl<'a, T> From<&'a [T]> for BasePtr<'a, T> {
    #[inline]
    fn from(value: &'a [T]) -> Self {
        Self::new(unsafe { NonNull::new_unchecked(value.as_ptr() as *mut T) })
    }
}

impl<'a, T> From<&'a mut [T]> for BasePtrMut<'a, T> {
    #[inline]
    fn from(value: &'a mut [T]) -> Self {
        Self {
            ptr: unsafe { NonNull::new_unchecked(value.as_mut_ptr()) },
            _marker: PhantomData,
        }
    }
}

impl<'a, T> From<&'a mut [T]> for BasePtr<'a, T> {
    #[inline]
    fn from(value: &'a mut [T]) -> Self {
        Self::new(unsafe { NonNull::new_unchecked(value.as_mut_ptr()) })
    }
}
