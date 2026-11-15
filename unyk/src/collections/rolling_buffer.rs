//! A fixed-capacity rolling buffer with logical insertion order.

use core::{array, mem::MaybeUninit, ptr};

/// A fixed-capacity ring retaining the most recently appended values.
///
/// Once full, appending replaces the oldest value and drops it.
#[derive(Debug)]
pub struct RollingBuffer<T, const N: usize> {
    /// Circular storage; occupied slots are determined by `pos` and `len`.
    buffer: [MaybeUninit<T>; N],
    /// Next insertion slot, wrapping around the capacity.
    pos: usize,
    /// Number of initialized retained values, at most the capacity.
    len: usize,
}

impl<T, const N: usize> RollingBuffer<T, N> {
    /// Creates an empty rolling buffer.
    ///
    /// # Panics
    /// A zero capacity is rejected during monomorphization:
    ///
    /// ```compile_fail
    /// use unyk::collections::RollingBuffer;
    /// let _ = RollingBuffer::<u32, 0>::new();
    /// ```
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        const { assert!(N > 0) };
        Self {
            buffer: array::from_fn(|_| MaybeUninit::uninit()),
            pos: 0,
            len: 0,
        }
    }

    /// Returns the number of retained values.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns whether no values have been appended.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the value `steps` entries back, with 1 selecting the newest.
    /// Returns `None` unless `steps` is in `1..=self.len()`.
    #[inline]
    pub fn lookback(&self, steps: usize) -> Option<&T> {
        if steps == 0 || steps > self.len {
            return None;
        }
        // SAFETY: steps selects an initialized entry in the retained history.
        Some(unsafe { self.lookback_unchecked(steps) })
    }

    /// Returns a mutable value using the same indexing as `lookback`.
    /// Returns `None` unless `steps` is in `1..=self.len()`.
    #[inline]
    pub fn lookback_mut(&mut self, steps: usize) -> Option<&mut T> {
        if steps == 0 || steps > self.len {
            return None;
        }
        // SAFETY: steps selects an initialized entry in the retained history.
        Some(unsafe { self.lookback_mut_unchecked(steps) })
    }

    /// Returns a retained value without bounds checking.
    ///
    /// # Safety
    /// `steps` must be in `1..=self.len()`, where 1 selects the newest value.
    #[inline]
    pub unsafe fn lookback_unchecked(&self, steps: usize) -> &T {
        debug_assert!((1..=self.len()).contains(&steps));
        let index = self.lookback_idx(steps);
        unsafe { self.buffer.get_unchecked(index).assume_init_ref() }
    }

    /// Returns a mutable retained value without bounds checking.
    ///
    /// # Safety
    /// `steps` must be in `1..=self.len()`, where 1 selects the newest value.
    #[inline]
    pub unsafe fn lookback_mut_unchecked(&mut self, steps: usize) -> &mut T {
        debug_assert!((1..=self.len()).contains(&steps));
        let index = self.lookback_idx(steps);
        unsafe { self.buffer.get_unchecked_mut(index).assume_init_mut() }
    }

    #[inline]
    /// Maps a lookback from the newest element into the circular backing array.
    fn lookback_idx(&self, steps: usize) -> usize {
        if steps <= self.pos {
            self.pos - steps
        } else {
            N - (steps - self.pos)
        }
    }

    /// Appends a value, replacing and dropping the oldest value if full.
    #[inline]
    pub fn append(&mut self, value: T) {
        let replaced = if self.len == N {
            Some(unsafe { self.buffer[self.pos].assume_init_read() })
        } else {
            None
        };
        self.buffer[self.pos].write(value);
        if self.len < N {
            self.len += 1;
        }
        self.pos += 1;
        if self.pos == N {
            self.pos = 0;
        }
        drop(replaced);
    }
}

impl<T, const N: usize> Default for RollingBuffer<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, const N: usize> Clone for RollingBuffer<T, N> {
    fn clone(&self) -> Self {
        let mut cloned = Self::new();
        for i in 0..self.len {
            let value = unsafe { self.buffer[i].assume_init_ref() }.clone();
            cloned.buffer[i].write(value);
            cloned.len += 1;
        }
        cloned.pos = self.pos;
        cloned
    }
}

impl<T, const N: usize> Drop for RollingBuffer<T, N> {
    fn drop(&mut self) {
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.buffer.as_mut_ptr().cast::<T>(),
                self.len,
            ));
        }
    }
}
