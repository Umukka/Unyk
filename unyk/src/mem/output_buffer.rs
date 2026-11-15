use core::mem::MaybeUninit;

/// Borrowed storage for writing values without requiring prior initialization.
///
/// This buffer does not track initialized slots or drop their contents. The
/// caller owns initialization tracking and destruction of written values.
/// Rewriting a slot does not drop its previous value; drop it first when needed
/// to avoid leaking resources. Reading slots still requires knowing they are initialized.
#[derive(Debug)]
pub struct OutputBuffer<'a, T>(&'a mut [MaybeUninit<T>]);

impl<'a, T> OutputBuffer<'a, T> {
    /// Borrows output storage without initializing or inspecting its elements.
    #[inline]
    pub fn new(slice: &'a mut [MaybeUninit<T>]) -> Self {
        Self(slice)
    }
    /// Returns the number of element slots, regardless of their initialization state.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// Returns whether the buffer contains no element slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Writes one element, panicking if the index is out of bounds.
    #[inline]
    pub fn write(&mut self, index: usize, value: T) {
        self.0[index].write(value);
    }

    /// Copies a slice into storage beginning at `start`.
    ///
    /// Panics before writing if the destination range is out of bounds.
    /// Existing initialized values in that range are overwritten without dropping.
    #[inline]
    pub fn write_slice(&mut self, start: usize, values: &[T])
    where
        T: Copy,
    {
        let end = start
            .checked_add(values.len())
            .expect("output range overflows");
        self.0[start..end].write_copy_of_slice(values);
    }

    /// Clones a slice into storage beginning at `start`.
    ///
    /// Panics before writing if the destination range is out of bounds. If
    /// cloning panics, the values cloned by this call are dropped.
    /// Existing initialized values in that range are overwritten without dropping.
    #[inline]
    pub fn write_cloned_slice(&mut self, start: usize, values: &[T])
    where
        T: Clone,
    {
        let end = start
            .checked_add(values.len())
            .expect("output range overflows");
        self.0[start..end].write_clone_of_slice(values);
    }
    /// Creates a shorter exclusive borrow of the same storage.
    /// The original buffer can be used again after the returned borrow ends.
    #[inline]
    pub fn reborrow(&mut self) -> OutputBuffer<'_, T> {
        OutputBuffer(self.0)
    }
    /// Divides storage into disjoint output buffers, panicking for an invalid index.
    #[inline]
    pub fn split_at_mut(self, mid: usize) -> (Self, Self) {
        let (left, right) = self.0.split_at_mut(mid);
        (Self(left), Self(right))
    }
}
