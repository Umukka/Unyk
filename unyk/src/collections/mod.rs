//! Fixed-capacity bitsets, vectors, rolling buffers, and slab-backed collections.

#[cfg(feature = "bitset")]
mod bitset;
#[cfg(all(feature = "bitset", feature = "alloc"))]
pub use bitset::BitSet;
#[cfg(feature = "bitset")]
pub use bitset::{BitIter, BitSetU8, BitSlice, BitSliceMut, FixedBitSet, FixedBitSetU8};
#[cfg(feature = "fixed-vec")]
mod fixed_vec;
#[cfg(feature = "raw-vec")]
mod raw_vec;
#[cfg(feature = "raw-vec")]
pub use raw_vec::ReserveError;
#[cfg(feature = "rolling-buffer")]
mod rolling_buffer;
#[cfg(feature = "slab-array")]
mod slab_array;
#[cfg(feature = "slab-pool")]
mod slab_pool;
#[cfg(feature = "slab-vec")]
mod slab_vec;
#[cfg(feature = "small-vec")]
mod small_vec;

#[cfg(feature = "fixed-vec")]
pub use fixed_vec::FixedVec;
#[cfg(feature = "rolling-buffer")]
pub use rolling_buffer::RollingBuffer;
#[cfg(feature = "slab-array")]
pub use slab_array::{SlabArray, SlabArraySlabsMut};
#[cfg(feature = "slab-pool")]
pub use slab_pool::{SlabPool, SlabPoolIter, SlabPoolIterMut};
#[cfg(feature = "slab-vec")]
pub use slab_vec::{SlabVec, SlabVecDrain, SlabVecIntoIter, SlabVecIter, SlabVecIterMut};
#[cfg(feature = "small-vec")]
pub use small_vec::{SmallVec, SmallVecDrain, SmallVecIntoIter};
#[cfg(feature = "vec-pool")]
mod vec_pool;
#[cfg(feature = "vec-pool")]
pub use vec_pool::VecPool;

#[cfg(any(feature = "small-vec", feature = "slab-vec"))]
fn vector_range(
    range: impl core::ops::RangeBounds<usize>,
    first: usize,
    end: usize,
) -> core::ops::Range<usize> {
    use core::ops::Bound;
    let start = match range.start_bound() {
        Bound::Included(&index) => index,
        Bound::Excluded(&index) => index.checked_add(1).expect("range bound overflow"),
        Bound::Unbounded => first,
    };
    let stop = match range.end_bound() {
        Bound::Included(&index) => index.checked_add(1).expect("range bound overflow"),
        Bound::Excluded(&index) => index,
        Bound::Unbounded => end,
    };
    assert!(
        start >= first && start <= stop && stop <= end,
        "vector range out of bounds"
    );
    start..stop
}
