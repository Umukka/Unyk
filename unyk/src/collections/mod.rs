//! Fixed-capacity and slab-backed collections selected by individual features.

#[cfg(feature = "fixed-vec")]
mod fixed_vec;
#[cfg(feature = "rolling-buffer")]
mod rolling_buffer;
#[cfg(feature = "slab-array")]
mod slab_array;
#[cfg(feature = "slab-pool")]
mod slab_pool;

#[cfg(feature = "fixed-vec")]
pub use fixed_vec::FixedVec;
#[cfg(feature = "rolling-buffer")]
pub use rolling_buffer::RollingBuffer;
#[cfg(feature = "slab-array")]
pub use slab_array::SlabArray;
#[cfg(feature = "slab-pool")]
pub use slab_pool::SlabPool;
