//! Borrowed uninitialized storage for allocation-free output APIs.

#[cfg(feature = "output-buffer")]
/// Backing implementation of borrowed uninitialized output storage.
mod output_buffer;
#[cfg(feature = "output-buffer")]
pub use output_buffer::OutputBuffer;
