//! Marker types for expressing type-system properties.

use core::marker::PhantomData;

/// A zero-sized marker that makes `T` invariant without representing ownership of `T`.
///
/// A function pointer argument is contravariant in its type and its return value
/// is covariant. Using `T` in both positions makes this marker invariant in `T`.
///
/// This marker does not impose `T`'s drop-check or auto-trait requirements. Use
/// [`core::marker::PhantomData`] directly when the marker should model ownership
/// or affect `Send`/`Sync` behavior.
pub type PhantomInvariant<T> = PhantomData<fn(T) -> T>;
