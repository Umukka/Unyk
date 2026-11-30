# Changelog

## 0.3.4

### `unyk`

- Add `VecPool<T>`, a contiguous pool with reusable handles, an intrusive free
  list, and bitmap occupancy checks. Enable it with `vec-pool` or `collections`.

### `unyk-derive`

- Bump the workspace version to 0.3.4.

## 0.3.3

### `unyk`

- Make `SlabArray::truncate_slabs` public to remove trailing slabs down to a
  requested count, and document its behavior.

### `unyk-derive`

- Bump the workspace version to 0.3.3; no macro behavior changes.

## 0.3.2

### `unyk`

- Add `SlabArray::shrink` to remove and drop the final allocated slab.

### `unyk-derive`

- Bump the workspace version to 0.3.2; no macro behavior changes.

## 0.3.1

### `unyk`

- **Breaking:** Make `SlabPool::take` safe and return `Option<T>`; make `release`
  safe and return `bool`. Invalid or vacant handles leave the pool unchanged.
- Add `take_strict` / `release_strict` for panicking removal and
  `take_unchecked` / `release_unchecked` for the previous unsafe removal behavior.
- All removal variants update occupancy and free lists before invoking destructors.

### `unyk-derive`

- Bump the workspace version to 0.3.1; no macro behavior changes.

## 0.3.0

### `unyk`

- **Breaking:** Rename inline `BitSet<N>` to `FixedBitSet<N>`. Keep `BitSetU8`
  as an inline alias and add the explicit `FixedBitSetU8` spelling.
- Add heap-backed growable `BitSet` (with `bitset` and `alloc`) and borrowed
  `BitSlice` / `BitSliceMut` views with padding-aware double-ended iteration.
- Add an occupancy bitmap inside each `SlabPool` allocation, constant-time
  occupancy checks, `len`, and `is_empty`. Destruction no longer needs scratch
  allocations. The `slab-pool` feature now also enables `bitset`.
- **Breaking:** Replace the old unsafe pool getters with checked safe getters
  returning `Option`, strict getters, and explicitly named unchecked getters.
  Add strict indexing and raw-pointer access for initializing unsafe reservations.
- Add allocation-free shared and mutable pool iteration over `(handle, value)`
  pairs, in handle order, with exact-size and double-ended iterators.
- Make `SlabPool::is_occupied(0)` return false, matching its documented behavior.

### `unyk-derive`

- Bump the workspace version to 0.3.0; no macro behavior changes.

## 0.2.1

### `unyk`

- Add `SmallVec<T, N>` with inline storage, heap spill, shrinking back inline,
  fallible reservation, and an internal lengthless `RawVec` allocation backend.
- Add one-based `SlabVec<T>` backed by `SlabArray<MaybeUninit<T>>`, preserving
  element addresses on growth and exposing initialized slab slices.
- Add checked, strict, and unchecked access to multiple distinct mutable
  elements, borrowing and owning iterators, range draining, and vector operations.
- Add shared and mutable slab iterators to `SlabArray`.

### `unyk-derive`

- No crate-specific changes in this release.

## 0.2.0

### `unyk`

- **Breaking:** Change `AdditiveIdentity::is_zero` and
  `MultiplicativeIdentity::is_one` to take `&self` instead of `self`, allowing
  identity queries on non-`Copy` types without consuming them. Update custom
  implementations to borrow the receiver and pass references in fully qualified
  calls.
- Add `SlabArray::with_first` to create a singleton slab array by moving in a
  value, without requiring `Clone`.

### `unyk-derive`

- Bump the workspace version to 0.2.0; no macro behavior changes.

## 0.1.1

### `unyk`

- Add the `bitset` collection feature with fixed-capacity bitsets and `BitSetU8`.
- Add `marker::PhantomInvariant` for invariant, non-owning type markers.
- Add `PrimitiveCast` for infallible primitive numeric casts, including optional
  `f16` and `bf16` conversions when the `half` feature is enabled.
- Add `inner_into` methods to `Duration` and `Instant` for seconds, integer
  subseconds, and compound time representations.
- Add standard `From` conversions for time wrappers, including widening
  conversions between supported floating-point seconds representations.
- Add `OutputBuffer::assume_init` and `assume_init_prefix` for exposing
  initialized output storage as mutable slices.
- Enable the linalg module when the `matrices` or `quaternions` feature is
  selected, even if `vectors` is not enabled directly.
- Remove duplicate module summaries where the crate root and module both
  provided documentation.

### `unyk-derive`

- No crate-specific changes in this release.

## 0.1.0

- Prepare the `unyk` and `unyk-derive` crates for an initial public release.
- Pre-`1.0.0` releases may contain breaking changes without a compatibility
  guarantee; `1.0.0` is intended to mark the start of the public compatibility
  and safety commitment.
