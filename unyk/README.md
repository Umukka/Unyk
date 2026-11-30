# `unyk`

Rust utilities, numeric types, and time representations for `no_std` projects.
The crate has no default features, so allocation, `std`, serialization, and
larger modules are enabled explicitly.
The minimum supported Rust version is 1.95.

```toml
[dependencies]
unyk = { version = "0.3", default-features = false, features = ["math", "collections"] }
```

```rust
use unyk::{collections::FixedVec, linalg::Vec3f64};

let mut lengths = FixedVec::<f64, 4>::new();
lengths.push(Vec3f64::new(3.0, 4.0, 0.0).norm());
assert_eq!(&*lengths, &[5.0]);
```

## Modules

| Module | Contents |
| --- | --- |
| `num` | Numeric contracts, complex and rational numbers, nonzero and wide integers |
| `ops` | Scalar operations, overflow policies, bit operations, and conversions |
| `linalg` | Fixed-size vectors, matrices, and quaternions |
| `approx` | Selectable scalar approximation backends |
| `time` | Floating seconds, integer ticks, durations, and instants |
| `collections` | Bitsets, fixed and small vectors, rolling buffers, slab arrays, slab vectors, slab pools, and vector pools |
| `hash` | FNV-1a hashing |
| `ptr` | Borrowed base-pointer utilities |
| `mem` | Uninitialized output buffers |
| `ml` | Generic floating-point feature encoding |

`Int` and `Float` keep their trait requirements minimal. Functions that need an
additional operation state that bound explicitly:

```rust
use unyk::{num::Float, ops::sqrt::Sqrt};

fn square_root<T: Float + Sqrt<Output = T>>(value: T) -> T {
    value.sqrt()
}
```

Identity predicates borrow their receiver: `AdditiveIdentity::is_zero(&self)`
and `MultiplicativeIdentity::is_one(&self)` can inspect non-`Copy` values without
consuming them. When migrating from 0.1, update trait implementations to use
`&self` and pass references in fully qualified calls.

## Feature flags

No feature is enabled by default. Fundamental numeric contracts, scalar
operations, nonzero integers, wide arithmetic, and scalar approximation
backends are available with no default features.

- `std` enables standard-library support and implies `alloc`.
- `alloc` enables allocation-backed functionality.
- `collections` enables `bitset`, `fixed-vec`, `rolling-buffer`, `slab-array`,
  `slab-pool`, `slab-vec`, `small-vec`, `vec-pool`, and the internal `raw-vec` backend;
  heap-backed collections also enable `alloc`.
- `slab-vec` enables a one-based growable vector with stable element addresses on growth.
- `small-vec` enables a zero-based contiguous vector with inline storage and heap spill.
  It implies `raw-vec`, the internal allocation backend; both require `alloc`.
- `bitset` enables `FixedBitSet<N>`, `BitSlice`, and `BitSliceMut` without allocation.
  Adding `alloc` also enables the heap-backed growable `BitSet`.
  `FixedBitSetU8` (also named `BitSetU8`) covers all 256 `u8` values in 32 bytes.
- `slab-pool` implies `alloc` and `bitset` for the embedded occupancy bitmap.
- `vec-pool` enables `VecPool<T>` and implies `raw-vec` and `bitset`.
  It reuses one-based handles after removal. Growth can move values in storage.
  Insertion is amortized O(1). Removal and occupancy checks are O(1).
- `hash` enables `fnv1a64`.
- `math` enables `vectors`, `matrices`, `quaternions`, and `rationals`.
- `time` enables time representations.
- `ml` enables generic feature encoding and `output-buffer`.
- `derive` enables the feature-encoding derive macro and `ml`.
- `mem` enables `output-buffer`.
- `serde` enables serialization integrations.
- `half` adds support for `half::f16` and `half::bf16`.

## Bitsets and pool access (0.3 migration)

The previous inline `BitSet<N>` is now `FixedBitSet<N>`, where `N` still counts
bytes. `BitSet` is a growable heap-backed set: `new()` starts empty,
`with_capacity(bits)` creates an addressable bit range, and insertion grows it
when needed. `len()` counts members; `capacity()` counts addressable bits.
Dynamic set equality and hashing compare members, independently of capacity.
`BitSlice` and `BitSliceMut` borrow existing bytes with an explicit bit capacity;
they ignore padding when reading and preserve padding when writing.

`SlabPool` stores its bitmap in each slab's existing allocation. Occupancy
checks and checked access are constant-time. `get` and `get_mut` now return
`Option`; `get_strict` and `get_mut_strict` panic on invalid or vacant handles.
Indexing uses the strict behavior. Zero and out-of-range handles are invalid.
Corresponding `*_from_parts*` methods accept zero-based slab and slot offsets.
The former unsafe getters are replaced by explicitly named `get_unchecked`,
`get_unchecked_mut`, `get_from_parts_unchecked`, and
`get_mut_from_parts_unchecked`, each requiring a valid initialized live slot.

`iter()`, `iter_mut()`, and borrowing `IntoIterator` implementations yield
`(handle, value)` pairs in ascending handle order, skip vacancies, and support
both ends with an exact remaining length. Mutable iteration can hold references
to several distinct values simultaneously. Iteration and pool destruction do
not allocate scratch storage. Handles have no generation: a reused slot gives
its old handle a new value, so occupancy does not prove a handle's identity.

Unsafe `acquire_uninit` immediately reserves an occupied slot. Initialize it
through `get_unchecked_ptr` before value access, iteration, or pool destruction.
Since 0.3.1, `take(handle)` safely returns `Option<T>`, and `release(handle)`
safely returns whether a value was removed and dropped. Invalid or vacant
handles leave the pool unchanged. `take_strict` and `release_strict` panic for
those handles; `take_unchecked` and `release_unchecked` retain the former unsafe
removal contracts. All variants free the slot before running its destructor.
When migrating from 0.3.0, handle the new return values or use the strict methods
to require a live handle. This is a breaking signature change in 0.3.1 under
the project's pre-1.0 compatibility policy.

```rust
use unyk::collections::{BitSet, FixedBitSet, SlabPool};

let mut inline = FixedBitSet::<2>::new();
inline.insert(15);
let mut heap = BitSet::new();
heap.insert(1000);
assert_eq!(heap.len(), 1);

let mut pool = SlabPool::new();
let handle = pool.acquire(10);
assert_eq!(pool.get(handle), Some(&10));
pool[handle] += 1;
for (_, value) in &mut pool { *value *= 2; }
assert_eq!(pool[handle], 22);
```

## Growable vectors

`SmallVec<T, N>` stores up to `N` values inline, spills when needed, and moves
back inline on `shrink_to_fit` when the values fit. It dereferences to an
initialized contiguous slice. Its element indices and range boundaries are
zero-based, matching `Vec`.

`SlabVec<T>` uses `SlabArray<MaybeUninit<T>>`. Element indices are **one-based**:
valid elements are `1..=len()`, insertion at `len() + 1` appends, and
`split_off(at)` splits before the one-based index `at`. Slab indices remain
zero-based. `slabs()` and `slabs_mut()` expose only initialized elements and
omit wholly spare slabs; the final initialized slab can be partial.
`get_slab` returns an empty slice for an allocated but wholly spare slab.
Reserving capacity or appending preserves existing element addresses.
Insertion, removal, compaction, and sorting can move values between slots.
`shrink_to_fit` releases wholly spare trailing slabs without moving live values.

Both vectors provide `get_many_mut`, returning `Option<[&mut T; K]>` for
valid, distinct indices, a panicking `get_many_mut_strict`, and an unsafe
`get_many_mut_unchecked`. The ordinary borrowing rules still apply during growth.

```rust
use unyk::collections::{SmallVec, SlabVec};

let mut small = SmallVec::<String, 2>::new();
small.push("inline".into());
assert!(!small.is_spilled());
small.extend(["second".into(), "heap".into()]);
assert!(small.is_spilled());

let mut slab = SlabVec::from_fn(4, |index| index * 10);
let [first, fourth] = slab.get_many_mut([1, 4]).unwrap();
*first += 1;
*fourth += 1;
assert_eq!(slab[1], 11);
assert_eq!(slab.slabs().map(|part| part.len()).collect::<Vec<_>>(), [1, 2, 1]);
```

Both `drain` methods compact their source immediately and move removed values
into separate storage owned by the returned iterator. Dropping that iterator
drops any unconsumed removed values. Slab-vector drain ranges use one-based
boundaries (`drain(2..=4)` removes elements 2, 3, and 4); `drain(..)` removes all.
`SlabVec::sort_by` uses temporary index storage and preserves the original order
if its comparator panics. `RawVec` remains an internal lengthless allocator;
it never destroys elements. Custom allocators are not currently supported.

## Complex numbers

`num::Complex<T>` supports principal `sqrt` and `ln`, complex `exp`, and signed
integer powers. Each operation requires only the corresponding scalar
capabilities. Signed imaginary zero selects the side of the negative-real branch
cut for `sqrt` and `ln`.

## Feature encoding

When `ml` is enabled, `FeatureEncoding` writes a value into a caller-provided
`OutputBuffer`, using any supported `Float` output type. Enable `derive` to derive
the implementation for structs:

```rust
use unyk::{mem::OutputBuffer, ml::FeatureEncoding};

#[derive(unyk::FeatureEncoding)]
struct Sample { position: [f32; 2], count: u32 }
```

The encoder initializes the first `FEATURE_SIZE` output elements and leaves any
remaining elements untouched. See the
[`unyk-derive` page](https://crates.io/crates/unyk-derive) for renamed dependency
paths.

## Approximation backends

See the [approximation guide](src/approx/README.md) for available algorithms,
accuracy observations, limitations, and instructions for reproducing measurements.

## Stability

Before `1.0.0`, this crate follows the workspace's pre-release policy: it is
usable, but compatibility is not guaranteed and breaking changes may occur.

## License

Available under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option. Adapted numerical kernels retain their upstream MIT license and
notices; see [their licensing notes](src/kernels/README.md).
