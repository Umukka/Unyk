# `unyk`

Rust utilities, numeric types, and time representations for `no_std` projects.
The crate has no default features, so allocation, `std`, serialization, and
larger modules are enabled explicitly.
The minimum supported Rust version is 1.95.

```toml
[dependencies]
unyk = { version = "0.2", default-features = false, features = ["math", "collections"] }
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
| `collections` | Bitsets, fixed vectors, rolling buffers, slab arrays, and slab pools |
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
  and `slab-pool`; the slab features also enable `alloc`.
- `bitset` enables fixed-capacity bitsets. `BitSetU8` represents a subset of all
  256 `u8` values in 32 bytes.
- `hash` enables `fnv1a64`.
- `math` enables `vectors`, `matrices`, `quaternions`, and `rationals`.
- `time` enables time representations.
- `ml` enables generic feature encoding and `output-buffer`.
- `derive` enables the feature-encoding derive macro and `ml`.
- `mem` enables `output-buffer`.
- `serde` enables serialization integrations.
- `half` adds support for `half::f16` and `half::bf16`.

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
