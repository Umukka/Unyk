# `unyk-derive`

Procedural derive macros for the [`unyk`](https://crates.io/crates/unyk)
utility library. This crate currently provides `FeatureEncoding`, which writes
struct fields in declaration order into a generic floating-point output buffer.
The minimum supported Rust version is 1.95.

Add `unyk` with defaults disabled and enable its `derive` feature:

```toml
[dependencies]
unyk = { version = "0.1", default-features = false, features = ["derive"] }
```

```rust
use unyk::{mem::OutputBuffer, ml::FeatureEncoding};

#[derive(unyk::FeatureEncoding)]
struct Sample {
    position: [f32; 2],
    count: u32,
}

fn encode(sample: &Sample, output: OutputBuffer<'_, f64>) {
    sample.write_feature_encoding(output);
}
```

The derive supports named, tuple, and unit structs, including generic structs.
Every field must implement `unyk::ml::FeatureEncoding`; enums and unions are
rejected. The output buffer must have at least `FEATURE_SIZE` elements. Only
that prefix is initialized.

If the library is renamed in `Cargo.toml`, specify the path to its `ml` module:

```rust,ignore
#[derive(unyk::FeatureEncoding)]
#[feature_encoding(crate = "renamed_unyk::ml")]
struct Sample(u32);
```

## Stability

Before `1.0.0`, this crate follows the workspace's pre-release policy: it is
usable, but compatibility is not guaranteed and breaking changes may occur.

## License

Available under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option.
