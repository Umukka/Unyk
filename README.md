# Unyk

Unyk is a Rust utility library focused on numeric operations and types, fixed-size
linear algebra, collections (including inline small vectors and stable-growth
slab vectors), and time representations. Its base APIs support
`no_std`; allocation and standard-library integrations are opt-in.
The minimum supported Rust version is 1.95.

This workspace contains:

- [`unyk`](unyk/README.md), the library crate.
- [`unyk-derive`](unyk-derive/README.md), its optional feature-encoding derive macro.

The library has no default features. Enable only the capabilities you need:

```toml
[dependencies]
unyk = { version = "0.3", default-features = false, features = ["math", "collections"] }
```

## Stability

Before `1.0.0`, Unyk is primarily developed to support the my own
projects. It is open source and available for use, but APIs may change and
there is no compatibility guarantee. Breaking changes may appear in any
pre-`1.0.0` release. The public compatibility and safety commitment is intended
to begin with `1.0.0`.

See each crate's README for APIs, feature flags, and examples. For contribution
and development information, see the workspace source and [changelog](CHANGELOG.md).

## Contributions

Unless you explicitly state otherwise, contributions intentionally submitted
for inclusion in Unyk are licensed under the same MIT OR Apache-2.0 terms.

## License

The Unyk-authored code is available under either [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option. Adapted numerical kernels retain
their upstream MIT license and notices; see
[`unyk/src/kernels/README.md`](unyk/src/kernels/README.md).
