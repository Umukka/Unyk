//! Fixed-size feature encodings into caller-provided floating-point storage.

mod feature_encoding;

pub use feature_encoding::FeatureEncoding;

#[doc(hidden)]
pub use crate::{mem::OutputBuffer, num::float::Float as FeatureFloat};
