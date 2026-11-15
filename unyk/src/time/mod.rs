//! Floating-point, integer-tick, and compound time storage for no_std.

/// Unit-based durations.
pub mod duration;
/// Unit-based instants.
pub mod instant;
/// Finite floating-point seconds.
pub mod sec;
/// Time-unit contracts and conversions.
pub mod unit;

mod arith;
/// Normalized integer seconds and fractional ticks.
pub mod compound;
/// Integer tick counts and subsecond unit markers.
pub mod subsec;
