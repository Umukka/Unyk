use crate::num::identity::AdditiveIdentity;

/// Ordered numeric time storage. Arithmetic capabilities are bounded separately,
/// so unsigned representations need not implement negation.
pub trait TimeUnit: AdditiveIdentity + Copy + Eq + Ord {
    /// Scalar used for scaling and dimensionless ratios.
    type Inner: Copy;
}
/// Constructs a value from unit storage.
pub trait FromUnits<T: TimeUnit> {
    /// Wraps the supplied unit value.
    fn from_units(x: T) -> Self;
}
/// Extracts a value in its storage unit.
pub trait IntoUnits<T: TimeUnit> {
    /// Returns the stored unit value.
    fn into_units(self) -> T;
}
