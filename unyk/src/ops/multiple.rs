//! Rounding integers to a multiple of another integer.

/// Rounds toward the next multiple in the direction of the divisor's sign.
/// Rounds an integer to a multiple using this operation's validity policy.
pub trait NextMultipleOf: Sized {
    /// Returns the next multiple, including self when already a multiple.
    ///
    /// Positive divisors round upward; negative divisors round downward.
    /// Panics for a zero divisor. Overflow follows primitive arithmetic behavior
    /// (panic with overflow checks, wrapping without them).
    fn next_multiple_of(self, rhs: Self) -> Self;
}
/// Rounds an integer to a multiple using this operation's validity policy.
pub trait CheckedNextMultipleOf: Sized {
    /// Returns None for a zero divisor or an unrepresentable result.
    fn checked_next_multiple_of(self, rhs: Self) -> Option<Self>;
}
/// Rounds an integer to a multiple using this operation's validity policy.
pub trait UncheckedNextMultipleOf: Sized {
    /// Returns the next multiple without validating its preconditions.
    ///
    /// # Safety
    /// The divisor must be nonzero and the resulting multiple must be representable.
    /// For nonzero implementations, the resulting value must also be nonzero.
    unsafe fn unchecked_next_multiple_of(self, rhs: Self) -> Self;
}

/// Implements rounding unsigned integers to a multiple under explicit validity policies.
macro_rules! impl_unsigned {
    ($($ty:ty),+ $(,)?) => {$(
        impl NextMultipleOf for $ty {            #[inline]
            fn next_multiple_of(self, rhs: Self) -> Self { <$ty>::next_multiple_of(self, rhs) }}
impl CheckedNextMultipleOf for $ty {            #[inline]
            fn checked_next_multiple_of(self, rhs: Self) -> Option<Self> {
                <$ty>::checked_next_multiple_of(self, rhs)
            }}
impl UncheckedNextMultipleOf for $ty {            #[inline]
            unsafe fn unchecked_next_multiple_of(self, rhs: Self) -> Self {
                // SAFETY: caller guarantees a nonzero divisor and representable result.
                unsafe {core::hint::assert_unchecked(rhs!=0);}
                let remainder=self%rhs;
                if remainder==0 {self} else {unsafe {<$ty>::unchecked_add(self,rhs-remainder)}}
            }}

    )+};
}
impl_unsigned!(u8, u16, u32, u64, u128, usize);
/// Implements signed scalar operations for the supplied primitive types.
macro_rules! impl_signed {
    ($($ty:ty),+ $(,)?) => {$(
        impl NextMultipleOf for $ty {            #[inline]
            fn next_multiple_of(self, rhs: Self) -> Self {
                if rhs == -1 { return self; }
                let r = self % rhs;
                let m = if (r > 0 && rhs < 0) || (r < 0 && rhs > 0) { r + rhs } else { r };
                if m == 0 { self } else { self + (rhs - m) }
            }}
impl CheckedNextMultipleOf for $ty {            #[inline]
            fn checked_next_multiple_of(self, rhs: Self) -> Option<Self> {
                if rhs == -1 { return Some(self); }
                let r = self.checked_rem(rhs)?;
                let m = if (r > 0 && rhs < 0) || (r < 0 && rhs > 0) { r + rhs } else { r };
                if m == 0 { Some(self) } else { self.checked_add(rhs - m) }
            }}
impl UncheckedNextMultipleOf for $ty {            #[inline]
            unsafe fn unchecked_next_multiple_of(self, rhs: Self) -> Self {
                // SAFETY: caller guarantees checked_next_multiple_of returns Some.
                if rhs == -1 {return self;}
                unsafe {core::hint::assert_unchecked(rhs!=0);}
                let r=self%rhs;
                let m=if (r>0&&rhs<0)||(r<0&&rhs>0){r+rhs}else{r};
                if m==0 {self}else{unsafe {<$ty>::unchecked_add(self,rhs-m)}}
            }}

    )+};
}
impl_signed!(i8, i16, i32, i64, i128, isize);
