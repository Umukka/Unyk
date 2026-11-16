//! Integer wrappers that reject zero results while retaining core's storage niche.
use crate::{
    num::{identity::MultiplicativeIdentity, int::*},
    ops::{
        BorrowingSub, CarryingAdd, CheckedAdd, CheckedDiv, CheckedDivCeil, CheckedDivEuclid,
        CheckedDivExact, CheckedDivFloor, CheckedMul, CheckedNeg, CheckedPow, CheckedRem,
        CheckedRemEuclid, CheckedShl, CheckedShr, CheckedSub, DivCeil, DivExact, DivFloor,
        OverflowingAdd, OverflowingDiv, OverflowingDivCeil, OverflowingDivEuclid,
        OverflowingDivExact, OverflowingDivFloor, OverflowingMul, OverflowingNeg, OverflowingPow,
        OverflowingRem, OverflowingRemEuclid, OverflowingShl, OverflowingShr, OverflowingSub,
        SaturatingAdd, SaturatingDiv, SaturatingDivCeil, SaturatingDivExact, SaturatingDivFloor,
        SaturatingMul, SaturatingNeg, SaturatingPow, SaturatingSub, StrictAdd, StrictDiv,
        StrictDivCeil, StrictDivEuclid, StrictDivExact, StrictDivFloor, StrictMul, StrictNeg,
        StrictPow, StrictRem, StrictRemEuclid, StrictShl, StrictShr, StrictSub, UncheckedAdd,
        UncheckedDiv, UncheckedDivCeil, UncheckedDivEuclid, UncheckedDivExact, UncheckedDivFloor,
        UncheckedDivRemEuclid, UncheckedMul, UncheckedNeg, UncheckedPow, UncheckedRem,
        UncheckedRemEuclid, UncheckedShl, UncheckedShr, UncheckedSub, WrappingAdd, WrappingDiv,
        WrappingDivCeil, WrappingDivEuclid, WrappingDivExact, WrappingDivFloor, WrappingMul,
        WrappingNeg, WrappingPow, WrappingRem, WrappingRemEuclid, WrappingShl, WrappingShr,
        WrappingSub,
        abs::{
            Abs, AbsDiff, CheckedAbs, OverflowingAbs, SaturatingAbs, StrictAbs, UncheckedAbs,
            UnsignedAbs, WrappingAbs,
        },
        bits::*,
        cmp::{ClampMagnitude, Midpoint},
        euclid::Euclid,
        log::{ILog, ILog2, ILog10},
        multiple::{CheckedNextMultipleOf, NextMultipleOf, UncheckedNextMultipleOf},
        pow::Pow,
        sign::Signed,
        sqrt::{CheckedISqrt, ISqrt, UncheckedISqrt},
        *,
    },
};

use core::{fmt, hash::Hash, ops::*};

/// A nonzero integer with the same signedness and arithmetic policies as its inner type.
///
/// Checked arithmetic returns None for overflow, invalid operands, or a zero result.
/// Operators and other safe arithmetic panic if their result is zero. Wrapping
/// and saturating policies apply to the primitive result before this zero check.
/// Unchecked methods require both valid primitive operands and a nonzero result.
/// Assignments validate the result before replacing the original value.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NonZero<T: ZeroableInt>(T::NonZeroStorage);

/// Construction failed because the supplied integer was zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroError;
impl fmt::Display for ZeroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("integer must be nonzero")
    }
}
impl core::error::Error for ZeroError {}

/// Shared integer capabilities together with a zeroable underlying representation.
pub trait NonZeroInt: Int + TryFrom<Self::Inner> + Into<Self::Inner> {
    /// Zeroable integer whose nonzero counterpart is this type.
    type Inner: ZeroableInt<NonZero = Self>;
}

/// Implements primitive-count shifts while rejecting zero-valued wrapper results.
macro_rules! impl_nonzero_shift_counts {
 ($ty:ty; $($count:ty),+) => {$(
  impl Shl<$count> for NonZero<$ty> { type Output=Self; #[inline] fn shl(self,rhs:$count)->Self {Self::require(self.get()<<rhs)} }
  impl Shr<$count> for NonZero<$ty> { type Output=Self; #[inline] fn shr(self,rhs:$count)->Self {Self::require(self.get()>>rhs)} }
  impl ShlAssign<$count> for NonZero<$ty> { #[inline] fn shl_assign(&mut self,rhs:$count) {*self=*self<<rhs;} }
  impl ShrAssign<$count> for NonZero<$ty> { #[inline] fn shr_assign(&mut self,rhs:$count) {*self=*self>>rhs;} }
 )+};
}

/// Implements nonzero integer operations, checking result invariants before construction.
macro_rules! impl_nonzero { ($(($signed:ty,$unsigned:ty)),+ $(,)?) => {$(
impl NonZero<$signed> {
 /// Returns the underlying integer value.
 #[inline] pub const fn get(self)->$signed {self.0.get()}
 #[inline] fn require(value:$signed)->Self {value.make_nonzero().expect("nonzero integer operation produced zero")}
 /// Constructs without checking the nonzero invariant.
 /// # Safety
 /// The supplied value must not be zero.
 #[inline] unsafe fn assume(value:$signed)->Self {unsafe {value.make_nonzero_unchecked()}}
}
impl From<core::num::NonZero<$signed>> for NonZero<$signed> {#[inline] fn from(value:core::num::NonZero<$signed>)->Self {Self(value)}}
impl From<NonZero<$signed>> for core::num::NonZero<$signed> {#[inline] fn from(value:NonZero<$signed>)->Self {value.0}}
impl From<NonZero<$signed>> for $signed {#[inline] fn from(value:NonZero<$signed>)->Self {value.get()}}
impl TryFrom<$signed> for NonZero<$signed> {type Error=ZeroError;#[inline] fn try_from(value:$signed)->Result<Self,ZeroError>{value.make_nonzero().ok_or(ZeroError)}}
impl fmt::Display for NonZero<$signed> {fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{fmt::Display::fmt(&self.get(),f)}}
impl MultiplicativeIdentity for NonZero<$signed> {const ONE:Self=Self(unsafe{core::num::NonZero::<$signed>::new_unchecked(1)});#[inline] fn is_one(&self)->bool{self.get()==1}}
impl NonZeroInt for NonZero<$signed> {type Inner=$signed;}
impl Int for NonZero<$signed> {type Unsigned=NonZero<$unsigned>; const BITS:u32=<$signed>::BITS; const MIN:Self=Self(core::num::NonZero::<$signed>::MIN);const MAX:Self=Self(core::num::NonZero::<$signed>::MAX);}
impl Add<Self> for NonZero<$signed> {type Output=Self;#[inline] fn add(self,rhs:Self)->Self{Self::require(self.get()+rhs.get())}}
impl AddAssign<Self> for NonZero<$signed> {#[inline] fn add_assign(&mut self,rhs:Self){*self=(*self)+rhs;}}
impl Add<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn add(self,rhs:$signed)->Self{Self::require(self.get()+rhs)}}
impl AddAssign<$signed> for NonZero<$signed> {#[inline] fn add_assign(&mut self,rhs:$signed){*self=(*self)+rhs;}}
impl Sub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn sub(self,rhs:Self)->Self{Self::require(self.get()-rhs.get())}}
impl SubAssign<Self> for NonZero<$signed> {#[inline] fn sub_assign(&mut self,rhs:Self){*self=(*self)-rhs;}}
impl Sub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn sub(self,rhs:$signed)->Self{Self::require(self.get()-rhs)}}
impl SubAssign<$signed> for NonZero<$signed> {#[inline] fn sub_assign(&mut self,rhs:$signed){*self=(*self)-rhs;}}
impl Mul<Self> for NonZero<$signed> {type Output=Self;#[inline] fn mul(self,rhs:Self)->Self{Self::require(self.get()*rhs.get())}}
impl MulAssign<Self> for NonZero<$signed> {#[inline] fn mul_assign(&mut self,rhs:Self){*self=(*self)*rhs;}}
impl Mul<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn mul(self,rhs:$signed)->Self{Self::require(self.get()*rhs)}}
impl MulAssign<$signed> for NonZero<$signed> {#[inline] fn mul_assign(&mut self,rhs:$signed){*self=(*self)*rhs;}}
impl Div<Self> for NonZero<$signed> {type Output=Self;#[inline] fn div(self,rhs:Self)->Self{Self::require(self.get()/rhs.get())}}
impl DivAssign<Self> for NonZero<$signed> {#[inline] fn div_assign(&mut self,rhs:Self){*self=(*self)/rhs;}}
impl Div<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn div(self,rhs:$signed)->Self{Self::require(self.get()/rhs)}}
impl DivAssign<$signed> for NonZero<$signed> {#[inline] fn div_assign(&mut self,rhs:$signed){*self=(*self)/rhs;}}
impl Rem<Self> for NonZero<$signed> {type Output=Self;#[inline] fn rem(self,rhs:Self)->Self{Self::require(self.get()%rhs.get())}}
impl RemAssign<Self> for NonZero<$signed> {#[inline] fn rem_assign(&mut self,rhs:Self){*self=(*self)%rhs;}}
impl Rem<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn rem(self,rhs:$signed)->Self{Self::require(self.get()%rhs)}}
impl RemAssign<$signed> for NonZero<$signed> {#[inline] fn rem_assign(&mut self,rhs:$signed){*self=(*self)%rhs;}}
impl BitAnd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn bitand(self,rhs:Self)->Self{Self::require(self.get()&rhs.get())}}
impl BitAndAssign<Self> for NonZero<$signed> {#[inline] fn bitand_assign(&mut self,rhs:Self){*self=(*self)&rhs;}}
impl BitAnd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn bitand(self,rhs:$signed)->Self{Self::require(self.get()&rhs)}}
impl BitAndAssign<$signed> for NonZero<$signed> {#[inline] fn bitand_assign(&mut self,rhs:$signed){*self=(*self)&rhs;}}
impl BitOr<Self> for NonZero<$signed> {type Output=Self;#[inline] fn bitor(self,rhs:Self)->Self{Self::require(self.get()|rhs.get())}}
impl BitOrAssign<Self> for NonZero<$signed> {#[inline] fn bitor_assign(&mut self,rhs:Self){*self=(*self)|rhs;}}
impl BitOr<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn bitor(self,rhs:$signed)->Self{Self::require(self.get()|rhs)}}
impl BitOrAssign<$signed> for NonZero<$signed> {#[inline] fn bitor_assign(&mut self,rhs:$signed){*self=(*self)|rhs;}}
impl BitXor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn bitxor(self,rhs:Self)->Self{Self::require(self.get()^rhs.get())}}
impl BitXorAssign<Self> for NonZero<$signed> {#[inline] fn bitxor_assign(&mut self,rhs:Self){*self=(*self)^rhs;}}
impl BitXor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn bitxor(self,rhs:$signed)->Self{Self::require(self.get()^rhs)}}
impl BitXorAssign<$signed> for NonZero<$signed> {#[inline] fn bitxor_assign(&mut self,rhs:$signed){*self=(*self)^rhs;}}
impl Shl<Self> for NonZero<$signed> {type Output=Self;#[inline] fn shl(self,rhs:Self)->Self{Self::require(self.get()<<rhs.get())}}
impl ShlAssign<Self> for NonZero<$signed> {#[inline] fn shl_assign(&mut self,rhs:Self){*self=(*self)<<rhs;}}


impl Shr<Self> for NonZero<$signed> {type Output=Self;#[inline] fn shr(self,rhs:Self)->Self{Self::require(self.get()>>rhs.get())}}
impl ShrAssign<Self> for NonZero<$signed> {#[inline] fn shr_assign(&mut self,rhs:Self){*self=(*self)>>rhs;}}


impl Not for NonZero<$signed> {type Output=Self;#[inline] fn not(self)->Self{Self::require(!self.get())}}
impl Pow<u32> for NonZero<$signed> {type Output=Self;#[inline] fn pow(self,rhs:u32)->Self{Self::require(self.get().pow(rhs))}}
impl CarryingAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn carrying_add(self,rhs:Self,carry:bool)->(Self,bool){let (value,flag)=CarryingAdd::carrying_add(self.get(),rhs.get(),carry);(Self::require(value),flag)}}
impl CarryingAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn carrying_add(self,rhs:$signed,carry:bool)->(Self,bool){let (value,flag)=CarryingAdd::carrying_add(self.get(),rhs,carry);(Self::require(value),flag)}}
impl CheckedAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_add(self,rhs:Self)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_add(self,rhs:$signed)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_add(self,rhs:Self)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs.get()))}}
impl StrictAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_add(self,rhs:$signed)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs))}}
impl UncheckedAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs.get()))}}}
impl UncheckedAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs))}}}
impl WrappingAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_add(self,rhs:Self)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs.get()))}}
impl WrappingAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_add(self,rhs:$signed)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs))}}
impl SaturatingAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_add(self,rhs:Self)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs.get()))}}
impl SaturatingAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_add(self,rhs:$signed)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs))}}
impl OverflowingAdd<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_add(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingAdd::overflowing_add(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingAdd<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_add(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingAdd::overflowing_add(self.get(),rhs);(Self::require(value),flag)}}
impl BorrowingSub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:Self,borrow:bool)->(Self,bool){let (value,flag)=BorrowingSub::borrowing_sub(self.get(),rhs.get(),borrow);(Self::require(value),flag)}}
impl BorrowingSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:$signed,borrow:bool)->(Self,bool){let (value,flag)=BorrowingSub::borrowing_sub(self.get(),rhs,borrow);(Self::require(value),flag)}}
impl CheckedSub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_sub(self,rhs:Self)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_sub(self,rhs:$signed)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictSub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_sub(self,rhs:Self)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs.get()))}}
impl StrictSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_sub(self,rhs:$signed)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs))}}
impl UncheckedSub<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs.get()))}}}
impl UncheckedSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs))}}}
impl WrappingSub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:Self)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs.get()))}}
impl WrappingSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:$signed)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs))}}
impl SaturatingSub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_sub(self,rhs:Self)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs.get()))}}
impl SaturatingSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_sub(self,rhs:$signed)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs))}}
impl OverflowingSub<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingSub::overflowing_sub(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingSub<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingSub::overflowing_sub(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedMul<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_mul(self,rhs:Self)->Option<Self>{CheckedMul::checked_mul(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedMul<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_mul(self,rhs:$signed)->Option<Self>{CheckedMul::checked_mul(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictMul<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_mul(self,rhs:Self)->Self{Self::require(StrictMul::strict_mul(self.get(),rhs.get()))}}
impl StrictMul<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_mul(self,rhs:$signed)->Self{Self::require(StrictMul::strict_mul(self.get(),rhs))}}
impl UncheckedMul<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_mul(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedMul::unchecked_mul(self.get(),rhs.get()))}}}
impl UncheckedMul<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_mul(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedMul::unchecked_mul(self.get(),rhs))}}}
impl WrappingMul<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_mul(self,rhs:Self)->Self{Self::require(WrappingMul::wrapping_mul(self.get(),rhs.get()))}}
impl WrappingMul<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_mul(self,rhs:$signed)->Self{Self::require(WrappingMul::wrapping_mul(self.get(),rhs))}}
impl SaturatingMul<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_mul(self,rhs:Self)->Self{Self::require(SaturatingMul::saturating_mul(self.get(),rhs.get()))}}
impl SaturatingMul<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_mul(self,rhs:$signed)->Self{Self::require(SaturatingMul::saturating_mul(self.get(),rhs))}}
impl OverflowingMul<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_mul(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingMul::overflowing_mul(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingMul<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_mul(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingMul::overflowing_mul(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedDiv<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div(self,rhs:Self)->Option<Self>{CheckedDiv::checked_div(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDiv<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div(self,rhs:$signed)->Option<Self>{CheckedDiv::checked_div(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictDiv<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div(self,rhs:Self)->Self{Self::require(StrictDiv::strict_div(self.get(),rhs.get()))}}
impl StrictDiv<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div(self,rhs:$signed)->Self{Self::require(StrictDiv::strict_div(self.get(),rhs))}}
impl UncheckedDiv<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDiv::unchecked_div(self.get(),rhs.get()))}}}
impl UncheckedDiv<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedDiv::unchecked_div(self.get(),rhs))}}}
impl WrappingDiv<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div(self,rhs:Self)->Self{Self::require(WrappingDiv::wrapping_div(self.get(),rhs.get()))}}
impl WrappingDiv<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div(self,rhs:$signed)->Self{Self::require(WrappingDiv::wrapping_div(self.get(),rhs))}}
impl SaturatingDiv<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div(self,rhs:Self)->Self{Self::require(SaturatingDiv::saturating_div(self.get(),rhs.get()))}}
impl SaturatingDiv<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div(self,rhs:$signed)->Self{Self::require(SaturatingDiv::saturating_div(self.get(),rhs))}}
impl OverflowingDiv<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDiv::overflowing_div(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDiv<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingDiv::overflowing_div(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedRem<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_rem(self,rhs:Self)->Option<Self>{CheckedRem::checked_rem(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedRem<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_rem(self,rhs:$signed)->Option<Self>{CheckedRem::checked_rem(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictRem<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_rem(self,rhs:Self)->Self{Self::require(StrictRem::strict_rem(self.get(),rhs.get()))}}
impl StrictRem<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_rem(self,rhs:$signed)->Self{Self::require(StrictRem::strict_rem(self.get(),rhs))}}
impl UncheckedRem<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_rem(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedRem::unchecked_rem(self.get(),rhs.get()))}}}
impl UncheckedRem<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_rem(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedRem::unchecked_rem(self.get(),rhs))}}}
impl WrappingRem<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_rem(self,rhs:Self)->Self{Self::require(WrappingRem::wrapping_rem(self.get(),rhs.get()))}}
impl WrappingRem<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_rem(self,rhs:$signed)->Self{Self::require(WrappingRem::wrapping_rem(self.get(),rhs))}}
impl OverflowingRem<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_rem(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingRem::overflowing_rem(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingRem<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_rem(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingRem::overflowing_rem(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedShl<u32> for NonZero<$signed> {type Output=Self;#[inline] fn checked_shl(self,rhs:u32)->Option<Self>{CheckedShl::checked_shl(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictShl<u32> for NonZero<$signed> {type Output=Self;#[inline] fn strict_shl(self,rhs:u32)->Self{Self::require(StrictShl::strict_shl(self.get(),rhs))}}
impl UncheckedShl<u32> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_shl(self,rhs:u32)->Self{unsafe{Self::assume(UncheckedShl::unchecked_shl(self.get(),rhs))}}}
impl WrappingShl<u32> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_shl(self,rhs:u32)->Self{Self::require(WrappingShl::wrapping_shl(self.get(),rhs))}}
impl OverflowingShl<u32> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_shl(self,rhs:u32)->(Self,bool){let (value,flag)=OverflowingShl::overflowing_shl(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedShr<u32> for NonZero<$signed> {type Output=Self;#[inline] fn checked_shr(self,rhs:u32)->Option<Self>{CheckedShr::checked_shr(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictShr<u32> for NonZero<$signed> {type Output=Self;#[inline] fn strict_shr(self,rhs:u32)->Self{Self::require(StrictShr::strict_shr(self.get(),rhs))}}
impl UncheckedShr<u32> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_shr(self,rhs:u32)->Self{unsafe{Self::assume(UncheckedShr::unchecked_shr(self.get(),rhs))}}}
impl WrappingShr<u32> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_shr(self,rhs:u32)->Self{Self::require(WrappingShr::wrapping_shr(self.get(),rhs))}}
impl OverflowingShr<u32> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_shr(self,rhs:u32)->(Self,bool){let (value,flag)=OverflowingShr::overflowing_shr(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedPow<u32> for NonZero<$signed> {type Output=Self;#[inline] fn checked_pow(self,rhs:u32)->Option<Self>{CheckedPow::checked_pow(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictPow<u32> for NonZero<$signed> {type Output=Self;#[inline] fn strict_pow(self,rhs:u32)->Self{Self::require(StrictPow::strict_pow(self.get(),rhs))}}
impl UncheckedPow<u32> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_pow(self,rhs:u32)->Self{unsafe{Self::assume(UncheckedPow::unchecked_pow(self.get(),rhs))}}}
impl WrappingPow<u32> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_pow(self,rhs:u32)->Self{Self::require(WrappingPow::wrapping_pow(self.get(),rhs))}}
impl SaturatingPow<u32> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_pow(self,rhs:u32)->Self{Self::require(SaturatingPow::saturating_pow(self.get(),rhs))}}
impl OverflowingPow<u32> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_pow(self,rhs:u32)->(Self,bool){let (value,flag)=OverflowingPow::overflowing_pow(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedNeg for NonZero<$signed> {type Output=Self;#[inline] fn checked_neg(self)->Option<Self>{CheckedNeg::checked_neg(self.get()).and_then(|v|v.make_nonzero())}}
impl StrictNeg for NonZero<$signed> {type Output=Self;#[inline] fn strict_neg(self)->Self{Self::require(StrictNeg::strict_neg(self.get()))}}
impl UncheckedNeg for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_neg(self)->Self{unsafe{Self::assume(UncheckedNeg::unchecked_neg(self.get()))}}}
impl WrappingNeg for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_neg(self)->Self{Self::require(WrappingNeg::wrapping_neg(self.get()))}}
impl SaturatingNeg for NonZero<$signed> {type Output=Self;#[inline] fn saturating_neg(self)->Self{Self::require(SaturatingNeg::saturating_neg(self.get()))}}
impl OverflowingNeg for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_neg(self)->(Self,bool){let (value,flag)=OverflowingNeg::overflowing_neg(self.get());(Self::require(value),flag)}}
impl CheckedDivEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_euclid(self,rhs:Self)->Option<Self>{CheckedDivEuclid::checked_div_euclid(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_euclid(self,rhs:$signed)->Option<Self>{CheckedDivEuclid::checked_div_euclid(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictDivEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_euclid(self,rhs:Self)->Self{Self::require(StrictDivEuclid::strict_div_euclid(self.get(),rhs.get()))}}
impl StrictDivEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_euclid(self,rhs:$signed)->Self{Self::require(StrictDivEuclid::strict_div_euclid(self.get(),rhs))}}
impl UncheckedDivEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_euclid(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivEuclid::unchecked_div_euclid(self.get(),rhs.get()))}}}
impl UncheckedDivEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_euclid(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedDivEuclid::unchecked_div_euclid(self.get(),rhs))}}}
impl WrappingDivEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_euclid(self,rhs:Self)->Self{Self::require(WrappingDivEuclid::wrapping_div_euclid(self.get(),rhs.get()))}}
impl WrappingDivEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_euclid(self,rhs:$signed)->Self{Self::require(WrappingDivEuclid::wrapping_div_euclid(self.get(),rhs))}}
impl OverflowingDivEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_euclid(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivEuclid::overflowing_div_euclid(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_euclid(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingDivEuclid::overflowing_div_euclid(self.get(),rhs);(Self::require(value),flag)}}
impl UncheckedDivRemEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_rem_euclid(self,rhs:Self)->(Self,Self){let (q,r)=unsafe{UncheckedDivRemEuclid::unchecked_div_rem_euclid(self.get(),rhs.get())};unsafe{(Self::assume(q),Self::assume(r))}}}
impl UncheckedDivRemEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_rem_euclid(self,rhs:$signed)->(Self,Self){let (q,r)=unsafe{UncheckedDivRemEuclid::unchecked_div_rem_euclid(self.get(),rhs)};unsafe{(Self::assume(q),Self::assume(r))}}}
impl CheckedRemEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_rem_euclid(self,rhs:Self)->Option<Self>{CheckedRemEuclid::checked_rem_euclid(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedRemEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_rem_euclid(self,rhs:$signed)->Option<Self>{CheckedRemEuclid::checked_rem_euclid(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictRemEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_rem_euclid(self,rhs:Self)->Self{Self::require(StrictRemEuclid::strict_rem_euclid(self.get(),rhs.get()))}}
impl StrictRemEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_rem_euclid(self,rhs:$signed)->Self{Self::require(StrictRemEuclid::strict_rem_euclid(self.get(),rhs))}}
impl UncheckedRemEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_rem_euclid(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedRemEuclid::unchecked_rem_euclid(self.get(),rhs.get()))}}}
impl UncheckedRemEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_rem_euclid(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedRemEuclid::unchecked_rem_euclid(self.get(),rhs))}}}
impl WrappingRemEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_rem_euclid(self,rhs:Self)->Self{Self::require(WrappingRemEuclid::wrapping_rem_euclid(self.get(),rhs.get()))}}
impl WrappingRemEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_rem_euclid(self,rhs:$signed)->Self{Self::require(WrappingRemEuclid::wrapping_rem_euclid(self.get(),rhs))}}
impl OverflowingRemEuclid<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_rem_euclid(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingRemEuclid::overflowing_rem_euclid(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingRemEuclid<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_rem_euclid(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingRemEuclid::overflowing_rem_euclid(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedDivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_floor(self,rhs:Self)->Option<Self>{CheckedDivFloor::checked_div_floor(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_floor(self,rhs:$signed)->Option<Self>{CheckedDivFloor::checked_div_floor(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl DivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn div_floor(self,rhs:Self)->Self{Self::require(DivFloor::div_floor(self.get(),rhs.get()))}}
impl DivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn div_floor(self,rhs:$signed)->Self{Self::require(DivFloor::div_floor(self.get(),rhs))}}
impl StrictDivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_floor(self,rhs:Self)->Self{Self::require(StrictDivFloor::strict_div_floor(self.get(),rhs.get()))}}
impl StrictDivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_floor(self,rhs:$signed)->Self{Self::require(StrictDivFloor::strict_div_floor(self.get(),rhs))}}
impl UncheckedDivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_floor(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivFloor::unchecked_div_floor(self.get(),rhs.get()))}}}
impl UncheckedDivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_floor(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedDivFloor::unchecked_div_floor(self.get(),rhs))}}}
impl OverflowingDivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_floor(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivFloor::overflowing_div_floor(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_floor(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingDivFloor::overflowing_div_floor(self.get(),rhs);(Self::require(value),flag)}}
impl WrappingDivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_floor(self,rhs:Self)->Self{Self::require(WrappingDivFloor::wrapping_div_floor(self.get(),rhs.get()))}}
impl WrappingDivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_floor(self,rhs:$signed)->Self{Self::require(WrappingDivFloor::wrapping_div_floor(self.get(),rhs))}}
impl SaturatingDivFloor<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div_floor(self,rhs:Self)->Self{Self::require(SaturatingDivFloor::saturating_div_floor(self.get(),rhs.get()))}}
impl SaturatingDivFloor<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div_floor(self,rhs:$signed)->Self{Self::require(SaturatingDivFloor::saturating_div_floor(self.get(),rhs))}}
impl CheckedDivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_ceil(self,rhs:Self)->Option<Self>{CheckedDivCeil::checked_div_ceil(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_ceil(self,rhs:$signed)->Option<Self>{CheckedDivCeil::checked_div_ceil(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl DivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] fn div_ceil(self,rhs:Self)->Self{Self::require(DivCeil::div_ceil(self.get(),rhs.get()))}}
impl DivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn div_ceil(self,rhs:$signed)->Self{Self::require(DivCeil::div_ceil(self.get(),rhs))}}
impl StrictDivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_ceil(self,rhs:Self)->Self{Self::require(StrictDivCeil::strict_div_ceil(self.get(),rhs.get()))}}
impl StrictDivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_ceil(self,rhs:$signed)->Self{Self::require(StrictDivCeil::strict_div_ceil(self.get(),rhs))}}
impl UncheckedDivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_ceil(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivCeil::unchecked_div_ceil(self.get(),rhs.get()))}}}
impl UncheckedDivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_ceil(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedDivCeil::unchecked_div_ceil(self.get(),rhs))}}}
impl OverflowingDivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_ceil(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivCeil::overflowing_div_ceil(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_ceil(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingDivCeil::overflowing_div_ceil(self.get(),rhs);(Self::require(value),flag)}}
impl WrappingDivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_ceil(self,rhs:Self)->Self{Self::require(WrappingDivCeil::wrapping_div_ceil(self.get(),rhs.get()))}}
impl WrappingDivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_ceil(self,rhs:$signed)->Self{Self::require(WrappingDivCeil::wrapping_div_ceil(self.get(),rhs))}}
impl SaturatingDivCeil<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div_ceil(self,rhs:Self)->Self{Self::require(SaturatingDivCeil::saturating_div_ceil(self.get(),rhs.get()))}}
impl SaturatingDivCeil<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div_ceil(self,rhs:$signed)->Self{Self::require(SaturatingDivCeil::saturating_div_ceil(self.get(),rhs))}}
impl CheckedDivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_exact(self,rhs:Self)->Option<Self>{CheckedDivExact::checked_div_exact(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn checked_div_exact(self,rhs:$signed)->Option<Self>{CheckedDivExact::checked_div_exact(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl DivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] fn div_exact(self,rhs:Self)->Self{Self::require(DivExact::div_exact(self.get(),rhs.get()))}}
impl DivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn div_exact(self,rhs:$signed)->Self{Self::require(DivExact::div_exact(self.get(),rhs))}}
impl StrictDivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_exact(self,rhs:Self)->Self{Self::require(StrictDivExact::strict_div_exact(self.get(),rhs.get()))}}
impl StrictDivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn strict_div_exact(self,rhs:$signed)->Self{Self::require(StrictDivExact::strict_div_exact(self.get(),rhs))}}
impl UncheckedDivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_exact(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivExact::unchecked_div_exact(self.get(),rhs.get()))}}}
impl UncheckedDivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_div_exact(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedDivExact::unchecked_div_exact(self.get(),rhs))}}}
impl OverflowingDivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_exact(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivExact::overflowing_div_exact(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_div_exact(self,rhs:$signed)->(Self,bool){let (value,flag)=OverflowingDivExact::overflowing_div_exact(self.get(),rhs);(Self::require(value),flag)}}
impl WrappingDivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_exact(self,rhs:Self)->Self{Self::require(WrappingDivExact::wrapping_div_exact(self.get(),rhs.get()))}}
impl WrappingDivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_div_exact(self,rhs:$signed)->Self{Self::require(WrappingDivExact::wrapping_div_exact(self.get(),rhs))}}
impl SaturatingDivExact<Self> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div_exact(self,rhs:Self)->Self{Self::require(SaturatingDivExact::saturating_div_exact(self.get(),rhs.get()))}}
impl SaturatingDivExact<$signed> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_div_exact(self,rhs:$signed)->Self{Self::require(SaturatingDivExact::saturating_div_exact(self.get(),rhs))}}
impl BitCount for NonZero<$signed> {#[inline] fn count_ones(self)->u32{self.get().count_ones()}#[inline] fn count_zeros(self)->u32{self.get().count_zeros()}#[inline] fn leading_ones(self)->u32{self.get().leading_ones()}#[inline] fn leading_zeros(self)->u32{self.get().leading_zeros()}#[inline] fn trailing_ones(self)->u32{self.get().trailing_ones()}#[inline] fn trailing_zeros(self)->u32{self.get().trailing_zeros()}}
impl BitRotate for NonZero<$signed> {#[inline] fn rotate_left(self,count:u32)->Self{Self::require(self.get().rotate_left(count))} #[inline] fn rotate_right(self,count:u32)->Self{Self::require(self.get().rotate_right(count))}}
impl BitReverse for NonZero<$signed> {#[inline] fn reverse_bits(self)->Self{Self::require(self.get().reverse_bits())}}
impl ByteSwap for NonZero<$signed> {#[inline] fn swap_bytes(self)->Self{Self::require(self.get().swap_bytes())}}
impl Midpoint for NonZero<$signed> {#[inline] fn midpoint(self,rhs:Self)->Self{Self::require(self.get().midpoint(rhs.get()))}}
impl BitPositions for NonZero<$signed> {
 #[inline]
 fn highest_one(self)->Option<u32>{BitPositions::highest_one(self.get())}
 #[inline]
 fn lowest_one(self)->Option<u32>{BitPositions::lowest_one(self.get())}
 #[inline]
 fn isolate_highest_one(self)->Self{Self::require(BitPositions::isolate_highest_one(self.get()))}
 #[inline]
 fn isolate_lowest_one(self)->Self{Self::require(BitPositions::isolate_lowest_one(self.get()))}
 #[inline]
 fn bit_width(self)->u32{BitPositions::bit_width(self.get())}
}
impl UnboundedShift for NonZero<$signed> {#[inline] fn unbounded_shl(self,count:u32)->Self{Self::require(UnboundedShift::unbounded_shl(self.get(),count))} #[inline] fn unbounded_shr(self,count:u32)->Self{Self::require(UnboundedShift::unbounded_shr(self.get(),count))}}
impl ISqrt for NonZero<$signed> {#[inline] fn isqrt(self)->Self{Self::require(self.get().isqrt())}}
impl CheckedISqrt for NonZero<$signed> {#[inline] fn checked_isqrt(self)->Option<Self>{self.get().checked_isqrt().and_then(|v|v.make_nonzero())}}
impl NextMultipleOf for NonZero<$signed> { #[inline] fn next_multiple_of(self,rhs:Self)->Self{Self::require(NextMultipleOf::next_multiple_of(self.get(),rhs.get()))}}
impl CheckedNextMultipleOf for NonZero<$signed> { #[inline] fn checked_next_multiple_of(self,rhs:Self)->Option<Self>{CheckedNextMultipleOf::checked_next_multiple_of(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl UncheckedNextMultipleOf for NonZero<$signed> { #[inline] unsafe fn unchecked_next_multiple_of(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedNextMultipleOf::unchecked_next_multiple_of(self.get(),rhs.get()))}}}

impl Euclid for NonZero<$signed> {
 #[inline]
 fn div_euclid(self,rhs:Self)->Self{Self::require(self.get().div_euclid(rhs.get()))}
 #[inline]
 fn rem_euclid(self,rhs:Self)->Self{Self::require(self.get().rem_euclid(rhs.get()))}
 #[inline]
 fn div_rem_euclid(self,rhs:Self)->(Self,Self){let(q,r)=Euclid::div_rem_euclid(self.get(),rhs.get());(Self::require(q),Self::require(r))}
}
impl AbsDiff for NonZero<$signed> {type Output=$unsigned;#[inline] fn abs_diff(self,rhs:Self)->$unsigned{self.get().abs_diff(rhs.get())}}

impl NonZero<$unsigned> {
 /// Returns the underlying integer value.
 #[inline] pub const fn get(self)->$unsigned {self.0.get()}
 #[inline] fn require(value:$unsigned)->Self {value.make_nonzero().expect("nonzero integer operation produced zero")}
 /// Constructs without checking the nonzero invariant.
 /// # Safety
 /// The supplied value must not be zero.
 #[inline] unsafe fn assume(value:$unsigned)->Self {unsafe {value.make_nonzero_unchecked()}}
}
impl From<core::num::NonZero<$unsigned>> for NonZero<$unsigned> {#[inline] fn from(value:core::num::NonZero<$unsigned>)->Self {Self(value)}}
impl From<NonZero<$unsigned>> for core::num::NonZero<$unsigned> {#[inline] fn from(value:NonZero<$unsigned>)->Self {value.0}}
impl From<NonZero<$unsigned>> for $unsigned {#[inline] fn from(value:NonZero<$unsigned>)->Self {value.get()}}
impl TryFrom<$unsigned> for NonZero<$unsigned> {type Error=ZeroError;#[inline] fn try_from(value:$unsigned)->Result<Self,ZeroError>{value.make_nonzero().ok_or(ZeroError)}}
impl fmt::Display for NonZero<$unsigned> {fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{fmt::Display::fmt(&self.get(),f)}}
impl MultiplicativeIdentity for NonZero<$unsigned> {const ONE:Self=Self(unsafe{core::num::NonZero::<$unsigned>::new_unchecked(1)});#[inline] fn is_one(&self)->bool{self.get()==1}}
impl NonZeroInt for NonZero<$unsigned> {type Inner=$unsigned;}
impl Int for NonZero<$unsigned> {type Unsigned=NonZero<$unsigned>; const BITS:u32=<$unsigned>::BITS; const MIN:Self=Self(core::num::NonZero::<$unsigned>::MIN);const MAX:Self=Self(core::num::NonZero::<$unsigned>::MAX);}
impl Add<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn add(self,rhs:Self)->Self{Self::require(self.get()+rhs.get())}}
impl AddAssign<Self> for NonZero<$unsigned> {#[inline] fn add_assign(&mut self,rhs:Self){*self=(*self)+rhs;}}
impl Add<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn add(self,rhs:$unsigned)->Self{Self::require(self.get()+rhs)}}
impl AddAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn add_assign(&mut self,rhs:$unsigned){*self=(*self)+rhs;}}
impl Sub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn sub(self,rhs:Self)->Self{Self::require(self.get()-rhs.get())}}
impl SubAssign<Self> for NonZero<$unsigned> {#[inline] fn sub_assign(&mut self,rhs:Self){*self=(*self)-rhs;}}
impl Sub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn sub(self,rhs:$unsigned)->Self{Self::require(self.get()-rhs)}}
impl SubAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn sub_assign(&mut self,rhs:$unsigned){*self=(*self)-rhs;}}
impl Mul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn mul(self,rhs:Self)->Self{Self::require(self.get()*rhs.get())}}
impl MulAssign<Self> for NonZero<$unsigned> {#[inline] fn mul_assign(&mut self,rhs:Self){*self=(*self)*rhs;}}
impl Mul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn mul(self,rhs:$unsigned)->Self{Self::require(self.get()*rhs)}}
impl MulAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn mul_assign(&mut self,rhs:$unsigned){*self=(*self)*rhs;}}
impl Div<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn div(self,rhs:Self)->Self{Self::require(self.get()/rhs.get())}}
impl DivAssign<Self> for NonZero<$unsigned> {#[inline] fn div_assign(&mut self,rhs:Self){*self=(*self)/rhs;}}
impl Div<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn div(self,rhs:$unsigned)->Self{Self::require(self.get()/rhs)}}
impl DivAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn div_assign(&mut self,rhs:$unsigned){*self=(*self)/rhs;}}
impl Rem<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn rem(self,rhs:Self)->Self{Self::require(self.get()%rhs.get())}}
impl RemAssign<Self> for NonZero<$unsigned> {#[inline] fn rem_assign(&mut self,rhs:Self){*self=(*self)%rhs;}}
impl Rem<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn rem(self,rhs:$unsigned)->Self{Self::require(self.get()%rhs)}}
impl RemAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn rem_assign(&mut self,rhs:$unsigned){*self=(*self)%rhs;}}
impl BitAnd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn bitand(self,rhs:Self)->Self{Self::require(self.get()&rhs.get())}}
impl BitAndAssign<Self> for NonZero<$unsigned> {#[inline] fn bitand_assign(&mut self,rhs:Self){*self=(*self)&rhs;}}
impl BitAnd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn bitand(self,rhs:$unsigned)->Self{Self::require(self.get()&rhs)}}
impl BitAndAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn bitand_assign(&mut self,rhs:$unsigned){*self=(*self)&rhs;}}
impl BitOr<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn bitor(self,rhs:Self)->Self{Self::require(self.get()|rhs.get())}}
impl BitOrAssign<Self> for NonZero<$unsigned> {#[inline] fn bitor_assign(&mut self,rhs:Self){*self=(*self)|rhs;}}
impl BitOr<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn bitor(self,rhs:$unsigned)->Self{Self::require(self.get()|rhs)}}
impl BitOrAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn bitor_assign(&mut self,rhs:$unsigned){*self=(*self)|rhs;}}
impl BitXor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn bitxor(self,rhs:Self)->Self{Self::require(self.get()^rhs.get())}}
impl BitXorAssign<Self> for NonZero<$unsigned> {#[inline] fn bitxor_assign(&mut self,rhs:Self){*self=(*self)^rhs;}}
impl BitXor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn bitxor(self,rhs:$unsigned)->Self{Self::require(self.get()^rhs)}}
impl BitXorAssign<$unsigned> for NonZero<$unsigned> {#[inline] fn bitxor_assign(&mut self,rhs:$unsigned){*self=(*self)^rhs;}}
impl Shl<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn shl(self,rhs:Self)->Self{Self::require(self.get()<<rhs.get())}}
impl ShlAssign<Self> for NonZero<$unsigned> {#[inline] fn shl_assign(&mut self,rhs:Self){*self=(*self)<<rhs;}}


impl Shr<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn shr(self,rhs:Self)->Self{Self::require(self.get()>>rhs.get())}}
impl ShrAssign<Self> for NonZero<$unsigned> {#[inline] fn shr_assign(&mut self,rhs:Self){*self=(*self)>>rhs;}}


impl Not for NonZero<$unsigned> {type Output=Self;#[inline] fn not(self)->Self{Self::require(!self.get())}}
impl Pow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn pow(self,rhs:u32)->Self{Self::require(self.get().pow(rhs))}}
impl CarryingAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn carrying_add(self,rhs:Self,carry:bool)->(Self,bool){let (value,flag)=CarryingAdd::carrying_add(self.get(),rhs.get(),carry);(Self::require(value),flag)}}
impl CarryingAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn carrying_add(self,rhs:$unsigned,carry:bool)->(Self,bool){let (value,flag)=CarryingAdd::carrying_add(self.get(),rhs,carry);(Self::require(value),flag)}}
impl CheckedAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_add(self,rhs:Self)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_add(self,rhs:$unsigned)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_add(self,rhs:Self)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs.get()))}}
impl StrictAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_add(self,rhs:$unsigned)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs))}}
impl UncheckedAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs.get()))}}}
impl UncheckedAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs))}}}
impl WrappingAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_add(self,rhs:Self)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs.get()))}}
impl WrappingAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_add(self,rhs:$unsigned)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs))}}
impl SaturatingAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_add(self,rhs:Self)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs.get()))}}
impl SaturatingAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_add(self,rhs:$unsigned)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs))}}
impl OverflowingAdd<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_add(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingAdd::overflowing_add(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingAdd<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_add(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingAdd::overflowing_add(self.get(),rhs);(Self::require(value),flag)}}
impl BorrowingSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:Self,borrow:bool)->(Self,bool){let (value,flag)=BorrowingSub::borrowing_sub(self.get(),rhs.get(),borrow);(Self::require(value),flag)}}
impl BorrowingSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:$unsigned,borrow:bool)->(Self,bool){let (value,flag)=BorrowingSub::borrowing_sub(self.get(),rhs,borrow);(Self::require(value),flag)}}
impl CheckedSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_sub(self,rhs:Self)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_sub(self,rhs:$unsigned)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_sub(self,rhs:Self)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs.get()))}}
impl StrictSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_sub(self,rhs:$unsigned)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs))}}
impl UncheckedSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs.get()))}}}
impl UncheckedSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs))}}}
impl WrappingSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:Self)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs.get()))}}
impl WrappingSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:$unsigned)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs))}}
impl SaturatingSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_sub(self,rhs:Self)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs.get()))}}
impl SaturatingSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_sub(self,rhs:$unsigned)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs))}}
impl OverflowingSub<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingSub::overflowing_sub(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingSub<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingSub::overflowing_sub(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedMul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_mul(self,rhs:Self)->Option<Self>{CheckedMul::checked_mul(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedMul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_mul(self,rhs:$unsigned)->Option<Self>{CheckedMul::checked_mul(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictMul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_mul(self,rhs:Self)->Self{Self::require(StrictMul::strict_mul(self.get(),rhs.get()))}}
impl StrictMul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_mul(self,rhs:$unsigned)->Self{Self::require(StrictMul::strict_mul(self.get(),rhs))}}
impl UncheckedMul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_mul(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedMul::unchecked_mul(self.get(),rhs.get()))}}}
impl UncheckedMul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_mul(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedMul::unchecked_mul(self.get(),rhs))}}}
impl WrappingMul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_mul(self,rhs:Self)->Self{Self::require(WrappingMul::wrapping_mul(self.get(),rhs.get()))}}
impl WrappingMul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_mul(self,rhs:$unsigned)->Self{Self::require(WrappingMul::wrapping_mul(self.get(),rhs))}}
impl SaturatingMul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_mul(self,rhs:Self)->Self{Self::require(SaturatingMul::saturating_mul(self.get(),rhs.get()))}}
impl SaturatingMul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_mul(self,rhs:$unsigned)->Self{Self::require(SaturatingMul::saturating_mul(self.get(),rhs))}}
impl OverflowingMul<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_mul(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingMul::overflowing_mul(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingMul<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_mul(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingMul::overflowing_mul(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedDiv<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div(self,rhs:Self)->Option<Self>{CheckedDiv::checked_div(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDiv<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div(self,rhs:$unsigned)->Option<Self>{CheckedDiv::checked_div(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictDiv<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div(self,rhs:Self)->Self{Self::require(StrictDiv::strict_div(self.get(),rhs.get()))}}
impl StrictDiv<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div(self,rhs:$unsigned)->Self{Self::require(StrictDiv::strict_div(self.get(),rhs))}}
impl UncheckedDiv<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDiv::unchecked_div(self.get(),rhs.get()))}}}
impl UncheckedDiv<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedDiv::unchecked_div(self.get(),rhs))}}}
impl WrappingDiv<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div(self,rhs:Self)->Self{Self::require(WrappingDiv::wrapping_div(self.get(),rhs.get()))}}
impl WrappingDiv<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div(self,rhs:$unsigned)->Self{Self::require(WrappingDiv::wrapping_div(self.get(),rhs))}}
impl SaturatingDiv<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div(self,rhs:Self)->Self{Self::require(SaturatingDiv::saturating_div(self.get(),rhs.get()))}}
impl SaturatingDiv<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div(self,rhs:$unsigned)->Self{Self::require(SaturatingDiv::saturating_div(self.get(),rhs))}}
impl OverflowingDiv<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDiv::overflowing_div(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDiv<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingDiv::overflowing_div(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedRem<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_rem(self,rhs:Self)->Option<Self>{CheckedRem::checked_rem(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedRem<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_rem(self,rhs:$unsigned)->Option<Self>{CheckedRem::checked_rem(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictRem<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_rem(self,rhs:Self)->Self{Self::require(StrictRem::strict_rem(self.get(),rhs.get()))}}
impl StrictRem<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_rem(self,rhs:$unsigned)->Self{Self::require(StrictRem::strict_rem(self.get(),rhs))}}
impl UncheckedRem<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_rem(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedRem::unchecked_rem(self.get(),rhs.get()))}}}
impl UncheckedRem<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_rem(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedRem::unchecked_rem(self.get(),rhs))}}}
impl WrappingRem<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_rem(self,rhs:Self)->Self{Self::require(WrappingRem::wrapping_rem(self.get(),rhs.get()))}}
impl WrappingRem<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_rem(self,rhs:$unsigned)->Self{Self::require(WrappingRem::wrapping_rem(self.get(),rhs))}}
impl OverflowingRem<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_rem(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingRem::overflowing_rem(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingRem<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_rem(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingRem::overflowing_rem(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedShl<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_shl(self,rhs:u32)->Option<Self>{CheckedShl::checked_shl(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictShl<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_shl(self,rhs:u32)->Self{Self::require(StrictShl::strict_shl(self.get(),rhs))}}
impl UncheckedShl<u32> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_shl(self,rhs:u32)->Self{unsafe{Self::assume(UncheckedShl::unchecked_shl(self.get(),rhs))}}}
impl WrappingShl<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_shl(self,rhs:u32)->Self{Self::require(WrappingShl::wrapping_shl(self.get(),rhs))}}
impl OverflowingShl<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_shl(self,rhs:u32)->(Self,bool){let (value,flag)=OverflowingShl::overflowing_shl(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedShr<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_shr(self,rhs:u32)->Option<Self>{CheckedShr::checked_shr(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictShr<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_shr(self,rhs:u32)->Self{Self::require(StrictShr::strict_shr(self.get(),rhs))}}
impl UncheckedShr<u32> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_shr(self,rhs:u32)->Self{unsafe{Self::assume(UncheckedShr::unchecked_shr(self.get(),rhs))}}}
impl WrappingShr<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_shr(self,rhs:u32)->Self{Self::require(WrappingShr::wrapping_shr(self.get(),rhs))}}
impl OverflowingShr<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_shr(self,rhs:u32)->(Self,bool){let (value,flag)=OverflowingShr::overflowing_shr(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedPow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_pow(self,rhs:u32)->Option<Self>{CheckedPow::checked_pow(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictPow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_pow(self,rhs:u32)->Self{Self::require(StrictPow::strict_pow(self.get(),rhs))}}
impl UncheckedPow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_pow(self,rhs:u32)->Self{unsafe{Self::assume(UncheckedPow::unchecked_pow(self.get(),rhs))}}}
impl WrappingPow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_pow(self,rhs:u32)->Self{Self::require(WrappingPow::wrapping_pow(self.get(),rhs))}}
impl SaturatingPow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_pow(self,rhs:u32)->Self{Self::require(SaturatingPow::saturating_pow(self.get(),rhs))}}
impl OverflowingPow<u32> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_pow(self,rhs:u32)->(Self,bool){let (value,flag)=OverflowingPow::overflowing_pow(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedNeg for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_neg(self)->Option<Self>{CheckedNeg::checked_neg(self.get()).and_then(|v|v.make_nonzero())}}
impl StrictNeg for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_neg(self)->Self{Self::require(StrictNeg::strict_neg(self.get()))}}
impl UncheckedNeg for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_neg(self)->Self{unsafe{Self::assume(UncheckedNeg::unchecked_neg(self.get()))}}}
impl WrappingNeg for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_neg(self)->Self{Self::require(WrappingNeg::wrapping_neg(self.get()))}}
impl SaturatingNeg for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_neg(self)->Self{Self::require(SaturatingNeg::saturating_neg(self.get()))}}
impl OverflowingNeg for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_neg(self)->(Self,bool){let (value,flag)=OverflowingNeg::overflowing_neg(self.get());(Self::require(value),flag)}}
impl CheckedDivEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_euclid(self,rhs:Self)->Option<Self>{CheckedDivEuclid::checked_div_euclid(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_euclid(self,rhs:$unsigned)->Option<Self>{CheckedDivEuclid::checked_div_euclid(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictDivEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_euclid(self,rhs:Self)->Self{Self::require(StrictDivEuclid::strict_div_euclid(self.get(),rhs.get()))}}
impl StrictDivEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_euclid(self,rhs:$unsigned)->Self{Self::require(StrictDivEuclid::strict_div_euclid(self.get(),rhs))}}
impl UncheckedDivEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_euclid(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivEuclid::unchecked_div_euclid(self.get(),rhs.get()))}}}
impl UncheckedDivEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_euclid(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedDivEuclid::unchecked_div_euclid(self.get(),rhs))}}}
impl WrappingDivEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_euclid(self,rhs:Self)->Self{Self::require(WrappingDivEuclid::wrapping_div_euclid(self.get(),rhs.get()))}}
impl WrappingDivEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_euclid(self,rhs:$unsigned)->Self{Self::require(WrappingDivEuclid::wrapping_div_euclid(self.get(),rhs))}}
impl OverflowingDivEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_euclid(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivEuclid::overflowing_div_euclid(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_euclid(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingDivEuclid::overflowing_div_euclid(self.get(),rhs);(Self::require(value),flag)}}
impl UncheckedDivRemEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_rem_euclid(self,rhs:Self)->(Self,Self){let (q,r)=unsafe{UncheckedDivRemEuclid::unchecked_div_rem_euclid(self.get(),rhs.get())};unsafe{(Self::assume(q),Self::assume(r))}}}
impl UncheckedDivRemEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_rem_euclid(self,rhs:$unsigned)->(Self,Self){let (q,r)=unsafe{UncheckedDivRemEuclid::unchecked_div_rem_euclid(self.get(),rhs)};unsafe{(Self::assume(q),Self::assume(r))}}}
impl CheckedRemEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_rem_euclid(self,rhs:Self)->Option<Self>{CheckedRemEuclid::checked_rem_euclid(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedRemEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_rem_euclid(self,rhs:$unsigned)->Option<Self>{CheckedRemEuclid::checked_rem_euclid(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictRemEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_rem_euclid(self,rhs:Self)->Self{Self::require(StrictRemEuclid::strict_rem_euclid(self.get(),rhs.get()))}}
impl StrictRemEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_rem_euclid(self,rhs:$unsigned)->Self{Self::require(StrictRemEuclid::strict_rem_euclid(self.get(),rhs))}}
impl UncheckedRemEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_rem_euclid(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedRemEuclid::unchecked_rem_euclid(self.get(),rhs.get()))}}}
impl UncheckedRemEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_rem_euclid(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedRemEuclid::unchecked_rem_euclid(self.get(),rhs))}}}
impl WrappingRemEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_rem_euclid(self,rhs:Self)->Self{Self::require(WrappingRemEuclid::wrapping_rem_euclid(self.get(),rhs.get()))}}
impl WrappingRemEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_rem_euclid(self,rhs:$unsigned)->Self{Self::require(WrappingRemEuclid::wrapping_rem_euclid(self.get(),rhs))}}
impl OverflowingRemEuclid<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_rem_euclid(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingRemEuclid::overflowing_rem_euclid(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingRemEuclid<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_rem_euclid(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingRemEuclid::overflowing_rem_euclid(self.get(),rhs);(Self::require(value),flag)}}
impl CheckedDivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_floor(self,rhs:Self)->Option<Self>{CheckedDivFloor::checked_div_floor(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_floor(self,rhs:$unsigned)->Option<Self>{CheckedDivFloor::checked_div_floor(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl DivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn div_floor(self,rhs:Self)->Self{Self::require(DivFloor::div_floor(self.get(),rhs.get()))}}
impl DivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn div_floor(self,rhs:$unsigned)->Self{Self::require(DivFloor::div_floor(self.get(),rhs))}}
impl StrictDivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_floor(self,rhs:Self)->Self{Self::require(StrictDivFloor::strict_div_floor(self.get(),rhs.get()))}}
impl StrictDivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_floor(self,rhs:$unsigned)->Self{Self::require(StrictDivFloor::strict_div_floor(self.get(),rhs))}}
impl UncheckedDivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_floor(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivFloor::unchecked_div_floor(self.get(),rhs.get()))}}}
impl UncheckedDivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_floor(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedDivFloor::unchecked_div_floor(self.get(),rhs))}}}
impl OverflowingDivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_floor(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivFloor::overflowing_div_floor(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_floor(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingDivFloor::overflowing_div_floor(self.get(),rhs);(Self::require(value),flag)}}
impl WrappingDivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_floor(self,rhs:Self)->Self{Self::require(WrappingDivFloor::wrapping_div_floor(self.get(),rhs.get()))}}
impl WrappingDivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_floor(self,rhs:$unsigned)->Self{Self::require(WrappingDivFloor::wrapping_div_floor(self.get(),rhs))}}
impl SaturatingDivFloor<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div_floor(self,rhs:Self)->Self{Self::require(SaturatingDivFloor::saturating_div_floor(self.get(),rhs.get()))}}
impl SaturatingDivFloor<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div_floor(self,rhs:$unsigned)->Self{Self::require(SaturatingDivFloor::saturating_div_floor(self.get(),rhs))}}
impl CheckedDivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_ceil(self,rhs:Self)->Option<Self>{CheckedDivCeil::checked_div_ceil(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_ceil(self,rhs:$unsigned)->Option<Self>{CheckedDivCeil::checked_div_ceil(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl DivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn div_ceil(self,rhs:Self)->Self{Self::require(DivCeil::div_ceil(self.get(),rhs.get()))}}
impl DivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn div_ceil(self,rhs:$unsigned)->Self{Self::require(DivCeil::div_ceil(self.get(),rhs))}}
impl StrictDivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_ceil(self,rhs:Self)->Self{Self::require(StrictDivCeil::strict_div_ceil(self.get(),rhs.get()))}}
impl StrictDivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_ceil(self,rhs:$unsigned)->Self{Self::require(StrictDivCeil::strict_div_ceil(self.get(),rhs))}}
impl UncheckedDivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_ceil(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivCeil::unchecked_div_ceil(self.get(),rhs.get()))}}}
impl UncheckedDivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_ceil(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedDivCeil::unchecked_div_ceil(self.get(),rhs))}}}
impl OverflowingDivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_ceil(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivCeil::overflowing_div_ceil(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_ceil(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingDivCeil::overflowing_div_ceil(self.get(),rhs);(Self::require(value),flag)}}
impl WrappingDivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_ceil(self,rhs:Self)->Self{Self::require(WrappingDivCeil::wrapping_div_ceil(self.get(),rhs.get()))}}
impl WrappingDivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_ceil(self,rhs:$unsigned)->Self{Self::require(WrappingDivCeil::wrapping_div_ceil(self.get(),rhs))}}
impl SaturatingDivCeil<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div_ceil(self,rhs:Self)->Self{Self::require(SaturatingDivCeil::saturating_div_ceil(self.get(),rhs.get()))}}
impl SaturatingDivCeil<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div_ceil(self,rhs:$unsigned)->Self{Self::require(SaturatingDivCeil::saturating_div_ceil(self.get(),rhs))}}
impl CheckedDivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_exact(self,rhs:Self)->Option<Self>{CheckedDivExact::checked_div_exact(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedDivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_div_exact(self,rhs:$unsigned)->Option<Self>{CheckedDivExact::checked_div_exact(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl DivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn div_exact(self,rhs:Self)->Self{Self::require(DivExact::div_exact(self.get(),rhs.get()))}}
impl DivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn div_exact(self,rhs:$unsigned)->Self{Self::require(DivExact::div_exact(self.get(),rhs))}}
impl StrictDivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_exact(self,rhs:Self)->Self{Self::require(StrictDivExact::strict_div_exact(self.get(),rhs.get()))}}
impl StrictDivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_div_exact(self,rhs:$unsigned)->Self{Self::require(StrictDivExact::strict_div_exact(self.get(),rhs))}}
impl UncheckedDivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_exact(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedDivExact::unchecked_div_exact(self.get(),rhs.get()))}}}
impl UncheckedDivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_div_exact(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedDivExact::unchecked_div_exact(self.get(),rhs))}}}
impl OverflowingDivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_exact(self,rhs:Self)->(Self,bool){let (value,flag)=OverflowingDivExact::overflowing_div_exact(self.get(),rhs.get());(Self::require(value),flag)}}
impl OverflowingDivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_div_exact(self,rhs:$unsigned)->(Self,bool){let (value,flag)=OverflowingDivExact::overflowing_div_exact(self.get(),rhs);(Self::require(value),flag)}}
impl WrappingDivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_exact(self,rhs:Self)->Self{Self::require(WrappingDivExact::wrapping_div_exact(self.get(),rhs.get()))}}
impl WrappingDivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_div_exact(self,rhs:$unsigned)->Self{Self::require(WrappingDivExact::wrapping_div_exact(self.get(),rhs))}}
impl SaturatingDivExact<Self> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div_exact(self,rhs:Self)->Self{Self::require(SaturatingDivExact::saturating_div_exact(self.get(),rhs.get()))}}
impl SaturatingDivExact<$unsigned> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_div_exact(self,rhs:$unsigned)->Self{Self::require(SaturatingDivExact::saturating_div_exact(self.get(),rhs))}}
impl BitCount for NonZero<$unsigned> {#[inline] fn count_ones(self)->u32{self.get().count_ones()}#[inline] fn count_zeros(self)->u32{self.get().count_zeros()}#[inline] fn leading_ones(self)->u32{self.get().leading_ones()}#[inline] fn leading_zeros(self)->u32{self.get().leading_zeros()}#[inline] fn trailing_ones(self)->u32{self.get().trailing_ones()}#[inline] fn trailing_zeros(self)->u32{self.get().trailing_zeros()}}
impl BitRotate for NonZero<$unsigned> {#[inline] fn rotate_left(self,count:u32)->Self{Self::require(self.get().rotate_left(count))} #[inline] fn rotate_right(self,count:u32)->Self{Self::require(self.get().rotate_right(count))}}
impl BitReverse for NonZero<$unsigned> {#[inline] fn reverse_bits(self)->Self{Self::require(self.get().reverse_bits())}}
impl ByteSwap for NonZero<$unsigned> {#[inline] fn swap_bytes(self)->Self{Self::require(self.get().swap_bytes())}}
impl Midpoint for NonZero<$unsigned> {#[inline] fn midpoint(self,rhs:Self)->Self{Self::require(self.get().midpoint(rhs.get()))}}
impl BitPositions for NonZero<$unsigned> {
 #[inline]
 fn highest_one(self)->Option<u32>{BitPositions::highest_one(self.get())}
 #[inline]
 fn lowest_one(self)->Option<u32>{BitPositions::lowest_one(self.get())}
 #[inline]
 fn isolate_highest_one(self)->Self{Self::require(BitPositions::isolate_highest_one(self.get()))}
 #[inline]
 fn isolate_lowest_one(self)->Self{Self::require(BitPositions::isolate_lowest_one(self.get()))}
 #[inline]
 fn bit_width(self)->u32{BitPositions::bit_width(self.get())}
}
impl UnboundedShift for NonZero<$unsigned> {#[inline] fn unbounded_shl(self,count:u32)->Self{Self::require(UnboundedShift::unbounded_shl(self.get(),count))} #[inline] fn unbounded_shr(self,count:u32)->Self{Self::require(UnboundedShift::unbounded_shr(self.get(),count))}}
impl ISqrt for NonZero<$unsigned> {#[inline] fn isqrt(self)->Self{Self::require(self.get().isqrt())}}
impl CheckedISqrt for NonZero<$unsigned> {#[inline] fn checked_isqrt(self)->Option<Self>{self.get().checked_isqrt().and_then(|v|v.make_nonzero())}}
impl NextMultipleOf for NonZero<$unsigned> { #[inline] fn next_multiple_of(self,rhs:Self)->Self{Self::require(NextMultipleOf::next_multiple_of(self.get(),rhs.get()))}}
impl CheckedNextMultipleOf for NonZero<$unsigned> { #[inline] fn checked_next_multiple_of(self,rhs:Self)->Option<Self>{CheckedNextMultipleOf::checked_next_multiple_of(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl UncheckedNextMultipleOf for NonZero<$unsigned> { #[inline] unsafe fn unchecked_next_multiple_of(self,rhs:Self)->Self{unsafe{Self::assume(UncheckedNextMultipleOf::unchecked_next_multiple_of(self.get(),rhs.get()))}}}

impl Euclid for NonZero<$unsigned> {
 #[inline]
 fn div_euclid(self,rhs:Self)->Self{Self::require(self.get().div_euclid(rhs.get()))}
 #[inline]
 fn rem_euclid(self,rhs:Self)->Self{Self::require(self.get().rem_euclid(rhs.get()))}
 #[inline]
 fn div_rem_euclid(self,rhs:Self)->(Self,Self){let(q,r)=Euclid::div_rem_euclid(self.get(),rhs.get());(Self::require(q),Self::require(r))}
}
impl AbsDiff for NonZero<$unsigned> {type Output=$unsigned;#[inline] fn abs_diff(self,rhs:Self)->$unsigned{self.get().abs_diff(rhs.get())}}
impl CarryingAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn carrying_add(self,rhs:NonZero<$unsigned>,carry:bool)->(Self,bool){let(v,f)=CarryingAdd::carrying_add(self.get(),rhs.get(),carry);(Self::require(v),f)}}
impl CarryingAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn carrying_add(self,rhs:$unsigned,carry:bool)->(Self,bool){let(v,f)=CarryingAdd::carrying_add(self.get(),rhs,carry);(Self::require(v),f)}}
impl CheckedAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn checked_add(self,rhs:NonZero<$unsigned>)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn checked_add(self,rhs:$unsigned)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn strict_add(self,rhs:NonZero<$unsigned>)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs.get()))}}
impl StrictAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn strict_add(self,rhs:$unsigned)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs))}}
impl UncheckedAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:NonZero<$unsigned>)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs.get()))}}}
impl UncheckedAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs))}}}
impl WrappingAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_add(self,rhs:NonZero<$unsigned>)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs.get()))}}
impl WrappingAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_add(self,rhs:$unsigned)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs))}}
impl SaturatingAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_add(self,rhs:NonZero<$unsigned>)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs.get()))}}
impl SaturatingAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_add(self,rhs:$unsigned)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs))}}
impl OverflowingAdd<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_add(self,rhs:NonZero<$unsigned>)->(Self,bool){let(v,f)=OverflowingAdd::overflowing_add(self.get(),rhs.get());(Self::require(v),f)}}
impl OverflowingAdd<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_add(self,rhs:$unsigned)->(Self,bool){let(v,f)=OverflowingAdd::overflowing_add(self.get(),rhs);(Self::require(v),f)}}
impl BorrowingSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:NonZero<$unsigned>,borrow:bool)->(Self,bool){let(v,f)=BorrowingSub::borrowing_sub(self.get(),rhs.get(),borrow);(Self::require(v),f)}}
impl BorrowingSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:$unsigned,borrow:bool)->(Self,bool){let(v,f)=BorrowingSub::borrowing_sub(self.get(),rhs,borrow);(Self::require(v),f)}}
impl CheckedSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn checked_sub(self,rhs:NonZero<$unsigned>)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn checked_sub(self,rhs:$unsigned)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn strict_sub(self,rhs:NonZero<$unsigned>)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs.get()))}}
impl StrictSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn strict_sub(self,rhs:$unsigned)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs))}}
impl UncheckedSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:NonZero<$unsigned>)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs.get()))}}}
impl UncheckedSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:$unsigned)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs))}}}
impl WrappingSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:NonZero<$unsigned>)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs.get()))}}
impl WrappingSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:$unsigned)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs))}}
impl SaturatingSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_sub(self,rhs:NonZero<$unsigned>)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs.get()))}}
impl SaturatingSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn saturating_sub(self,rhs:$unsigned)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs))}}
impl OverflowingSub<NonZero<$unsigned>> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:NonZero<$unsigned>)->(Self,bool){let(v,f)=OverflowingSub::overflowing_sub(self.get(),rhs.get());(Self::require(v),f)}}
impl OverflowingSub<$unsigned> for NonZero<$signed> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:$unsigned)->(Self,bool){let(v,f)=OverflowingSub::overflowing_sub(self.get(),rhs);(Self::require(v),f)}}
impl WideningMul for NonZero<$signed> {type Low=$unsigned;type High=$signed;#[inline] fn widening_mul(self,rhs:Self)->(Self::Low,Self::High){WideningMul::widening_mul(self.get(),rhs.get())}}
impl CarryingMul for NonZero<$signed> {type Low=$unsigned;type High=$signed;#[inline] fn carrying_mul(self,rhs:Self,carry:Self)->(Self::Low,Self::High){CarryingMul::carrying_mul(self.get(),rhs.get(),carry.get())}}
impl CarryingMulAdd for NonZero<$signed> {type Low=$unsigned;type High=$signed;#[inline] fn carrying_mul_add(self,rhs:Self,carry:Self,add:Self)->(Self::Low,Self::High){CarryingMulAdd::carrying_mul_add(self.get(),rhs.get(),carry.get(),add.get())}}
impl CarryingAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn carrying_add(self,rhs:NonZero<$signed>,carry:bool)->(Self,bool){let(v,f)=CarryingAdd::carrying_add(self.get(),rhs.get(),carry);(Self::require(v),f)}}
impl CarryingAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn carrying_add(self,rhs:$signed,carry:bool)->(Self,bool){let(v,f)=CarryingAdd::carrying_add(self.get(),rhs,carry);(Self::require(v),f)}}
impl CheckedAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_add(self,rhs:NonZero<$signed>)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_add(self,rhs:$signed)->Option<Self>{CheckedAdd::checked_add(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_add(self,rhs:NonZero<$signed>)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs.get()))}}
impl StrictAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_add(self,rhs:$signed)->Self{Self::require(StrictAdd::strict_add(self.get(),rhs))}}
impl UncheckedAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:NonZero<$signed>)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs.get()))}}}
impl UncheckedAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_add(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedAdd::unchecked_add(self.get(),rhs))}}}
impl WrappingAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_add(self,rhs:NonZero<$signed>)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs.get()))}}
impl WrappingAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_add(self,rhs:$signed)->Self{Self::require(WrappingAdd::wrapping_add(self.get(),rhs))}}
impl SaturatingAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_add(self,rhs:NonZero<$signed>)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs.get()))}}
impl SaturatingAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_add(self,rhs:$signed)->Self{Self::require(SaturatingAdd::saturating_add(self.get(),rhs))}}
impl OverflowingAdd<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_add(self,rhs:NonZero<$signed>)->(Self,bool){let(v,f)=OverflowingAdd::overflowing_add(self.get(),rhs.get());(Self::require(v),f)}}
impl OverflowingAdd<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_add(self,rhs:$signed)->(Self,bool){let(v,f)=OverflowingAdd::overflowing_add(self.get(),rhs);(Self::require(v),f)}}
impl BorrowingSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:NonZero<$signed>,borrow:bool)->(Self,bool){let(v,f)=BorrowingSub::borrowing_sub(self.get(),rhs.get(),borrow);(Self::require(v),f)}}
impl BorrowingSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn borrowing_sub(self,rhs:$signed,borrow:bool)->(Self,bool){let(v,f)=BorrowingSub::borrowing_sub(self.get(),rhs,borrow);(Self::require(v),f)}}
impl CheckedSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_sub(self,rhs:NonZero<$signed>)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs.get()).and_then(|v|v.make_nonzero())}}
impl CheckedSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn checked_sub(self,rhs:$signed)->Option<Self>{CheckedSub::checked_sub(self.get(),rhs).and_then(|v|v.make_nonzero())}}
impl StrictSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_sub(self,rhs:NonZero<$signed>)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs.get()))}}
impl StrictSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn strict_sub(self,rhs:$signed)->Self{Self::require(StrictSub::strict_sub(self.get(),rhs))}}
impl UncheckedSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:NonZero<$signed>)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs.get()))}}}
impl UncheckedSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_sub(self,rhs:$signed)->Self{unsafe{Self::assume(UncheckedSub::unchecked_sub(self.get(),rhs))}}}
impl WrappingSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:NonZero<$signed>)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs.get()))}}
impl WrappingSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn wrapping_sub(self,rhs:$signed)->Self{Self::require(WrappingSub::wrapping_sub(self.get(),rhs))}}
impl SaturatingSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_sub(self,rhs:NonZero<$signed>)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs.get()))}}
impl SaturatingSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn saturating_sub(self,rhs:$signed)->Self{Self::require(SaturatingSub::saturating_sub(self.get(),rhs))}}
impl OverflowingSub<NonZero<$signed>> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:NonZero<$signed>)->(Self,bool){let(v,f)=OverflowingSub::overflowing_sub(self.get(),rhs.get());(Self::require(v),f)}}
impl OverflowingSub<$signed> for NonZero<$unsigned> {type Output=Self;#[inline] fn overflowing_sub(self,rhs:$signed)->(Self,bool){let(v,f)=OverflowingSub::overflowing_sub(self.get(),rhs);(Self::require(v),f)}}
impl WideningMul for NonZero<$unsigned> {type Low=$unsigned;type High=$unsigned;#[inline] fn widening_mul(self,rhs:Self)->(Self::Low,Self::High){WideningMul::widening_mul(self.get(),rhs.get())}}
impl CarryingMul for NonZero<$unsigned> {type Low=$unsigned;type High=$unsigned;#[inline] fn carrying_mul(self,rhs:Self,carry:Self)->(Self::Low,Self::High){CarryingMul::carrying_mul(self.get(),rhs.get(),carry.get())}}
impl CarryingMulAdd for NonZero<$unsigned> {type Low=$unsigned;type High=$unsigned;#[inline] fn carrying_mul_add(self,rhs:Self,carry:Self,add:Self)->(Self::Low,Self::High){CarryingMulAdd::carrying_mul_add(self.get(),rhs.get(),carry.get(),add.get())}}

impl Neg for NonZero<$signed> {type Output=Self;#[inline] fn neg(self)->Self{Self::require(-self.get())}}
impl Signed for NonZero<$signed> {
 #[inline]
 fn sign(self)->bool{self.get()<0} #[inline] fn is_negative(self)->bool{self.get()<0} #[inline] fn is_positive(self)->bool{self.get()>0} #[inline] fn signum(self)->Self{Self::require(self.get().signum())}
}
impl Abs for NonZero<$signed> {#[inline] fn abs(self)->Self{Self::require(self.get().abs())}}
impl CheckedAbs for NonZero<$signed> {#[inline] fn checked_abs(self)->Option<Self>{self.get().checked_abs().and_then(|v|v.make_nonzero())}}
unsafe impl UncheckedAbs for NonZero<$signed> {#[inline] unsafe fn unchecked_abs(self)->Self{unsafe{Self::assume(UncheckedAbs::unchecked_abs(self.get()))}}}
impl WrappingAbs for NonZero<$signed> {#[inline] fn wrapping_abs(self)->Self{Self::require(self.get().wrapping_abs())}}
impl SaturatingAbs for NonZero<$signed> {#[inline] fn saturating_abs(self)->Self{Self::require(self.get().saturating_abs())}}
impl StrictAbs for NonZero<$signed> {#[inline] fn strict_abs(self)->Self{Self::require(StrictAbs::strict_abs(self.get()))}}
impl OverflowingAbs for NonZero<$signed> {#[inline] fn overflowing_abs(self)->(Self,bool){let(v,f)=self.get().overflowing_abs();(Self::require(v),f)}}
impl UnsignedAbs for NonZero<$signed> {type Output=NonZero<$unsigned>;#[inline] fn unsigned_abs(self)->Self::Output{NonZero::<$unsigned>::require(self.get().unsigned_abs())}}
impl ClampMagnitude for NonZero<$signed> {#[inline] fn clamp_magnitude(self,limit:Self)->Self{Self::require(ClampMagnitude::clamp_magnitude(self.get(),limit.get()))}}
impl UncheckedISqrt for NonZero<$signed> {#[inline] unsafe fn unchecked_isqrt(self)->Self{unsafe{Self::assume(UncheckedISqrt::unchecked_isqrt(self.get()))}}}
impl SignedInt for NonZero<$signed> {#[inline] fn cast_unsigned(self)->Self::Unsigned{NonZero::<$unsigned>::require(self.get().cast_unsigned())}}
impl Abs for NonZero<$unsigned> {#[inline] fn abs(self)->Self{self}}
impl UnsignedInt for NonZero<$unsigned> {
 type Signed=NonZero<$signed>;
 #[inline]
 fn cast_signed(self)->Self::Signed{NonZero::<$signed>::require(self.get().cast_signed())}
 #[inline]
 fn is_power_of_two(self)->bool{self.get().is_power_of_two()}



 #[inline]
 fn is_multiple_of(self,rhs:Self)->bool{self.get().is_multiple_of(rhs.get())}
}
impl Gcd for NonZero<$unsigned> {
 type Output=Self;
 #[inline]
 fn gcd(self,rhs:Self)->Self { Self::require(Gcd::gcd(self.get(),rhs.get())) }
}
impl CheckedLcm for NonZero<$unsigned> {
 type Output=Self;
 #[inline]
 fn checked_lcm(self,rhs:Self)->Option<Self> {
  CheckedLcm::checked_lcm(self.get(),rhs.get()).and_then(|value| value.make_nonzero())
 }
}
impl Lcm for NonZero<$unsigned> {
 type Output=Self;
 #[inline]
 fn lcm(self,rhs:Self)->Self { self.checked_lcm(rhs).expect("nonzero lcm overflow") }
}
impl ILog2 for NonZero<$unsigned> {#[inline] fn checked_ilog2(self)->Option<u32>{self.get().checked_ilog2()}}
impl ILog10 for NonZero<$unsigned> {#[inline] fn checked_ilog10(self)->Option<u32>{self.get().checked_ilog10()}}
impl ILog for NonZero<$unsigned> {#[inline] fn checked_ilog(self,base:Self)->Option<u32>{self.get().checked_ilog(base.get())}}
impl FunnelShift for NonZero<$unsigned> {
 #[inline]
 fn funnel_shl(self,right:Self,count:u32)->Self{Self::require(FunnelShift::funnel_shl(self.get(),right.get(),count))}
 #[inline]
 fn funnel_shr(self,right:Self,count:u32)->Self{Self::require(FunnelShift::funnel_shr(self.get(),right.get(),count))}
 #[inline]
 unsafe fn unchecked_funnel_shl(self,right:Self,count:u32)->Self{unsafe{Self::assume(FunnelShift::unchecked_funnel_shl(self.get(),right.get(),count))}}
 #[inline]
 unsafe fn unchecked_funnel_shr(self,right:Self,count:u32)->Self{unsafe{Self::assume(FunnelShift::unchecked_funnel_shr(self.get(),right.get(),count))}}
}
impl BitGatherScatter for NonZero<$unsigned> {
 #[inline]
 fn extract_bits(self,mask:Self)->Self{Self::require(BitGatherScatter::extract_bits(self.get(),mask.get()))}
 #[inline]
 fn deposit_bits(self,mask:Self)->Self{Self::require(BitGatherScatter::deposit_bits(self.get(),mask.get()))}
}
impl CarrylessMul for NonZero<$unsigned> {
 type High=$unsigned;
 #[inline]
 fn carryless_mul(self,rhs:Self)->Self{Self::require(CarrylessMul::carryless_mul(self.get(),rhs.get()))}
 #[inline]
 fn widening_carryless_mul(self,rhs:Self)->(Self,Self::High){let(l,h)=CarrylessMul::widening_carryless_mul(self.get(),rhs.get());(Self::require(l),h)}
 #[inline]
 fn carrying_carryless_mul(self,rhs:Self,carry:Self)->(Self,Self::High){let(l,h)=CarrylessMul::carrying_carryless_mul(self.get(),rhs.get(),carry.get());(Self::require(l),h)}
}
impl_nonzero_shift_counts!($signed;i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize);
impl_nonzero_shift_counts!($unsigned;i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize);
impl NextPowerOfTwo for NonZero<$unsigned> {type Output=Self; #[inline] fn next_power_of_two(self)->Self{Self::require(self.get().next_power_of_two())}}
impl CheckedNextPowerOfTwo for NonZero<$unsigned> {type Output=Self; #[inline] fn checked_next_power_of_two(self)->Option<Self>{self.get().checked_next_power_of_two().and_then(|v|v.make_nonzero())}}
impl WrappingNextPowerOfTwo for NonZero<$unsigned> {type Output=Self; #[inline] fn wrapping_next_power_of_two(self)->Self{Self::require(WrappingNextPowerOfTwo::wrapping_next_power_of_two(self.get()))}}
impl UncheckedNextPowerOfTwo for NonZero<$unsigned> {type Output=Self;#[inline] unsafe fn unchecked_next_power_of_two(self)->Self{unsafe{Self::assume(UncheckedNextPowerOfTwo::unchecked_next_power_of_two(self.get()))}}}
 )+};}
impl_nonzero!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize)
);
