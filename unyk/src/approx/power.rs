//! Reduced-argument polynomial kernels for approximate exponentiation.

/// Generates power approximation kernels with integer-exponent and special-value handling.
macro_rules! power {
    ($name:ident,$ty:ty,$bits:ty,$fraction:literal,$bias:literal,$sign:expr,$expmask:expr) => {
        #[inline(always)]
        pub(super) fn $name(
            x: $ty,
            y: $ty,
            ln: impl Fn($ty) -> $ty,
            exp: impl Fn($ty) -> $ty,
        ) -> $ty {
            if y == 0.0 || x == 1.0 {
                return 1.0;
            }
            if y.is_nan() {
                return y;
            }
            if x.is_nan() {
                return x;
            }
            let a = x.abs();
            if y.is_infinite() {
                if a == 1.0 {
                    return 1.0;
                }
                return if (a > 1.0) == (y > 0.0) {
                    <$ty>::INFINITY
                } else {
                    0.0
                };
            }
            let bits = y.to_bits() & !($sign as $bits);
            let e = ((bits >> $fraction) & ($expmask as $bits)) as i32 - $bias;
            let parity = if y == 0.0 {
                Some(false)
            } else if e < 0 {
                None
            } else if e > $fraction {
                Some(false)
            } else {
                let fraction_mask = ((1 as $bits) << $fraction) - 1;
                let significand = (bits & fraction_mask) | ((1 as $bits) << $fraction);
                let shift = $fraction - e;
                if significand & (((1 as $bits) << shift) - 1) != 0 {
                    None
                } else {
                    Some((significand >> shift) & 1 != 0)
                }
            };
            let negative = x.is_sign_negative() && parity == Some(true);
            let signed = |v: $ty| if negative { -v } else { v };
            if a == 0.0 {
                return signed(if y > 0.0 { 0.0 } else { <$ty>::INFINITY });
            }
            if a.is_infinite() {
                return signed(if y > 0.0 { <$ty>::INFINITY } else { 0.0 });
            }
            if x < 0.0 && parity.is_none() {
                return <$ty>::NAN;
            }
            if a == 1.0 {
                return signed(1.0);
            }
            if y == 1.0 {
                return x;
            }
            if y == -1.0 {
                return 1.0 / x;
            }
            signed(exp(y * ln(a)))
        }
    };
}
power!(pow_f32, f32, u32, 23, 127, 0x80000000u32, 255u32);
power!(pow_f64, f64, u64, 52, 1023, 0x8000000000000000u64, 2047u64);
