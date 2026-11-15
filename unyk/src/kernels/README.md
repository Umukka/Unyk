# Adapted numerical kernels

Selected binary32 and binary64 routines from rust-lang/libm 0.2.16: https://github.com/rust-lang/libm/tree/v0.2.16/src/math

See LICENSE.txt for libm's MIT license and additional upstream notices.

`pow` and `powf` retain the upstream split-logarithm and compensated product
algorithm. The binary32 `scalbnf` helper scales in binary64, then rounds once
back to binary32. Original copyright and permission notices are retained.
