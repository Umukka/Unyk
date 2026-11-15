# Approximation backends

All backends work with `no_std`, without a runtime `std` or libm dependency.
Criterion, libm references, and the measurement programs are development-only.
Ordinary math traits delegate to stable primitive methods when `std` provides
an equivalent; approximations stay explicitly selected through `approx` traits.

`PreciseApprox` selects larger polynomials. `CompactApprox` selects fewer terms.
Neither name guarantees a speedup over a platform's native math functions.

```rust
use unyk::{approx::{CompactApprox,ExpApproximation}};
let approximate = CompactApprox::exp_f32(0.5);
assert!((approximate - 1.6487213).abs() < 0.00001);
```

## Coverage and algorithms

| Capability | Methods | Types |
| --- | --- | --- |
| `Atan2Approximation` | `atan2` | f32, f64, optional f16/bf16 |
| `ActivationApproximation` | `tanh`, sigmoid | f32, f64, optional f16/bf16 |
| `SinCosApproximation` | `sin`, `cos`, `sin_cos`, `tan` | f32, f64, optional f16/bf16 |
| `LogApproximation` | `ln`, `log2`, `log10`, `ln_1p`, arbitrary-base `log` | f32, f64, optional f16/bf16 |
| `ExpApproximation` | `exp`, `exp2`, `exp_m1` | f32, f64, optional f16/bf16 |
| `RootApproximation` | `sqrt`, reciprocal sqrt, `cbrt`, `hypot` | f32, f64, optional f16/bf16 |
| `InverseTrigApproximation` | `atan`, `asin`, `acos` | f32, f64, optional f16/bf16 |
| `PowerApproximation` | floating exponent `pow` | f32, f64, optional f16/bf16 |

Exponential evaluation reduces to a remainder near zero, evaluates a degree-nine
(precise) or degree-five (compact) Taylor polynomial, and scales by a power of
two. `exp_m1` evaluates its polynomial directly near zero to avoid cancellation
and preserve signed zero. NaNs propagate; exp/exp2 map negative infinity to zero
and positive infinity to infinity. Finite results may overflow or underflow at
slightly different inputs than correctly rounded functions.

Binary32 exponentials use binary32 arithmetic, including final scaling. Half
exponentials evaluate in binary32 then round to their output type. Approximate logarithms now
use binary32 for f32 and half entry points. The ordinary accurate f32 logarithm
retains its binary64 evaluation in the reliable backend. Roots, inverse trig,
and power also use binary32 for f32 and half, avoiding software double arithmetic
on processors with only binary32 hardware. Trig/activation kernels
use their selected scalar arithmetic, including half arithmetic.

Trig evaluates only the polynomial needed for standalone sine or cosine. Joint
`sin_cos` shares reduction and evaluates both polynomials. Explicit coefficient
counts avoid evaluating padded trailing zeros. Three-part pi/2 constants are
retained through reduction instead of being collapsed into one rounded number.

## Input ranges and accuracy

The checked-in [accuracy CSV](measurements/approx-accuracy.csv) records 20,001
uniformly spaced samples per row, using libm 0.2.16 as reference. Inputs are
rounded to the tested scalar type before evaluating both implementations.
Measurements are observations on a grid, not proven worst-case bounds or ULP
guarantees. Relative error near trigonometric zeros is not a useful metric;
use absolute error there. Activation saturation may produce a relative error
of one in a sigmoid tail even when absolute error is small.

Representative measured maxima (rounded upward):

| Operation / sampled interval | Precise f64 | Compact f64 | Metric |
| --- | ---: | ---: | --- |
| sin/cos, [-10,000, 10,000] | 3e-16 | 2e-9 | absolute |
| exp, [-80, 80] | 1e-11 | 3.3e-6 | relative |
| exp2, [-120, 120] | 1e-11 | 3.3e-6 | relative |
| exp_m1, [-0.3, 0.3] | 6.2e-12 | 3.8e-6 | relative |

For f32, sampled sin/cos absolute error is below 8e-8 on [-pi, pi], 3.8e-6 on
[-100, 100], and 2.8e-4 on [-10,000, 10,000], for both backends. Sampled precise
f32 exponential relative errors on the listed intervals are below 1.2e-7;
compact errors are below 3.8e-6. See the CSV for half results and other families.

Use trig approximations for bounded angles. f32 and half switch to period
reduction beyond magnitude 8192; f64 switches at `max_argument` (default 1e15).
These thresholds are implementation safeguards, not accuracy guarantees.
Floating remainder by a rounded period loses phase for large arguments. The
CSV deliberately includes large-angle rows to expose that degradation. Use
ordinary trig traits when full-range reduction accuracy matters.

Custom parameter structs must provide meaningful coefficients and finite,
positive reduction constants/saturation thresholds. Term counts are clamped to
the coefficient-array lengths. Existing custom struct literals need the new
term-count fields, or can use struct-update syntax with a built-in preset.

## Reproducing measurements

From the workspace root:

```sh
# Benchmark the library's no_std paths in a std host harness.
cargo bench -p unyk --no-default-features --bench approximations
# Compare ordinary trait delegation under std.
cargo bench -p unyk --features std --bench approximations
# Save and compare a local baseline (same machine/configuration).
cargo bench -p unyk --no-default-features --bench approximations -- --save-baseline local
# Numerical errors are reported separately from timing.
cargo run -p unyk --release --features half --example approx_accuracy
# Inspect optimized, monomorphized standalone and joint trig wrappers.
cargo rustc -p unyk --release --no-default-features --example approx_codegen -- --emit=asm
```

Criterion uses 256 varied inputs per iteration, black-boxes inputs and outputs,
and reports throughput. `native` calls host primitive math, `libm` calls the
reference dependency, and `unyk` calls the ordinary Unyk trait. Identical domains
and loops are used across backends. Half conversions are outside current timing
coverage; no half performance claim is made.

The checked-in [timing CSV](measurements/approx-timings.csv) contains exploratory
runs on this shared x86_64 host with Rust 1.99.1, release optimization, no library
features, 20 samples, 100 ms warm-up, and 250 ms measurement. `before` predates
the trig changes, `optimized` follows them, and `final` uses binary32 exponential
scaling. The archived optimized runs used 1,000 bootstrap resamples; the harness now
uses 10,000. These short runs had substantial host variability and are not suitable
for claiming statistically established speedups. In particular, native methods
were faster for several groups. Compare against `unyk` to assess the accurate
no_std implementation, and rerun on your actual target before selecting a backend.

Assembly inspection confirmed compact sine has fewer multiply sites and that
standalone sine branches between the sine/cosine polynomial paths; joint
sin_cos evaluates both. Static instruction counts are not execution-time
measurements. Forced inlining of private kernels allows constant parameter
propagation and eliminates the observed per-call parameter-table copy.

The separate [coverage timing CSV](measurements/approx-coverage-timings.csv)
records the new binary32 log, sqrt, cbrt, asin, and power groups under the same
host settings, using 10,000 bootstrap resamples. Native sqrt is faster than both
approximation backends on this host; compact variants are not uniformly faster
than native or libm. These measurements do not imply embedded speedups.

Run embedded benchmarks using your target's timer/cycle counter; Criterion's
host harness does not measure embedded execution. No algorithm automatically
switches to native methods based on timings from a different machine.

## Roots, inverse trig, and power

Roots use exponent-bit seeds followed by Newton refinement: three steps for
precise reciprocal sqrt, one for compact; cube root uses one additional step.
Subnormals are normalized before refinement. Hypot scales its inputs before
squaring, and infinity takes precedence over NaN. These algorithms can be slower
than hardware sqrt; select them using measurements on the intended processor.

Inverse trig composes the backend atan2 and sqrt. It inherits atan2 error even
for the precise backend: measured maximum absolute errors are about 0.00151
radians for precise and 0.00492 radians for compact on [-1, 1] for asin/acos.
Tan divides the joint sine/cosine result; errors grow without bound near poles.
The sampled tan interval is [-1.4, 1.4], away from those poles.

Power composes the selected logarithm and exponential. Negative finite bases
require an integer exponent, and odd exponents preserve signed zero/infinity.
Error grows with the exponent and near overflow/underflow, so no global relative
error bound applies. For x in [0.1, 10] with exponent 2.5, sampled f32 relative
errors are below 6.4e-7 (precise) and 3.5e-6 (compact). The accuracy CSV contains
the corresponding root and inverse-trig measurements. Half methods round these
binary32 results and can overflow earlier than f32.

## Bare-metal code generation

From the workspace root, with the target installed:

```sh
sh scripts/check-math-embedded.sh
# Another installed target:
MATH_EMBEDDED_TARGET=thumbv7em-none-eabihf sh scripts/check-math-embedded.sh
```

The script builds only the no_std library, then compiles exported f32 wrappers
without Criterion or other host-only dev dependencies. Assembly is written to
`target/<target>/release/embedded_codegen.s`. Inspect those wrappers or invoke
them from a hardware cycle-counter harness with varying inputs and consumed
outputs. The default aarch64-unknown-none build was checked with Rust 1.99.1
(using --ignore-rust-version locally); its log, exp, root, and power wrappers
contain no binary64 floating arithmetic. This verifies generated arithmetic,
not execution time or soft-float performance. No embedded hardware timings have
been collected. The declared Rust minimum and CI toolchain are now 1.100.
