//! OpenCL C's maths functions that Metal's own library has not, computed with `float` additions,
//! subtractions, multiplications and divisions, one square root and integer operations.
//!
//! Each polynomial's coefficients are a minimax fit made for this file (Remez's exchange, in
//! `double`), whose error its constant states relative to the function's result. The reductions are
//! the textbook ones: an argument is brought into the polynomial's range by operations that round
//! nothing, or whose rounding is carried along in a second `float`.
//!
//! Nothing here subtracts `u - c` where `u` is a sum with `c`: what `u = a + c` rounded away is
//! written `a + (c - u)`, not `a - (u - c)`, which is the same value from as many operations.
//! Mesa's compiler makes that outer subtraction the addition of a negation, and Apple's gives a
//! negation every fast-maths licence even where its statement forbids them. So KosmicKrisp takes
//! `-(u - c)` for `-a` and answers 0, whatever `NoContraction` the operations carry.

use super::words::{Machine, Real, Truth, Whole};
use std::f32::consts::{FRAC_1_PI, LN_2};

const INFINITY: u32 = 0x7f80_0000;
const NAN: u32 = 0x7fc0_0000;
const SIGN: u32 = 0x8000_0000;
const ONE: u32 = 0x3f80_0000;
/// The bits of the square root of a half, from which a significand is taken as a power of two's
/// distance: `m` in [sqrt(1/2), sqrt(2)).
const ROOT_HALF: u32 = 0x3f35_04f3;

/// `ln 2` in two parts: the first of 16 bits, so its product with an exponent is exact.
const LN2: [f32; 2] = [0.693_145_75, 1.428_606_8e-6];

/// `(atan(t) / t - 1) / t^2` in `t^2`, `t` to `tan(pi / 8)`: 7e-10.
const ATAN: [f32; 5] = [
    -0.333_333_16,
    0.199_984_83,
    -0.142_437_38,
    0.105_951_4,
    -0.060_811_557,
];
/// `(asin(s) / s - 1) / s^2` in `s^2`, `s` to 1/2: 3e-10.
const ASIN: [f32; 6] = [
    0.166_666_6,
    0.075_005_12,
    0.044_515_47,
    0.031_819_824,
    0.014_393_782,
    0.037_578_19,
];
/// `(expm1(r) - r) / r^2` in `r`, `r` to `ln 2 / 2` either way: 2.4e-10.
const EXPM1: [f32; 6] = [
    0.5,
    0.166_666_67,
    0.041_666_35,
    0.008_333_272,
    0.001_394_120_6,
    0.000_199_144_5,
];
/// `2 (atanh(s) / s - 1) / s^2` in `s^2`, `s` to `3 - 2 sqrt(2)`: 5e-12.
const LOG: [f32; 4] = [0.666_666_6, 0.400_003_4, 0.285_369_2, 0.235_899_9];
/// `(2^f - 1) / f` in `f`, `f` to 1/2 either way: 3.7e-9.
const EXP2: [f32; 6] = [
    0.693_147_24,
    0.240_226_5,
    0.055_502_962,
    0.009_618_03,
    0.001_341_030_8,
    0.000_154_699_97,
];
/// `erf(x) / x - 1` in `x^2`, `x^2` to 0.8: 2.7e-10.
const ERF: [f32; 7] = [
    0.128_379_17,
    -0.376_126_35,
    0.112_837_195,
    -0.026_860_766,
    0.005_204_533_7,
    -0.000_818_374_45,
    8.549_393e-5,
];
/// `ln(erfc(x) e^(x^2) / t)` in `t = 1 / (1 + x / 2)`, `x` from 0 to 10.2: 4.6e-8.
const ERFC: [f32; 10] = [
    -1.265_446_4,
    0.998_591_66,
    0.387_057_2,
    0.032_341_328,
    0.008_601_513,
    -0.095_177_3,
    -0.677_135_65,
    1.141_683_3,
    -0.674_191_4,
    0.143_675_7,
];
/// `lgamma(2 + y) / y` in `y`, `y` to 1/2 either way: 2.7e-10.
const LGAMMA: [f32; 10] = [
    0.422_784_33,
    0.322_467_03,
    -0.067_352_28,
    0.020_580_735,
    -0.007_386_158_7,
    0.002_891_732_6,
    -0.001_185_959_3,
    0.000_501_516_5,
    -0.000_253_618_5,
    0.000_122_364_45,
];
/// `1 / tgamma(3/2 + y)` in `y`, `y` to 1/2 either way: 1e-9.
const RGAMMA: [f32; 9] = [
    std::f32::consts::FRAC_2_SQRT_PI,
    -0.041_174_546,
    -0.526_654_5,
    0.175_103_11,
    0.050_967_343,
    -0.042_170_696,
    0.006_608_292,
    0.002_203_913_2,
    -0.001_092_405_9,
];
/// `(sin(pi r) / r - pi) / r^2` in `r^2`, `r` to 1/2: 5e-11.
const SINPI: [f32; 5] = [
    -5.167_712_7,
    2.550_163_5,
    -0.599_253_06,
    0.082_052_074,
    -0.007_028_253,
];

/// `|x|` of a value whose magnitude's bits are `a`.
fn plain<M: Machine>(a: Whole<'_, M>) -> Real<'_, M> {
    a.real()
}

/// `|v|` with the sign bit `sign`.
fn signed<'m, M: Machine>(v: Real<'m, M>, sign: Whole<'m, M>) -> Real<'m, M> {
    (v.bits() | sign).real()
}

/// Whether the value whose magnitude's bits are `a` is a NaN.
fn nan<M: Machine>(a: Whole<'_, M>) -> Truth<'_, M> {
    a.over(INFINITY)
}

/// `v`, or a NaN where `c`.
fn or_nan<'m, M: Machine>(c: Truth<'m, M>, v: Real<'m, M>) -> Real<'m, M> {
    c.pick(v.constant(f32::from_bits(NAN)), v)
}

/// `atan(t)` for `t` from 0 to 1, over pi.
fn atan_over_pi<'m, M: Machine>(t: Real<'m, M>) -> Real<'m, M> {
    let steep = t.bits().over(0x3ed4_13cd);
    let u = steep.pick((t - 1.0) / (t + 1.0), t);
    let z = u * u;
    let part = (u + u * (z * z.polynomial(&ATAN))) * FRAC_1_PI;
    steep.pick(part + 0.25, part)
}

pub(super) fn atanpi<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let over = a.over(ONE);
    let t = over.pick(x.constant(1.0) / plain(a), plain(a));
    let part = atan_over_pi(t);
    let part = over.pick(x.constant(0.5) - part, part);
    or_nan(nan(a), signed(part, x.sign()))
}

pub(super) fn atan2pi<'m, M: Machine>(y: Real<'m, M>, x: Real<'m, M>) -> Real<'m, M> {
    let (a, b) = (y.magnitude(), x.magnitude());
    let steep = a.exceeds(b);
    let (high, low) = (steep.choose(a, b), steep.choose(b, a));
    // Neither operand is divided at an extreme of the range, where a device may flush.
    let by = high.over(0x5f80_0000).pick(
        x.constant(f32::from_bits(0x1f80_0000)),
        (high.under(0x1f80_0000)).pick(x.constant(f32::from_bits(0x5f80_0000)), x.constant(1.0)),
    );
    let t = (plain(low) * by) / (plain(high) * by);
    let t = low.eq(0).pick(x.constant(0.0), t);
    let t = low.eq(INFINITY).pick(x.constant(1.0), t);
    let part = atan_over_pi(t);
    let part = steep.pick(x.constant(0.5) - part, part);
    let part = x.sign().eq(0).pick(part, x.constant(1.0) - part);
    or_nan(nan(a) | nan(b), signed(part, y.sign()))
}

/// `asin(s)` over pi for `s` from 0 to 1/2, `z` its square.
fn asin_over_pi<'m, M: Machine>(s: Real<'m, M>, z: Real<'m, M>) -> Real<'m, M> {
    (s + s * (z * z.polynomial(&ASIN))) * FRAC_1_PI
}

/// `asin(|x|)` over pi below a half, and else `asin(sqrt((1 - |x|) / 2))` over pi; and which.
fn arc<'m, M: Machine>(x: Real<'m, M>) -> (Real<'m, M>, Truth<'m, M>) {
    let a = x.magnitude();
    let small = a.under(0x3f00_0000);
    let of = plain(a);
    let half = (x.constant(1.0) - of) * 0.5;
    let half = a.over(ONE).pick(x.constant(0.0), half);
    let z = small.pick(of * of, half);
    let s = small.pick(of, half.sqrt());
    (asin_over_pi(s, z), small)
}

pub(super) fn asinpi<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let (part, small) = arc(x);
    let part = small.pick(part, x.constant(0.5) - part * 2.0);
    or_nan(x.magnitude().over(ONE), signed(part, x.sign()))
}

pub(super) fn acospi<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let (part, small) = arc(x);
    let positive = x.sign().eq(0);
    let near = x.constant(0.5) - signed(part, x.sign());
    let far = positive.pick(part * 2.0, x.constant(1.0) - part * 2.0);
    or_nan(x.magnitude().over(ONE), small.pick(near, far))
}

/// `2^k` of `k` in two's complement, from -126 to 127.
fn power<'m, M: Machine>(k: Whole<'m, M>) -> Real<'m, M> {
    ((k + 127) << 23).real()
}

/// `e^(high + low)` of a sum from -104 to 88: `high` is exact, and `low` far below 2^22.
fn exponential<'m, M: Machine>(high: Real<'m, M>, low: Real<'m, M>) -> Real<'m, M> {
    let (n, k) = ((high + low) * std::f32::consts::LOG2_E).nearest();
    let r = (high - n * LN2[0]) + (low - n * LN2[1]);
    let e = (r + r * (r * r.polynomial(&EXPM1))) + 1.0;
    // `k + 512` is positive, so its half rounds down.
    let half = ((k + 512) >> 1) - 256;
    e * power(half) * power(k - half)
}

pub(super) fn expm1<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let negative = x.sign().eq(SIGN);
    // Past 88.72 the result is infinite, and below -18 it is -1.
    let held = (negative & a.over(0x4190_0000)).pick(x.constant(-18.0), x);
    let held = a.over(0x42b1_7217).pick(held.constant(-18.0), held);
    let (n, k) = (held * std::f32::consts::LOG2_E).nearest();
    let r = (held - n * LN2[0]) - n * LN2[1];
    let p = r + r * (r * r.polynomial(&EXPM1));
    // `2^k (1 + p) - 1`, with `2^(k - 1)`, as `2^k` can be past the largest `float`.
    let half = power(k - 1);
    let value = (p * half + (half - 0.5)) * 2.0;
    let value = a.over(0x42b1_7217).pick(
        negative.pick(x.constant(-1.0), x.constant(f32::INFINITY)),
        value,
    );
    let value = a.under(0x3300_0000).pick(x, value);
    or_nan(nan(a), value)
}

/// `ln(u + c)` for a finite, normal, positive `u` whose bits are `bits`, `c` over `u` given.
fn logarithm<'m, M: Machine>(bits: Whole<'m, M>, c: Real<'m, M>) -> Real<'m, M> {
    let (k, m) = parted(bits);
    let k = k.signed();
    let f = m - 1.0;
    let s = f / (f + 2.0);
    let z = s * s;
    let square = f * f * 0.5;
    let rest = s * (square + z * z.polynomial(&LOG)) + (k * LN2[1] + c);
    k * LN2[0] - ((square - rest) - f)
}

/// `k` and `m` of the positive, normal `float` of these bits, which is `m 2^k`, `m` in
/// [sqrt(1/2), sqrt(2)).
fn parted<'m, M: Machine>(bits: Whole<'m, M>) -> (Whole<'m, M>, Real<'m, M>) {
    let moved = bits + (ONE - ROOT_HALF);
    let m = (moved & 0x007f_ffff) + ROOT_HALF;
    ((moved >> 23) - 127, m.real())
}

/// The bits of the magnitude `a` with its denormals made normal, and what that took from the
/// exponent.
fn normal<'m, M: Machine>(a: Whole<'m, M>) -> (Whole<'m, M>, Whole<'m, M>) {
    let small = a.under(0x0080_0000);
    let grown = a.unsigned().bits();
    (
        small.choose(grown, a),
        small.choose(a.constant(149), a.constant(0)),
    )
}

pub(super) fn log1p<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let u = x + 1.0;
    // What the addition rounded away.
    let lost = a.under(ONE).pick(x + (x.constant(1.0) - u), (x - u) + 1.0);
    let value = logarithm(u.bits(), lost / u);
    // Below 2^-12, the series' first two terms.
    let value = a.under(0x3980_0000).pick(x - x * x * 0.5, value);
    let value = x.bits().eq(INFINITY).pick(x, value);
    let value = (x.bits().eq(SIGN | ONE)).pick(x.constant(f32::NEG_INFINITY), value);
    or_nan(nan(a) | x.bits().over(SIGN | ONE), value)
}

pub(super) fn logb<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let (bits, grown) = normal(a);
    let value = ((bits >> 23) - 127 - grown).signed();
    let value = a.eq(0).pick(x.constant(f32::NEG_INFINITY), value);
    let value = a.eq(INFINITY).pick(x.constant(f32::INFINITY), value);
    or_nan(nan(a), value)
}

pub(super) fn cbrt<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let (bits, grown) = normal(a);
    // The exponent is `3 q + e`, `e` below 3, and `m` in [1, 8).
    let exponent = (bits >> 23) - 127 - grown + 384;
    let q = exponent / 3;
    let m = (((exponent - q * 3 + 127) << 23) | (bits & 0x007f_ffff)).real();
    let mut t = (m.bits() / 3 + 0x2a51_19f2).real();
    for _ in 0..2 {
        let cube = t * t * t;
        t = t * ((cube + (m + m)) / ((cube + cube) + m));
    }
    // The square of 12 bits is exact, and so is what its product with them leaves of `m`.
    let t = t.head();
    let square = t * t;
    let head = square.head();
    let left = (m - head * t) - (square - head) * t;
    let cube = square * t;
    let t = t + t * (left / ((cube + cube) + m));
    let value = (t.bits() + ((q - 128) << 23)).real();
    let value = (a.eq(0) | a.over(INFINITY - 1)).pick(plain(a), value);
    or_nan(nan(a), signed(value, x.sign()))
}

pub(super) fn hypot<'m, M: Machine>(x: Real<'m, M>, y: Real<'m, M>) -> Real<'m, M> {
    let (a, b) = (x.magnitude(), y.magnitude());
    let more = a.exceeds(b);
    let (high, low) = (more.choose(a, b), more.choose(b, a));
    // Neither square that counts beside the other may pass the largest `float` or be flushed.
    let (large, small) = (high.over(0x5e80_0000), high.under(0x2600_0000));
    let scale = |down: u32, up: u32| {
        let (down, up) = (f32::from_bits(down), f32::from_bits(up));
        let up = small.pick(x.constant(up), x.constant(1.0));
        large.pick(x.constant(down), up)
    };
    // By 2^-66 or 2^100, and back.
    let by = scale(0x1e80_0000, 0x7180_0000);
    let (p, q) = (plain(high) * by, plain(low) * by);
    let value = (p * p + q * q).sqrt() * scale(0x6080_0000, 0x0d80_0000);
    let value = or_nan(nan(a) | nan(b), value);
    (a.eq(INFINITY) | b.eq(INFINITY)).pick(x.constant(f32::INFINITY), value)
}

/// `erfc` of the magnitude whose bits are `a`.
fn erfc_beyond<'m, M: Machine>(a: Whole<'m, M>) -> Real<'m, M> {
    // Past 10.1 the result is less than the least `float`.
    let x = a
        .over(0x4121_999a)
        .choose(a.constant(0x4121_999a), a)
        .real();
    let t = x.constant(1.0) / (x * 0.5 + 1.0);
    let head = x.head();
    let low = t.polynomial(&ERFC) - (x - head) * (x + head);
    t * exponential(-(head * head), low)
}

/// `erf` of a value whose magnitude is below 0.875.
fn erf_within<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let z = x * x;
    // Below 2^-12 the first term alone: near the least `float`, a device may flush the others.
    let tiny = x.magnitude().under(0x3980_0000);
    tiny.pick(
        x * std::f32::consts::FRAC_2_SQRT_PI,
        x + x * z.polynomial(&ERF),
    )
}

pub(super) fn erf<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let beyond = x.constant(1.0) - erfc_beyond(a);
    let value = a.under(0x3f60_0000).pick(erf_within(plain(a)), beyond);
    or_nan(nan(a), signed(value, x.sign()))
}

pub(super) fn erfc<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    let part = erfc_beyond(a);
    let value = x.sign().eq(0).pick(part, x.constant(2.0) - part);
    let within = x.constant(1.0) - erf_within(x);
    let value = a.under(0x3f00_0000).pick(within, value);
    or_nan(nan(a), value)
}

/// The largest integer not above `x`, a magnitude below 2^22: as a `float` and in two's
/// complement.
fn floor<'m, M: Machine>(x: Real<'m, M>) -> (Real<'m, M>, Whole<'m, M>) {
    let (n, k) = x.nearest();
    let k = x.below(n).choose(k - 1, k);
    (k.signed(), k)
}

/// `from` times `first + i step` for each `i` below `count`.
fn product<'m, M: Machine>(
    from: Real<'m, M>,
    count: Whole<'m, M>,
    first: Real<'m, M>,
    step: Real<'m, M>,
) -> Real<'m, M> {
    let [all] = count.times([from.bits()], |i, [all]| {
        let factor = first + i.unsigned() * step;
        [(all.real() * factor).bits()]
    });
    all.real()
}

pub(super) fn tgamma<'m, M: Machine>(x: Real<'m, M>) -> Real<'m, M> {
    let a = x.magnitude();
    // Past 35.04 the result is infinite, and below -46 it is less than the least `float`.
    let held = a.over(0x4238_0000).pick(x.constant(1.0), x);
    let (whole, n) = floor(held);
    // Down from 2 on by `n - 1` factors, or up from below 1 by `1 - n`.
    let down = (n - 2).negative();
    let count = down.choose(n.constant(1) - n, n - 1);
    let first = down.pick(held, held - 1.0);
    let step = down.pick(x.constant(1.0), x.constant(-1.0));
    // The product alone can pass the largest `float` where the result does not.
    let part = (count.over(9)).pick(x.constant(1.0 / 16_777_216.0), x.constant(1.0));
    let product = product(part, count, first, step);
    let y = (held - whole) - 0.5;
    let reciprocal = y.polynomial(&RGAMMA);
    let value = down.pick(part / (product * reciprocal), (product / reciprocal) / part);
    let negative = x.sign().eq(SIGN);
    let whole = held.bits().same(whole.bits());
    let value = or_nan(negative & whole, value);
    let vast = negative.pick(x.constant(0.0), x.constant(f32::INFINITY));
    let value = a.over(0x4238_0000).pick(vast, value);
    let value = or_nan(x.bits().over(SIGN | 0x4affffff), value);
    let value = a
        .eq(0)
        .pick(signed(x.constant(f32::INFINITY), x.sign()), value);
    or_nan(nan(a), value)
}

/// `lgamma(x)`, and the sign of `tgamma(x)`, 1 or -1. OpenCL C states none at a pole or of a NaN;
/// it is -1 at `-0` and 1 at 0, -1 and a NaN, as Metal's is.
pub(super) fn lgamma<'m, M: Machine>(x: Real<'m, M>) -> (Real<'m, M>, Whole<'m, M>) {
    let a = x.magnitude();
    let of = plain(a);
    let one = x.constant(1.0);
    let far = a.over(0x4100_0000 - 1);
    // Stirling's series from 8 on.
    let held = far.pick(of, x.constant(8.0));
    let turn = one / held;
    let series = turn * (turn * turn).polynomial(&[0.083_333_336, -0.002_777_778, 0.000_793_650_8]);
    let stirling =
        (held - 0.5) * (logarithm(held.bits(), x.constant(0.0)) - 1.0) + (series + 0.418_938_54);
    // Below, `2 + y` is `a` moved by whole steps, and the steps' factors are a logarithm.
    let near = far.pick(x.constant(2.0), of);
    let (low, middle) = (
        near.bits().under(0x3f00_0000),
        near.bits().under(0x3fc0_0000),
    );
    let (steps, count) = floor(near - 0.5);
    let count = middle.choose(count.constant(0), count - 1);
    let y = low.pick(near, middle.pick(near - 1.0, (near - steps) - 1.0));
    let factors = product(near.constant(1.0), count, near - 1.0, x.constant(-1.0));
    // One or two steps up: `ln(a)` with `a - 1` exact, or `ln(a (a + 1))`.
    let shift = middle.pick(low.pick(near * (near + 1.0), near), factors);
    let (bits, grown) = normal(shift.bits());
    let logs = logarithm(bits, x.constant(0.0)) - grown.signed() * LN_2;
    let moved = y * y.polynomial(&LGAMMA);
    let value = middle.pick(moved - logs, moved + logs);
    let value = far.pick(stirling, value);
    // Euler's reflection: `ln(pi / |a sin(pi a)|) - lgamma(a)`.
    let (nearest, _) = (a.over(0x4a80_0000).pick(x.constant(1.0), of)).less_nearest();
    let r = a.over(0x4a80_0000).pick(x.constant(0.0), of + nearest);
    let z = r * r;
    let sine = (r * std::f32::consts::PI + r * (z * z.polynomial(&SINPI))).magnitude();
    let (bits, grown) = normal((sine.real() * of).bits());
    let logs = logarithm(bits, x.constant(0.0)) - grown.signed() * LN_2;
    let reflected = (x.constant(1.144_729_9) - logs) - value;
    let negative = x.sign().eq(SIGN);
    let value = negative.pick(reflected, value);
    let pole = a.eq(0) | (negative & sine.eq(0));
    let value = (pole | a.eq(INFINITY)).pick(x.constant(f32::INFINITY), value);
    let (_, below) = floor(a.over(0x4a80_0000).pick(x.constant(0.0), of));
    let minus = negative & (below & 1).eq(0);
    let sign = minus.choose(a.constant(u32::MAX), a.constant(1));
    (or_nan(nan(a), value), sign)
}

/// `a^(high + low)` for the magnitude `a`, neither 0, infinity nor a NaN; `high` has 12 bits of
/// significand, and `low` is less than it by 2^-11.
fn raised<'m, M: Machine>(a: Whole<'m, M>, high: Real<'m, M>, low: Real<'m, M>) -> Real<'m, M> {
    let (bits, grown) = normal(a);
    let (k, m) = parted(bits);
    let k = (k - grown).signed();
    let f = m - 1.0;
    // `s = f / (m + 1)` in two parts.
    let below = m + 1.0;
    let s = f / below;
    let (sh, dh) = (s.head(), below.head());
    let sl = ((f - sh * dh) - sh * (m - (dh - 1.0))) / below;
    let z = s * s;
    let rest = sl * 2.0 + s * (z * z.polynomial(&LOG));
    // `log2(m)` in two parts: 1 / ln 2 is 1.4423828125 + 0.00031222864.
    let first = sh * 2.0 * 1.442_382_8;
    let second = sh * 2.0 * 0.000_312_228_64 + rest * std::f32::consts::LOG2_E;
    let sum = k + first;
    let lost = k.magnitude().eq(0).pick(k, first + (k - sum));
    let all = sum + (lost + second);
    let lh = all.head();
    let ll = (lost + second) - (lh - sum);
    let (ph, pl) = (high * lh, low * all + high * ll);
    let p = ph + pl;
    let out = p.magnitude().over(0x4316_0000);
    let (ph, pl) = (out.pick(p.constant(0.0), ph), out.pick(p.constant(0.0), pl));
    let (n, k) = (ph + pl).less_nearest();
    let g = (ph + n) + pl;
    let e = g * g.polynomial(&EXP2) + 1.0;
    let half = ((k + 512) >> 1) - 256;
    let value = e * power(half) * power(k - half);
    let edge = p
        .sign()
        .eq(0)
        .pick(p.constant(f32::INFINITY), p.constant(0.0));
    out.pick(edge, value)
}

/// `v`'s magnitude in two's complement, and whether it is negative.
fn absolute<'m, M: Machine>(v: Whole<'m, M>) -> (Whole<'m, M>, Truth<'m, M>) {
    let negative = v.negative();
    (negative.choose(v.constant(0) - v, v), negative)
}

/// `x^p` for `p` an integer or one over an integer, by `value`, the power of its magnitude, and
/// whether the integer is odd and negative.
fn powered<'m, M: Machine>(
    x: Real<'m, M>,
    value: Real<'m, M>,
    odd: Truth<'m, M>,
    negative: Truth<'m, M>,
) -> Real<'m, M> {
    let a = x.magnitude();
    let (zero, vast) = (x.constant(0.0), x.constant(f32::INFINITY));
    let value = a.eq(0).pick(negative.pick(vast, zero), value);
    let value = a.eq(INFINITY).pick(negative.pick(zero, vast), value);
    let sign = odd.choose(x.sign(), a.constant(0));
    or_nan(nan(a), signed(value, sign))
}

pub(super) fn pown<'m, M: Machine>(x: Real<'m, M>, n: Whole<'m, M>) -> Real<'m, M> {
    let (count, negative) = absolute(n);
    let high = count.unsigned().head();
    let low = (count - high.truncated()).signed();
    let (high, low) = (negative.pick(-high, high), negative.pick(-low, low));
    let value = powered(x, raised(x.magnitude(), high, low), n.odd(), negative);
    n.eq(0).pick(x.constant(1.0), value)
}

pub(super) fn rootn<'m, M: Machine>(x: Real<'m, M>, n: Whole<'m, M>) -> Real<'m, M> {
    let (count, negative) = absolute(n);
    let one = x.constant(1.0);
    let whole = n.eq(0).pick(one, count.unsigned());
    let (nh, high) = (whole.head(), (one / whole).head());
    let nl = (count - nh.truncated()).signed();
    let low = ((one - high * nh) - high * nl) / whole;
    let (high, low) = (negative.pick(-high, high), negative.pick(-low, low));
    let value = powered(x, raised(x.magnitude(), high, low), n.odd(), negative);
    let even = n.odd().choose(n.constant(0), x.sign()).eq(SIGN) & x.magnitude().over(0);
    or_nan(n.eq(0) | even, value)
}

/// A magnitude's significand, its top bit bit 23, and its exponent: `m 2^(e - 150)`.
fn significand<'m, M: Machine>(a: Whole<'m, M>) -> (Whole<'m, M>, Whole<'m, M>) {
    let (bits, grown) = normal(a);
    ((bits & 0x007f_ffff) | 0x0080_0000, (bits >> 23) - grown)
}

/// `x - n y` for the integer `n` nearest `x / y`, the even one of two, exactly; and `n`'s low seven
/// bits with its sign.
pub(super) fn remquo<'m, M: Machine>(
    x: Real<'m, M>,
    y: Real<'m, M>,
) -> (Real<'m, M>, Whole<'m, M>) {
    let (a, b) = (x.magnitude(), y.magnitude());
    let ((mx, ex), (my, ey)) = (significand(a), significand(b));
    // The bits the quotient has past its first, or a negative count: `x` is less than `y`.
    let more = ex - ey;
    let less = more.negative();
    let bits = less.choose(more.constant(0), more);
    let q0 = less.choose(mx.constant(0), mx / my);
    let r0 = mx - q0 * my;
    // Seven bits a step, as a remainder has at most 24.
    let [r, q, _] = ((bits + 6) / 7).times([r0, q0, bits], |_, [r, q, left]| {
        let now = left.over(7).choose(left.constant(7), left);
        let grown = r << now;
        let digit = grown / my;
        [grown - digit * my, (q << now) | digit, left - now]
    });
    // One bit below, `y` counts twice in the units of `x`.
    let below = more.eq(u32::MAX);
    let (of, unit) = (below.choose(my << 1, my), below.choose(ey - 1, ey));
    let twice = r << 1;
    let up = twice.exceeds(of) | (twice.same(of) & q.odd());
    let r = up.choose(of - r, r);
    let q = up.choose(q + 1, q);
    let float = r.unsigned().bits();
    // `r 2^(unit - 150)`, whose exponent field is `field`.
    let field = (float >> 23) + unit - 150;
    let denormal = (field - 1).negative();
    let normal = float + ((unit - 150) << 23);
    let tiny = (unit - 1).negative();
    let shifted = tiny.choose(r >> ((r.constant(1) - unit) & 31), r << ((unit - 1) & 31));
    let value = denormal.choose(shifted, normal);
    let value = r.eq(0).choose(r.constant(0), value);
    let sign = x.sign() ^ up.choose(r.constant(SIGN), r.constant(0));
    let value = value | sign;
    // More than one bit less, or beside an infinity, `x` is the remainder.
    let whole = (more + 1).negative() | b.eq(INFINITY) | a.eq(0);
    let value = whole.choose(x.bits(), value);
    let q = whole.choose(q.constant(0), q & 0x7f);
    let minus = (x.sign() ^ y.sign()).eq(SIGN);
    let q = minus.choose(q.constant(0) - q, q);
    let none = a.over(INFINITY - 1) | nan(b) | b.eq(0);
    (or_nan(none, value.real()), none.choose(q.constant(0), q))
}
