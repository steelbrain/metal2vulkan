//! How far the elements of a kernel's answer may lie from Metal's, column by column, by the
//! accuracy tables of the two specifications.
//!
//! Most rows of the `programs` family ([`crate::cases::programs`]) have one answer, compared
//! exactly. A row that computes `sin(x)` has not: Metal's `sin` and the device's each lie within a
//! bound of the true value, and the two may lie apart by the sum of the bounds. For such a row
//! `program-columns.tsv` says what each element of its answer is: the function, and where its
//! operands lie in the row's own inputs. This module reads a bound off the function's name and
//! says of each element whether it can be compared:
//!
//! * **The bound** is the sum of Metal's, from the Metal Shading Language Specification's tables of
//!   accuracy (8.1 for `float` without fast math, 8.2 with it, 8.3 for `half`), and the device's,
//!   from the Vulkan specification's table "Precision of core SPIR-V instructions" and "of
//!   GLSL.std.450 instructions" (`classes`). It is never a number read off a run. A texel's
//!   conversion and a filter emulated by fetches have no entry there: their bound is Metal's (8.7,
//!   its conversion rules) or the one `docs/PRECISION-NOTES.md` records for the note the access
//!   announces.
//! * **An element is left out** where a specification states no one answer for its operands, by a
//!   condition on the operands alone (`Judged::LeftOut`): a NaN under fast math, a function
//!   outside the range its bound is stated for, orders and fusings the language allows that round
//!   apart. The row records how many each condition left out, and a row that keeps none fails
//!   ([`crate::cases::programs`]'s tests).
//! * **What a difference inside the bound must show** is one of the notices the device's own
//!   arithmetic announces for the function ([`allowances`]). A device that announces none
//!   answers as Metal does, to the bit.
//!
//! The bytes no column covers compare exactly, and so do an integer's.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::degradation::Degradation as D;
use crate::transcript::{ByteLayout, Element, Node, Observed, Value};
use std::collections::BTreeMap;

/// The columns, a line each: entry points, fast math, where the elements lie, the function and its
/// operands.
const LIST: &str = include_str!("../program-columns.tsv");

/// What an element of an answer is held in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Float,
    Half,
    /// A `half` the kernel widened to `float` before it wrote it: 32 bits, a `half`'s precision.
    WidenedHalf,
    /// A byte of a packed word: a code, compared as the number it is.
    Byte,
}

impl Format {
    fn bytes(self) -> usize {
        match self {
            Format::Byte => 1,
            Format::Half => 2,
            Format::Float | Format::WidenedHalf => 4,
        }
    }

    /// The smallest normal number: a smaller one is a denormal, which a device may read, or
    /// answer, as a zero.
    fn smallest(self) -> f64 {
        match self {
            Format::Float => 2f64.powi(-126),
            Format::Half | Format::WidenedHalf => 2f64.powi(-14),
            Format::Byte => 0.0,
        }
    }

    /// `x` rounded to the nearest number of the format, a tie to the even one.
    fn round(self, x: f64) -> f64 {
        match self {
            Format::Float => f64::from(x as f32),
            Format::Half | Format::WidenedHalf => to_half(x),
            Format::Byte => x,
        }
    }

    /// What one unit in the last place of the format is in units of the last place of the element
    /// that holds it.
    fn ulps(self, ulps: u32) -> Loosening {
        match self {
            Format::WidenedHalf => Loosening::Ulps(ulps << 13),
            _ => Loosening::Ulps(ulps),
        }
    }

    /// A relative difference far below what the function's bound allows and far above what the
    /// rounding of its own formula makes: forms of one function closer than this are one answer.
    fn near(self) -> f64 {
        match self {
            Format::Float => 2f64.powi(-22),
            _ => 2f64.powi(-9),
        }
    }

    fn half(self) -> bool {
        matches!(self, Format::Half | Format::WidenedHalf)
    }
}

/// `x` rounded to the nearest `half`, a tie to the even one.
fn to_half(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    if x.abs() >= 65520.0 {
        return f64::INFINITY.copysign(x);
    }
    let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let unit = 2f64.powi(exponent.max(-14) - 10);
    (x / unit).round_ties_even() * unit
}

/// `a + b` rounded to a `f64` whose last bit is set where the sum is not exact, so rounding it
/// again to a shorter format rounds the exact sum once.
fn sum_to_odd(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    let of_b = sum - a;
    let error = (a - (sum - of_b)) + (b - of_b);
    if error == 0.0 || sum.to_bits() & 1 == 1 {
        return sum;
    }
    match (error > 0.0) == (sum > 0.0) {
        true => f64::from_bits(sum.to_bits() + 1),
        false => f64::from_bits(sum.to_bits() - 1),
    }
}

/// Where an operand is read.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Operand {
    /// Element `k` of the column reads `offset + k * every` of the buffer bound at `binding`.
    At {
        binding: u32,
        read: Read,
        every: usize,
        offset: usize,
    },
    Constant(f64),
    /// The `half` whose bits are sixteen times the element's index.
    SixteenIndex,
}

/// The bytes of an operand, and what the kernel makes of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    Float,
    Half,
    /// A `float` the kernel rounds to `half` before it computes.
    FloatToHalf,
    Int,
}

impl Operand {
    fn of(text: &str) -> Option<Self> {
        if let Some(value) = text.strip_prefix("k=") {
            return Some(Operand::Constant(value.parse().ok()?));
        }
        if text == "16*index" {
            return Some(Operand::SixteenIndex);
        }
        let mut fields = text.split(':');
        Some(Operand::At {
            binding: fields.next()?.parse().ok()?,
            read: match fields.next()? {
                "f32" => Read::Float,
                "f16" => Read::Half,
                "half(f32)" => Read::FloatToHalf,
                "i32" => Read::Int,
                _ => return None,
            },
            every: fields.next()?.parse().ok()?,
            offset: fields.next()?.parse().ok()?,
        })
    }

    /// Element `k`'s operand, and whether it is a denormal of the format the kernel computes with.
    fn value(self, k: usize, buffers: &BTreeMap<u32, &[u8]>) -> Option<(f64, bool)> {
        let half = |bits: u16| match Element::F16.read(&bits.to_le_bytes()) {
            Some(value) => crate::allowance::number(&value).unwrap_or(f64::NAN),
            None => f64::NAN,
        };
        let below = |x: f64, format: Format| x != 0.0 && x.abs() < format.smallest();
        let (binding, read, at) = match self {
            Operand::Constant(value) => return Some((value, false)),
            Operand::SixteenIndex => {
                let x = half((16 * k) as u16);
                return Some((x, below(x, Format::Half)));
            }
            Operand::At {
                binding,
                read,
                every,
                offset,
            } => (binding, read, k * every + offset),
        };
        let bytes = buffers.get(&binding)?.get(at..)?;
        let word = || Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?));
        let (x, format) = match read {
            Read::Int => return Some((f64::from(word()? as i32), false)),
            Read::Float => (f64::from(f32::from_bits(word()?)), Format::Float),
            Read::FloatToHalf => {
                let x = f64::from(f32::from_bits(word()?));
                (to_half(x), Format::Half)
            }
            Read::Half => (
                half(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?)),
                Format::Half,
            ),
        };
        Some((x, below(x, format)))
    }
}

/// The operands a bound is stated for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Domain {
    Every,
    /// The magnitude lies between the two.
    Magnitude(f64, f64),
    Between(f64, f64),
    /// The first operand is a zero of either sign.
    Zero,
    /// Above zero, and not within `[0.5, 2]`, where a logarithm's bound is absolute.
    AwayFromOne,
    /// `x ^ y` of a positive `x`, whose `y * log2(x)` is at most 16 and whose `y` is too where
    /// `log2(x)` is near zero: the device's bound is that of `exp2(y * log2(x))`.
    Power,
    /// A quotient `y / x` within the first power of two of one, of operands within the second.
    Quotient(i32, i32),
    /// Division under fast math: a divisor (the operand at the index) that is neither a denormal
    /// nor so large that its reciprocal is one.
    Divisor(usize),
    /// Every operand zero, or its magnitude between the two: no square of one overflows or
    /// vanishes.
    Squares(f64, f64),
    /// `mix`'s `a` in `[0, 1]`.
    Weight,
    /// `smoothstep`'s edges in order.
    Edges,
}

impl Domain {
    fn holds(self, v: &[f64]) -> bool {
        let x = v.first().copied().unwrap_or(0.0);
        match self {
            Domain::Every => true,
            Domain::Magnitude(low, high) => (low..=high).contains(&x.abs()),
            Domain::Between(low, high) => (low..=high).contains(&x),
            Domain::Zero => x == 0.0,
            Domain::AwayFromOne => x > 0.0 && !(0.5..=2.0).contains(&x),
            Domain::Power => {
                x > 0.0
                    && (v[1] * x.log2()).abs() <= 16.0
                    && (v[1].abs() <= 16.0 || !(0.5..=2.0).contains(&x))
            }
            Domain::Quotient(ratio, size) => {
                let within =
                    |x: f64, power: i32| (2f64.powi(-power)..=2f64.powi(power)).contains(&x.abs());
                within(x, size) && within(v[1], size) && within(x / v[1], ratio)
            }
            Domain::Divisor(at) => (2f64.powi(-126)..=2f64.powi(126)).contains(&v[at].abs()),
            Domain::Squares(low, high) => {
                (v.iter()).all(|x| *x == 0.0 || (low..=high).contains(&x.abs()))
            }
            Domain::Weight => (0.0..=1.0).contains(&v[2]),
            Domain::Edges => v[0] < v[1] && v[..2].iter().all(|x| x.abs() < 2f64.powi(100)),
        }
    }
}

/// What one element may differ by, where its operands are in `domain`.
#[derive(Clone, Debug, PartialEq)]
struct Class {
    bound: Loosening,
    domain: Domain,
}

/// The bounds of `function` on elements of `format`: Metal's and the device's, added. The first
/// class whose domain holds the operands is the element's.
///
/// Read of the Metal Shading Language Specification, 4.1: "MSL" is its tables 8.1 (`float`
/// without fast math), 8.2 (with it) and 8.3 (`half`), where the two modes' bounds of one function
/// differ the larger one. "Vulkan" is the precision table of the Vulkan specification's appendix
/// "Precision and Operation of SPIR-V Instructions", where "inherited from" a formula is the
/// formula's bound at the domain's ends.
fn classes(function: &str, format: Format, fast: bool) -> Vec<Class> {
    use Domain::{AwayFromOne, Between, Every, Magnitude, Power, Quotient, Zero};
    const PI: f64 = std::f64::consts::PI;
    let half = format.half();
    let ulps = |ulps: u32, domain: Domain| Class {
        bound: format.ulps(ulps),
        domain,
    };
    let within = |bound: f64, domain: Domain| Class {
        bound: Loosening::Absolute(bound),
        domain,
    };
    let power = |of: i32| 2f64.powi(of);
    // The device's sine and cosine lie within 2^-11 (2^-7 of a `half`) of the true value, and
    // Metal's within 2^-13 (MSL 8.2; within 4 ulp by 8.1 and 8.3).
    let sine = match half {
        false => power(-11) + power(-13),
        true => 1.2 * power(-7),
    };
    // Its tangent is their quotient: 5 times the sine's bound up to an operand of 1, where the
    // cosine is above 0.54.
    let tangent = 5.0 * if half { power(-7) } else { power(-11) };
    // A logarithm within `[0.5, 2]`: the device's 2^-21 (2^-7 of a `half`), Metal's as much.
    let log = match half {
        false => power(-20),
        true => power(-7),
    };
    match (function, half) {
        ("sin" | "cos", _) => vec![within(sine, Magnitude(0.0, PI))],
        ("sinpi" | "cospi", _) => vec![within(sine, Magnitude(0.0, 1.0))],
        ("tan" | "sec", _) => vec![within(tangent, Magnitude(0.0, 1.0))],
        ("tanpi", _) => vec![within(tangent, Magnitude(0.0, 0.25))],
        // Vulkan: 4096 ulp, or 2 of a `half`, and `asin` and `acos` inherited from `atan2`.
        ("asin", false) => vec![ulps(4200, Magnitude(power(-125), 0.9))],
        ("asin", true) => vec![ulps(16, Magnitude(power(-13), 0.9))],
        ("acos", false) => vec![ulps(4200, Magnitude(0.0, 0.9))],
        ("acos", true) => vec![ulps(16, Magnitude(0.0, 0.9))],
        ("atan", false) => vec![ulps(4102, Magnitude(0.0, 1e38))],
        ("atan", true) => vec![ulps(6, Magnitude(0.0, 6e4))],
        ("atan2", false) => vec![ulps(4102, Quotient(100, 125))],
        ("atan2", true) => vec![ulps(6, Quotient(10, 24))],
        // Vulkan: inherited from sums of `exp(x)` and `exp(-x)`, which cancel below 1.
        ("sinh", false) => vec![ulps(80, Magnitude(1.0, 16.0))],
        ("sinh", true) => vec![ulps(40, Magnitude(1.0, 8.0))],
        ("cosh", false) => vec![ulps(80, Magnitude(0.0, 16.0))],
        ("cosh", true) => vec![ulps(40, Magnitude(0.0, 8.0))],
        ("tanh", false) => vec![ulps(200, Magnitude(1.0, 16.0))],
        ("tanh", true) => vec![ulps(80, Magnitude(1.0, 8.0))],
        // Vulkan: inherited from logarithms of a sum, which cancels below 1.
        ("asinh", false) => vec![ulps(16, Between(1.0, power(60)))],
        ("asinh", true) => vec![ulps(16, Between(1.0, power(7)))],
        ("acosh", false) => vec![ulps(16, Between(2.0, power(60)))],
        ("acosh", true) => vec![ulps(16, Between(2.0, power(7)))],
        ("atanh", _) => vec![within(log, Magnitude(0.25, 0.75))],
        // Vulkan: 3 + 2 |x| ulp, or 1 + 2 |x| of a `half`.
        ("exp", false) => vec![
            ulps(9, Magnitude(0.0, 1.0)),
            ulps(23, Magnitude(1.0, 8.0)),
            ulps(183, Magnitude(8.0, 87.0)),
        ],
        ("exp", true) => vec![ulps(4, Magnitude(0.0, 1.0)), ulps(24, Magnitude(1.0, 11.0))],
        ("exp2", false) => vec![
            ulps(9, Magnitude(0.0, 1.0)),
            ulps(23, Magnitude(1.0, 8.0)),
            ulps(263, Magnitude(8.0, 125.0)),
        ],
        ("exp2", true) => vec![ulps(4, Magnitude(0.0, 1.0)), ulps(34, Magnitude(1.0, 16.0))],
        // `exp2` of the product with log2(10).
        ("exp10", false) => vec![
            ulps(24, Magnitude(0.0, 1.0)),
            ulps(640, Magnitude(1.0, 37.0)),
        ],
        ("exp10", true) => vec![ulps(12, Magnitude(0.0, 1.0)), ulps(60, Magnitude(1.0, 4.8))],
        // Vulkan: 3 ulp outside `[0.5, 2]`; Metal's 4, 3 of a `half`. The logarithm of either zero is
        // `-inf`, and a power of one is a zero, an infinity, 1 or a NaN: no rounding is in them.
        ("log" | "log2" | "log10", _) => {
            let away = match (function, half) {
                ("log10", false) => 12,
                ("log10", true) => 8,
                (_, false) => 7,
                (_, true) => 5,
            };
            vec![
                within(log, Between(0.5, 2.0)),
                ulps(away, AwayFromOne),
                ulps(0, Zero),
            ]
        }
        ("pow" | "powr", _) => vec![ulps(if half { 80 } else { 180 }, Power), ulps(0, Zero)],
        // Vulkan: `1 / inversesqrt(x)`, 2 ulp and the division's 2.5; Metal's correctly rounded,
        // or `x * rsqrt(x)`.
        ("sqrt", _) => vec![ulps(6, Every)],
        ("rsqrt", _) => vec![ulps(3, Every)],
        ("fract", _) => vec![ulps(1, Magnitude(0.0, 3e38))],
        // Vulkan: 2.5 ulp. MSL: correctly rounded, 2.5 ulp under fast math (a reciprocal 1).
        ("div" | "negdiv" | "divmul", false) if fast => {
            let more = if function == "divmul" { 8 } else { 5 };
            vec![ulps(more, Domain::Divisor(1))]
        }
        ("recip", false) if fast => vec![ulps(4, Domain::Divisor(0))],
        ("div" | "negdiv" | "recip", _) => vec![ulps(3, Every)],
        ("divmul", _) => vec![ulps(8, Every)],
        ("length", false) => vec![ulps(8, Domain::Squares(power(-60), power(60)))],
        ("length", true) => vec![ulps(8, Domain::Squares(power(-6), 100.0))],
        ("mix", _) => vec![ulps(8, Domain::Weight)],
        ("smoothstep", _) => vec![ulps(16, Domain::Edges)],
        ("mul3", _) => vec![ulps(if fast { 3 } else { 1 }, Every)],
        ("product" | "sum", _) => vec![ulps(3, Every)],
        // One rounding, which both specifications let go to either neighbour.
        ("add" | "sub" | "mul" | "fma" | "muladd" | "negfma" | "mulsub" | "negmul", _)
        | ("absdiff" | "minmul" | "signstep" | "half" | "halfmul", _)
        | ("dot2" | "dot3" | "dot4", _) => vec![ulps(1, Every)],
        // MSL 8.7.7: a decoded sRGB code lies within half a code of the exact one, so two decodes
        // lie within one of each other; and an encoded one within one code of the rule's, below 1.
        ("srgb-texel" | "srgb-unpack", _) => vec![Class {
            bound: Loosening::SrgbCodes(1.0),
            domain: Every,
        }],
        ("srgb-code", _) => vec![within(1.0, Every)],
        // `half-texel-conversion`: a normalized code or a `float` texel as a `half`, within one of
        // its units in the last place.
        ("half-texel", _) => vec![ulps(1, Every)],
        // `device-texel-conversion`: an 8-, 10- or 16-bit normalized code within one ulp of a
        // `float`, and a 5- or 6-bit channel, which a device may widen by replicating its bits,
        // within 0.18 of a code. As a `half` each side rounds that once more.
        ("unorm-texel", _) => vec![ulps(1, Every)],
        ("packed-texel", _) => {
            let rounded = if half { power(-11) } else { 0.0 };
            vec![within(0.18 / 31.0 + rounded, Every)]
        }
        // `bicubic-filter-arithmetic`: Metal's table holds each weight within 4.83e-4 of the
        // polynomial's, of texels no larger than 2, and its sum is rounded to the format's grid, whose
        // widest step below 2 is a `half`'s 2^-10. Of a 32-bit float texture both are bilinear: four
        // roundings of numbers below 2.
        ("bicubic", _) => vec![within(2.0 * 4.83e-4 + power(-11), Every)],
        ("bicubic-of-floats", _) => vec![within(power(-20), Every)],
        // The rest answer one of their operands, a whole number, or a number exactly; a texel of a
        // float format, whose conversion MSL 8.7.2 calls lossless, among them.
        _ => vec![ulps(0, Every)],
    }
}

/// The notices a device announces for what computes `function`.
fn notices(function: &str) -> &'static [D] {
    match function {
        "div" | "negdiv" | "recip" | "divmul" | "truncdiv" => {
            &[D::NativeDivision, D::DeviceArithmetic]
        }
        "sqrt" | "rsqrt" => &[
            D::NativeTranscendentals,
            D::DeviceTranscendentals,
            D::DeviceArithmetic,
        ],
        "add" | "sub" | "mul" | "negmul" | "absdiff" | "mul3" | "halfmul" | "half" => {
            &[D::FastMathRewrites]
        }
        "fma" | "muladd" | "negfma" | "mulsub" | "signstep" => {
            &[D::NativeFma, D::F16FmaDoubleRounding, D::FastMathRewrites]
        }
        "minmul" => &[D::NativeMinMax, D::FastMathRewrites],
        "dot2" | "dot3" | "dot4" => &[D::NativeDot],
        "length" => &[D::NativeDot, D::NativeTranscendentals, D::FastMathRewrites],
        "mix" => &[D::NativeMix],
        "smoothstep" => &[
            D::NativeDivision,
            D::DeviceArithmetic,
            D::NativeFma,
            D::FastMathRewrites,
        ],
        "product" | "sum" => &[D::ReductionOrder, D::FastMathRewrites],
        "fmin" | "fmax" | "min" | "max" | "min3" | "max3" | "median3" | "clamp" | "saturate" => {
            &[D::NativeMinMax]
        }
        "srgb-texel" => &[D::SrgbTexelDecode],
        "srgb-code" | "srgb-unpack" => &[D::DevicePackConversion],
        "half-texel" => &[D::HalfTexelConversion],
        "unorm-texel" => &[D::DeviceTexelConversion],
        "packed-texel" => &[D::DeviceTexelConversion, D::HalfTexelConversion],
        "linear" => &[
            D::DeviceSampling,
            D::DeviceTexelConversion,
            D::HalfTexelConversion,
            D::SrgbTexelDecode,
        ],
        "bicubic" | "bicubic-of-floats" => &[D::BicubicFilterArithmetic],
        "moved" | "widen" | "copysign" | "neg" | "fabs" | "step" | "texel" => &[],
        _ => &[
            D::NativeTranscendentals,
            D::DeviceTranscendentals,
            D::DeviceArithmetic,
        ],
    }
}

/// Whether the zero `function` answers has no sign to compare. A pick answers one of two operands,
/// of which `+0` and `-0` are equal; a dot product's terms are added in the device's own order; and a
/// function the specifications state a bound for lies as near the one zero as the other. A `half`
/// remainder's zero is its `float` function's (`docs/PRECISION-NOTES.md`,
/// `native-transcendentals`).
fn zero_of_either_sign(function: &str, format: Format) -> bool {
    match function {
        "saturate" | "dot2" | "dot3" | "dot4" => true,
        "sin" | "cos" | "tan" | "sec" | "sinpi" | "cospi" | "tanpi" | "asin" | "acos" | "atan"
        | "atan2" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "exp" | "exp2"
        | "exp10" | "log" | "log2" | "log10" | "pow" | "powr" | "sqrt" | "rsqrt" => true,
        "fmod" => format.half(),
        _ => picks(function),
    }
}

/// The functions that pick an operand: one that reads a denormal as a zero finds it equal to
/// another, and may answer either.
fn picks(function: &str) -> bool {
    matches!(
        function,
        "fmin" | "fmax" | "min" | "max" | "min3" | "max3" | "median3" | "clamp"
    )
}

/// The functions that hand a texture's texel to the kernel. MSL 8.7.2 and 8.7.3 let a NaN texel
/// become another NaN and a `float` denormal a zero.
fn reads_a_texel(function: &str) -> bool {
    matches!(
        function,
        "texel" | "half-texel" | "srgb-texel" | "unorm-texel" | "packed-texel" | "linear"
    )
}

/// The number, or the other where one is a NaN.
fn lesser(a: f64, b: f64) -> f64 {
    if a.is_nan() || b < a {
        b
    } else {
        a
    }
}

fn greater(a: f64, b: f64) -> f64 {
    if a.is_nan() || b > a {
        b
    } else {
        a
    }
}

/// `function` of `v` in one step, where the languages define it by one formula; `None` where
/// several forms of it are allowed ([`forms`]).
fn value(function: &str, v: &[f64]) -> Option<f64> {
    use std::f64::consts::PI;
    let x = v.first().copied().unwrap_or(0.0);
    let y = || v[1];
    Some(match function {
        "sin" => x.sin(),
        "cos" => x.cos(),
        "tan" => x.tan(),
        "sec" => 1.0 / x.cos(),
        "sinpi" => (PI * (x % 2.0)).sin(),
        "cospi" => (PI * (x % 2.0)).cos(),
        "tanpi" => (PI * (x % 1.0)).tan(),
        "asin" => x.asin(),
        "acos" => x.acos(),
        "atan" => x.atan(),
        "atan2" => x.atan2(y()),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "tanh" => x.tanh(),
        "asinh" => x.asinh(),
        "acosh" => x.acosh(),
        "atanh" => x.atanh(),
        "exp" => x.exp(),
        "exp2" => x.exp2(),
        "exp10" => 10f64.powf(x),
        "log" => x.ln(),
        "log2" => x.log2(),
        "log10" => x.log10(),
        "sqrt" => x.sqrt(),
        "rsqrt" => 1.0 / x.sqrt(),
        "pow" => x.powf(y()),
        "powr" if x.is_nan() || y().is_nan() || x < 0.0 || (x == 0.0 && y() == 0.0) => f64::NAN,
        "powr" => x.powf(y()),
        "fmod" => x % y(),
        "fract" => x - x.floor(),
        "floor" => x.floor(),
        "ceil" => x.ceil(),
        "trunc" => f64::trunc(x),
        "round" => x.round() + 0.0,
        "rint" => x.round_ties_even(),
        "fabs" => x.abs(),
        "neg" => -x,
        "sign" if x.is_nan() || x == 0.0 => 0.0,
        "sign" => 1f64.copysign(x),
        "saturate" => lesser(greater(x, 0.0), 1.0),
        "widen" | "half" => x,
        "step" if y() < x => 0.0,
        "step" => 1.0,
        "copysign" => x.copysign(y()),
        "fmin" => lesser(x, y()),
        "fmax" => greater(x, y()),
        "min" if x < y() => x,
        "max" if x > y() => x,
        "min" | "max" => y(),
        "min3" => lesser(lesser(x, y()), v[2]),
        "max3" => greater(greater(x, y()), v[2]),
        "median3" => lesser(greater(v[2], lesser(x, y())), greater(x, y())),
        "clamp" => lesser(greater(x, y()), v[2]),
        "ldexp" => x * 2f64.powi(y().clamp(-1000.0, 1000.0) as i32),
        "length" => (x * x + y() * y()).sqrt(),
        "add" => x + y(),
        "sub" => x - y(),
        "mul" => x * y(),
        "negmul" => -(x * y()),
        "absdiff" => (x - y()).abs(),
        _ => return None,
    })
}

/// `x`, and the zero a device answers in its place where it is no larger than the smallest normal
/// number, whose own rounding a device may find below it.
fn flushed(x: f64, format: Format) -> Vec<f64> {
    match x != 0.0 && x.abs() <= format.smallest() {
        true => vec![x, 0f64.copysign(x)],
        false => vec![x],
    }
}

/// Every answer the languages allow `function` of `v`, each rounded to `format`: with each product
/// fused into the sum it goes to or not, a dot product's terms in either order, and under fast
/// math a product's factors in any.
fn forms(function: &str, v: &[f64], format: Format, fast: bool) -> Vec<f64> {
    let round = |x: f64| format.round(x);
    let fused = |a: f64, b: f64, c: f64| round(sum_to_odd(a * b, c));
    let flushed = |x: f64| flushed(round(x), format);
    // `a * b + c`, fused and not.
    let sum = |a: f64, b: f64, c: f64| {
        let mut forms = vec![fused(a, b, c)];
        forms.extend(flushed(a * b).into_iter().map(|p| round(p + c)));
        forms
    };
    let quotient = |q: f64| {
        let by = if format.half() {
            2f64.powi(-8)
        } else {
            2f64.powi(-21)
        };
        let mut forms = vec![round(q)];
        // At the largest number's edge the bound reaches past it: the one side's infinity.
        let ends = [round(q * (1.0 + by)), round(q * (1.0 - by))];
        forms.extend(
            ends.into_iter()
                .filter(|x| x.is_infinite() != round(q).is_infinite()),
        );
        forms
    };
    match (function, v) {
        ("fmod", &[x, y]) if fast && format == Format::Float => {
            let q = x / y;
            let mut forms = vec![round(x % y)];
            for by in [-2f64.powi(-22), 0.0, 2f64.powi(-22)] {
                let whole = f64::trunc(q * (1.0 + by));
                forms.push(fused(-whole, y, x));
                forms.push(round(x - round(whole * y)));
            }
            forms
        }
        ("div", &[a, b]) => quotient(a / b),
        ("negdiv", &[a, b]) => quotient(-(a / b)),
        ("recip", &[b]) => quotient(1.0 / b),
        ("truncdiv", &[a, b]) => [-2f64.powi(-21), 0.0, 2f64.powi(-21)]
            .map(|by| round(f64::trunc(a / b * (1.0 + by))))
            .to_vec(),
        ("fma" | "muladd", &[a, b, c]) => sum(a, b, c),
        ("negfma", &[a, b, c]) => sum(-a, b, -c),
        ("mulsub", &[a, b, c]) => sum(a, b, -c),
        // `w - y * (sign(w) * z + u)`.
        ("signstep", &[w, y, z, u]) => {
            let sign = value("sign", &[w]).unwrap_or(0.0);
            let inner = sum(sign, z, u);
            inner.into_iter().flat_map(|t| sum(-y, t, w)).collect()
        }
        ("halfmul", &[a, b]) => vec![to_half(a * b), to_half(f64::from((a * b) as f32))],
        ("minmul", &[a, b, c]) => vec![round(lesser(a, b) * c), round(lesser(b, a) * c)],
        ("mul3", &[a, b, c]) => {
            let mut orders = vec![[a, b, c]];
            if fast {
                orders.extend([[b, c, a], [a, c, b]]);
            }
            let product = |[a, b, c]: [f64; 3]| flushed(a * b).into_iter().map(move |p| p * c);
            orders.into_iter().flat_map(product).map(round).collect()
        }
        ("divmul", &[a, b, c]) => {
            let by = |x: f64, y: f64| flushed(x).into_iter().map(move |p| p * y);
            let mut forms: Vec<f64> = by(a / b, c).collect();
            if fast {
                forms.extend(by(c / b, a));
                forms.extend(flushed(1.0 / b).into_iter().flat_map(|r| by(r * c, a)));
            }
            forms.into_iter().map(round).collect()
        }
        ("mix", &[x, y, t]) => {
            let mut forms: Vec<f64> = flushed(sum_to_odd(-t * x, x))
                .into_iter()
                .map(|rest| fused(t, y, rest))
                .collect();
            for d in flushed(y - x) {
                forms.push(fused(t, d, x));
                forms.extend(flushed(d * t).into_iter().map(|p| round(x + p)));
            }
            for w in flushed(1.0 - t) {
                for a in flushed(w * x) {
                    forms.extend(flushed(t * y).into_iter().map(|b| round(a + b)));
                }
            }
            forms
        }
        ("smoothstep", &[low, high, x]) => {
            let t = round(x - low) / round(high - low);
            let t = lesser(greater(t, 0.0), 1.0);
            vec![round(t * t * (3.0 - 2.0 * t))]
        }
        ("dot2" | "dot3" | "dot4", _) => {
            let (x, y) = v.split_at(v.len() / 2);
            let terms: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
            let backwards: Vec<(f64, f64)> = terms.iter().rev().copied().collect();
            let mut forms = Vec::new();
            for order in [terms, backwards] {
                let (mut apart, mut joined) = (vec![0.0], vec![0.0]);
                for (a, b) in order {
                    let products = flushed(a * b);
                    apart = (apart.iter())
                        .flat_map(|sum| {
                            products
                                .iter()
                                .map(move |product| sum_to_odd(*product, *sum))
                        })
                        .flat_map(flushed)
                        .collect();
                    joined = (joined.iter())
                        .flat_map(|sum| flushed(sum_to_odd(a * b, *sum)))
                        .collect();
                    once(&mut apart);
                    once(&mut joined);
                }
                forms.extend(apart);
                forms.extend(joined);
            }
            forms
        }
        _ => vec![round(value(function, v).unwrap_or_else(|| {
            panic!(
                "program-columns.tsv: no function {function} of {} operands",
                v.len()
            )
        }))],
    }
}

/// `forms` with each number once, a NaN and each zero counted as one.
fn once(forms: &mut Vec<f64>) {
    let mut seen = std::collections::BTreeSet::new();
    forms.retain(|x| {
        seen.insert(if x.is_nan() {
            f64::NAN.to_bits()
        } else {
            x.to_bits()
        })
    });
}

/// Whether the languages give `function` one formula, whose answer moves only with a denormal
/// operand's reading and with a denormal answer's.
fn one_form(function: &str) -> bool {
    !matches!(
        function,
        "fmod"
            | "fma"
            | "muladd"
            | "negfma"
            | "mulsub"
            | "signstep"
            | "halfmul"
            | "minmul"
            | "mul3"
            | "divmul"
            | "mix"
            | "smoothstep"
            | "truncdiv"
            | "dot2"
            | "dot3"
            | "dot4"
    )
}

/// How far apart, relative to the larger, two forms of `function` may answer and still be the one
/// answer its bound is stated around.
fn apart(function: &str, format: Format, denormal: bool) -> f64 {
    match function {
        "mix" | "divmul" | "mul3" => format.near(),
        "add" | "sub" | "mul" | "fma" | "muladd" | "dot2" | "dot3" | "dot4" => 0.0,
        "neg" | "fabs" | "copysign" => 0.0,
        // A denormal operand and the zero in its place: the function moves by the operand itself.
        _ if denormal => 2f64.powi(-30),
        _ => 0.0,
    }
}

/// What an element is to the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Judged {
    /// It compares under the function's class of this index; `denormal` where an operand is one.
    Class { at: usize, denormal: bool },
    /// The specifications state no one answer for its operands, for this reason.
    LeftOut(&'static str),
}

const FAST_OPERAND: &str = "a NaN or an infinity as an operand under fast math";
const FAST_ANSWER: &str = "a NaN or an infinity as the answer under fast math";
const DENORMAL: &str = "a denormal operand that decides the answer";
const UNLIKE: &str = "allowed orders, fusings and roundings that give unlike answers";
const OUTSIDE: &str = "an operand outside the range the bound is stated for";
const MEDIAN: &str = "one NaN of median3's three operands, where either number may be the answer";
const FRACT: &str = "fract of an infinity: +0 on Metal, a NaN of the device's Fract";
const SMALL_TERM: &str = "a product of a dot product below twice the smallest normal number";

/// One run of like elements of a row's answer.
#[derive(Clone, Debug)]
pub struct Column {
    entry: String,
    fast: bool,
    start: usize,
    every: usize,
    /// How many there are; `None` where they fill the answer.
    count: Option<usize>,
    offset: usize,
    format: Format,
    function: &'static str,
    operands: Vec<Operand>,
}

/// The columns of the row `title` of the entry point `entry`: the row's own where the list names it,
/// as it does where the row's textures decide its bounds, else the entry point's; none where it
/// has a line for neither.
pub fn of(entry: &str, title: &str) -> &'static [Column] {
    static COLUMNS: std::sync::OnceLock<BTreeMap<String, Vec<Column>>> = std::sync::OnceLock::new();
    let every = COLUMNS.get_or_init(|| {
        let mut every: BTreeMap<String, Vec<Column>> = BTreeMap::new();
        for line in LIST.lines().filter(|line| !line.starts_with('#')) {
            let read = Column::of(line);
            for column in read.unwrap_or_else(|| panic!("program-columns.tsv: {line}")) {
                let held = every.entry(column.entry.clone()).or_default();
                held.push(column);
            }
        }
        every
    });
    let held = every.get(title).or_else(|| every.get(entry));
    held.map_or(&[], Vec::as_slice)
}

/// The nodes the `answer` bytes of the row `title` compare as, by its columns ([`of`]), and the
/// bytes each buffer the kernel reads starts from, by its index: a leaf for each column's class,
/// with the elements the class holds, one after the other; the bytes no column covers; and what was
/// left out, a line a column and reason.
pub fn nodes(
    entry: &str,
    title: &str,
    answer: &[u8],
    buffers: &BTreeMap<u32, &[u8]>,
) -> Result<Vec<Node>, String> {
    let mut covered = vec![false; answer.len()];
    let mut nodes = Vec::new();
    let mut left_out = Vec::new();
    for column in of(entry, title) {
        let size = column.format.bytes();
        let count = match column.count {
            Some(count) => count,
            None => answer.len().saturating_sub(column.start) / column.every,
        };
        let mut leaves: BTreeMap<(usize, bool), Vec<u8>> = BTreeMap::new();
        let mut reasons: BTreeMap<&'static str, usize> = BTreeMap::new();
        for k in 0..count {
            let at = column.start + k * column.every + column.offset;
            let Some(bytes) = answer.get(at..at + size) else {
                // A row whose answer ends before the column begins holds none of it.
                break;
            };
            covered[at..at + size].fill(true);
            let judged = column
                .judge(k, buffers)
                .ok_or_else(|| format!("{entry}: an operand of {column:?} past its buffer"))?;
            match judged {
                Judged::Class { at, denormal } => {
                    leaves.entry((at, denormal)).or_default().extend(bytes)
                }
                Judged::LeftOut(reason) => *reasons.entry(reason).or_default() += 1,
            }
        }
        for ((at, denormal), bytes) in leaves {
            let element = match column.format {
                Format::Half => Element::F16,
                Format::Float | Format::WidenedHalf => Element::F32,
                Format::Byte => Element::U8,
            };
            let from = (column.start + column.offset) as u64;
            let layout = ByteLayout::buffer(from, bytes.len() as u64, element);
            let name = column.leaf(at, denormal);
            nodes.push(Node::leaf(name, Observed::bytes(bytes, layout)));
        }
        let name = column.name();
        left_out.extend(
            (reasons.iter()).map(|(why, elements)| format!("{name}: {elements} of {count}: {why}")),
        );
    }
    if covered.contains(&false) {
        let rest: Vec<u8> = (answer.iter().zip(&covered))
            .filter(|(_, covered)| !**covered)
            .map(|(byte, _)| *byte)
            .collect();
        let layout = ByteLayout::buffer(0, rest.len() as u64, Element::U8);
        nodes.push(Node::leaf("the rest", Observed::bytes(rest, layout)));
    }
    if !left_out.is_empty() {
        let lines = Observed::value(Value::Lines(left_out));
        nodes.push(Node::leaf("left out", lines));
    }
    Ok(nodes)
}

/// What the leaves [`nodes`] makes of the row `title` of `entry`, whose answer is the site `path`,
/// may differ by.
pub fn allowances(entry: &str, title: &str, path: &str) -> Vec<Allowance> {
    let every = of(entry, title).iter();
    every.flat_map(|column| column.allowances(path)).collect()
}

impl Column {
    /// The columns of a line: one for each element of its format, and for `both` as many again, of
    /// the entry point's `_fast` twin, which has fast math where the entry point has none.
    fn of(line: &'static str) -> Option<Vec<Self>> {
        let fields: Vec<&'static str> = line.split('\t').collect();
        let &[entry, math, start, every, count, offset, format, function, operands] = &fields[..]
        else {
            return None;
        };
        let (format, side_by_side) = match format.rsplit_once('x') {
            Some((format, elements)) => (format, elements.parse().ok()?),
            None => (format, 1),
        };
        let first: usize = offset.parse().ok()?;
        let column = |entry: &str, fast: bool, element: usize| {
            let format = match format {
                "f32" => Format::Float,
                "f16" => Format::Half,
                "half(f32)" => Format::WidenedHalf,
                "u8" => Format::Byte,
                _ => return None,
            };
            Some(Self {
                entry: entry.to_owned(),
                fast,
                start: start.parse().ok()?,
                every: every.parse().ok()?,
                count: match count {
                    "-" => None,
                    count => Some(count.parse().ok()?),
                },
                offset: first + element * format.bytes(),
                format,
                function,
                operands: match operands {
                    "-" => Vec::new(),
                    named => named.split(' ').map(Operand::of).collect::<Option<_>>()?,
                },
            })
        };
        let every = |entry: &str, fast: bool| {
            let of = (0..side_by_side).map(|element| column(entry, fast, element));
            of.collect::<Option<Vec<_>>>()
        };
        match math {
            "precise" => every(entry, false),
            "fast" => every(entry, true),
            "both" => {
                let twin = every(&format!("{entry}_fast"), true)?;
                Some(every(entry, false)?.into_iter().chain(twin).collect())
            }
            _ => None,
        }
    }

    /// The byte its first element stands at, and its function.
    fn name(&self) -> String {
        format!("{}-{}", self.start + self.offset, self.function)
    }

    /// The site of the elements of one class.
    fn leaf(&self, at: usize, denormal: bool) -> String {
        let mut name = self.name();
        if self.classes().len() > 1 {
            name.push_str(&format!("-{at}"));
        }
        if denormal {
            name.push_str("-denormal");
        }
        name
    }

    fn classes(&self) -> Vec<Class> {
        match self.filtered() {
            Some(bound) => vec![Class {
                bound: Loosening::Absolute(bound),
                domain: Domain::Every,
            }],
            None => classes(self.function, self.format, self.fast),
        }
    }

    /// How far a linear filter's sum may lie from Metal's, where the column is one: its operands are
    /// the axes the filter blends along and how far apart the texture's texels lie, its border's zero
    /// among them.
    ///
    /// Neither specification bounds it. Both sides hold a weight in 256ths of a texel
    /// (`device-sampling` in `docs/PRECISION-NOTES.md`), so along one axis two weights lie within a
    /// 256th of each other, which moves the sum by that part of the texels' distance; and each axis
    /// adds its own. The texels' decode and the sum's rounding to a `half` add 2^-11 of that
    /// distance a side: an RTX 5080's sums of `RGBA8Unorm_sRGB` texels lie up to 1.06 256ths from
    /// an M3 Max's.
    fn filtered(&self) -> Option<f64> {
        match (self.function, &self.operands[..]) {
            ("linear", &[Operand::Constant(axes), Operand::Constant(apart)]) => {
                Some(axes * apart / 256.0 + apart / 1024.0)
            }
            _ => None,
        }
    }

    /// What element `k` is to the comparison, by its operands alone; `None` where an operand lies
    /// past its buffer.
    fn judge(&self, k: usize, buffers: &BTreeMap<u32, &[u8]>) -> Option<Judged> {
        if self.operands.is_empty() || self.filtered().is_some() {
            return Some(Judged::Class {
                at: 0,
                denormal: false,
            });
        }
        let read: Vec<(f64, bool)> = (self.operands.iter())
            .map(|operand| operand.value(k, buffers))
            .collect::<Option<_>>()?;
        let v: Vec<f64> = read.iter().map(|(x, _)| *x).collect();
        let denormal = read.iter().any(|(_, denormal)| *denormal);
        Some(match self.class_of(&v, &read) {
            Ok(at) => Judged::Class { at, denormal },
            Err(why) => Judged::LeftOut(why),
        })
    }

    /// The class of the operands `v`, each with whether it is a denormal in `read`, or why the
    /// specifications state no one answer for them.
    fn class_of(&self, v: &[f64], read: &[(f64, bool)]) -> Result<usize, &'static str> {
        let (function, format) = (self.function, self.format);
        let smallest = format.smallest();
        let denormal = read.iter().any(|(_, denormal)| *denormal);
        let special = v.iter().any(|x| !x.is_finite());
        if special && self.fast {
            return Err(FAST_OPERAND);
        }
        // Each denormal operand is read as it is, or as the zero of its sign.
        let mut readings: Vec<Vec<f64>> = vec![Vec::new()];
        for (x, denormal) in read {
            let of = match denormal {
                true => vec![*x, 0f64.copysign(*x)],
                false => vec![*x],
            };
            readings = (readings.iter())
                .flat_map(|held| of.iter().map(move |x| [&held[..], &[*x]].concat()))
                .collect();
        }
        let answers: Vec<f64> = (readings.iter())
            .flat_map(|v| forms(function, v, format, self.fast))
            .collect();
        if self.fast && answers.iter().any(|x| !x.is_finite()) {
            return Err(FAST_ANSWER);
        }
        if function == "median3" && v.iter().filter(|x| x.is_nan()).count() == 1 {
            let mut numbers = v.iter().filter(|x| !x.is_nan());
            if numbers.next() != numbers.next() {
                return Err(MEDIAN);
            }
        }
        if function.starts_with("dot") && !special {
            let (x, y) = v.split_at(v.len() / 2);
            let small = |(x, y): (&f64, &f64)| x * y != 0.0 && (x * y).abs() < 2.0 * smallest;
            if x.iter().zip(y).any(small) {
                return Err(SMALL_TERM);
            }
        }
        if function == "fract" && v[0].is_infinite() {
            return Err(FRACT);
        }
        if picks(function) && denormal {
            // Read as zeros, they are equal, and the answer is any of them.
            let mut small = v.iter().filter(|x| x.abs() <= smallest);
            let first = small.next().map(|x| x.to_bits());
            if small.any(|x| Some(x.to_bits()) != first) {
                return Err(DENORMAL);
            }
        }
        let nowhere = answers.iter().all(|x| x.is_nan());
        let large = match function {
            "acosh" => v[0].is_finite() && v[0].abs() > 1024.0,
            "atanh" => v[0].is_finite() && v[0].abs() > 2f64.powi(20),
            _ => false,
        };
        if nowhere && large {
            return Err(OUTSIDE);
        }
        let near = apart(function, format, denormal);
        let first = answers[0];
        let one = |x: &f64| {
            let x = *x;
            let same = x.to_bits() == first.to_bits() || (x.is_nan() && first.is_nan());
            let flushed = one_form(function)
                && x.abs() <= smallest
                && first.abs() <= smallest
                && (x == 0.0 || first == 0.0);
            let larger = x.abs().max(first.abs());
            same || flushed
                || (x != 0.0 && larger.is_finite() && (x - first).abs() <= near * larger)
        };
        if !answers.iter().all(one) {
            return Err(if denormal { DENORMAL } else { UNLIKE });
        }
        if special || nowhere {
            return Ok(0);
        }
        let classes = self.classes();
        (classes.iter().position(|class| class.domain.holds(v))).ok_or(OUTSIDE)
    }

    /// What the column's leaves under `path` may differ by, each held to the notices the device
    /// announces for that very difference.
    fn allowances(&self, path: &str) -> Vec<Allowance> {
        let half = self.format.half();
        let arithmetic = notices(self.function);
        let mut either = Vec::new();
        if self.fast || zero_of_either_sign(self.function, self.format) {
            either.extend_from_slice(arithmetic);
            either.extend([D::FastMathRewrites, D::DeviceSignedZeroInfNan]);
        }
        if half {
            either.push(D::NativeHalfQuantize);
        }
        let mut nan = vec![
            D::NativeNanEncoding,
            D::DeviceNanEncoding,
            D::DeviceSignedZeroInfNan,
        ];
        if picks(self.function) {
            nan.push(D::NativeMinMax);
        }
        let mut denormals = vec![
            D::DeviceDenormals,
            D::DeviceHalfDenormals,
            D::NativeHalfConversion,
            D::NativeHalfQuantize,
        ];
        if reads_a_texel(self.function) {
            nan.extend([D::DeviceTexelConversion, D::HalfTexelConversion]);
            denormals.push(D::DeviceTexelConversion);
        }
        if picks(self.function) {
            denormals.push(D::NativeMinMax);
        }
        let mut value = arithmetic.to_vec();
        if half {
            value.extend([D::NativeHalfConversion, D::NativeHalfQuantize]);
        }
        let mut found = Vec::new();
        for (at, class) in self.classes().into_iter().enumerate() {
            for denormal in [false, true] {
                let site = format!("{path}/{}", self.leaf(at, denormal));
                let mut may = |how: Loosening, notices: &[D]| {
                    let by = Justification::any_notice(notices);
                    found.push(Allowance::new(site.clone(), how, by));
                };
                if !matches!(class.bound, Loosening::Ulps(0)) && !value.is_empty() {
                    may(class.bound.clone(), &value);
                }
                // A `half`'s least step is its smallest denormal, and below its smallest normal
                // number a `float`'s last places are finer.
                if let (Format::WidenedHalf, Loosening::Ulps(ulps @ 1..)) =
                    (self.format, &class.bound)
                {
                    let steps = f64::from(ulps >> 13) * 2f64.powi(-24);
                    may(Loosening::Absolute(steps), &value);
                }
                // A `texel` column holds what the texture stores in the column's own format, which
                // no device converts; a kernel that reads no texture has such columns too.
                if half && reads_a_texel(self.function) && self.function != "texel" {
                    may(Loosening::PastHalf, &[D::HalfTexelConversion]);
                }
                may(Loosening::Nan, &nan);
                may(Loosening::Flushed(self.format.smallest()), &denormals);
                let mut zero = either.clone();
                if denormal {
                    zero.extend_from_slice(&denormals);
                }
                if !zero.is_empty() {
                    may(Loosening::EitherZero, &zero);
                }
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::FloatWidth;

    fn column(line: &'static str) -> Column {
        Column::of(line).expect("the line reads").remove(0)
    }

    /// `function` of `v`, as `float`s without fast math.
    fn judged(function: &str, v: &[f64], fast: bool) -> Result<usize, &'static str> {
        let line = format!("k\tprecise\t0\t4\t-\t0\tf32\t{function}\t-");
        let column = Column {
            fast,
            ..column(line.leak())
        };
        let read: Vec<(f64, bool)> = (v.iter())
            .map(|x| (*x, *x != 0.0 && x.abs() < Format::Float.smallest()))
            .collect();
        column.class_of(v, &read)
    }

    /// Every line reads, names a function the module computes, and has a bound for it.
    #[test]
    fn every_column_names_a_function_and_reads_its_operands() {
        let mut lines = 0;
        for line in LIST.lines().filter(|line| !line.starts_with('#')) {
            for column in Column::of(line).unwrap_or_else(|| panic!("{line}")) {
                assert!(!column.classes().is_empty(), "{line}");
                assert!(
                    column.offset + column.format.bytes() <= column.every,
                    "{line}"
                );
                assert_eq!(column.function == "linear", column.filtered().is_some());
                if !column.operands.is_empty() && column.filtered().is_none() {
                    let v = vec![0.5; column.operands.len()];
                    let answers = forms(column.function, &v, column.format, column.fast);
                    assert!(!answers.is_empty(), "{line}");
                }
                lines += 1;
            }
        }
        assert!(lines > 0);
    }

    /// A `half` rounds to the nearest, a tie to the even, and a sum rounded to odd rounds once.
    #[test]
    fn the_formats_round_once() {
        assert_eq!(to_half(1.0 + 2f64.powi(-11)), 1.0);
        assert_eq!(to_half(1.0 + 3.0 * 2f64.powi(-11)), 1.0 + 2f64.powi(-9));
        assert_eq!(to_half(65519.9), 65504.0);
        assert_eq!(to_half(65520.0), f64::INFINITY);
        assert_eq!(to_half(2f64.powi(-25)), 0.0);
        assert_eq!(to_half(3.0 * 2f64.powi(-25)), 2f64.powi(-23));
        // A tie of the shorter format, with a term below the longer one's last bit.
        let tie = 1.0 + 2f64.powi(-24);
        assert_eq!(Format::Float.round(tie), 1.0);
        let over = sum_to_odd(tie, 2f64.powi(-80));
        assert_eq!(Format::Float.round(over), 1.0 + 2f64.powi(-23));
    }

    /// The other neighbour of a texel's `half` is allowed where a texel is converted to one, and
    /// not in a column that holds the texel as it is stored.
    #[test]
    fn a_stored_half_is_not_let_past_its_rounding() {
        let lets = |function: &str| {
            let line = format!("k\tprecise\t0\t2\t-\t0\tf16\t{function}\t-");
            let allowed = column(line.leak()).allowances("case");
            allowed
                .iter()
                .any(|a| matches!(a.loosening, Loosening::PastHalf))
        };
        assert!(lets("half-texel"));
        assert!(!lets("texel"));
    }

    /// The conditions that leave an element out, each on an element it leaves out and on one beside
    /// it that compares.
    #[test]
    fn an_element_is_left_out_by_its_operands() {
        let tiny = 2f64.powi(-127);
        assert_eq!(judged("sin", &[1.0], false), Ok(0));
        assert_eq!(judged("sin", &[4.0], false), Err(OUTSIDE));
        assert_eq!(judged("sin", &[f64::NAN], false), Ok(0));
        assert_eq!(judged("sin", &[f64::NAN], true), Err(FAST_OPERAND));
        assert_eq!(judged("exp", &[80.0], true), Ok(2));
        assert_eq!(judged("exp", &[89.0], true), Err(FAST_ANSWER));
        assert_eq!(judged("div", &[1.0, tiny], false), Err(DENORMAL));
        assert_eq!(judged("div", &[tiny, 1.0], false), Ok(0));
        // `a * b + c` whose product's last bit the unfused form loses.
        let a = 1.0 + 2f64.powi(-12);
        assert_eq!(judged("fma", &[a, a, -1.0], false), Err(UNLIKE));
        assert_eq!(judged("fma", &[2.0, 3.0, 1.0], false), Ok(0));
        assert_eq!(judged("median3", &[1.0, f64::NAN, 2.0], false), Err(MEDIAN));
        assert_eq!(judged("median3", &[1.0, f64::NAN, 1.0], false), Ok(0));
        assert_eq!(judged("fract", &[f64::INFINITY], false), Err(FRACT));
        assert_eq!(judged("fmin", &[tiny, 0.0], false), Err(DENORMAL));
        assert_eq!(judged("fmin", &[tiny, 1.0], false), Ok(0));
        let small = 2f64.powi(-63);
        let dot = [small, 1.0, small, 1.0];
        assert_eq!(judged("dot2", &dot, false), Err(SMALL_TERM));
        assert_eq!(judged("dot2", &[1.0; 4], false), Ok(0));
        assert_eq!(judged("powr", &[1.0, f64::NAN], false), Ok(0));
        // A zero's logarithm and powers are exact, and an infinite one is left out under fast math.
        assert_eq!(judged("log2", &[-0.0], false), Ok(2));
        assert_eq!(judged("powr", &[-0.0, -0.88], false), Ok(1));
        assert_eq!(judged("powr", &[-0.0, -0.88], true), Err(FAST_ANSWER));
        assert_eq!(judged("log2", &[-1.0], false), Ok(0));
    }

    /// A texel's and an emulated filter's bounds, each at the most it lets an answer lie apart and
    /// just past it.
    #[test]
    fn a_texel_is_held_to_its_conversion() {
        let holds = |line: &'static str, metal: Value, ours: Value| {
            let every = column(line).allowances("a");
            every.iter().any(|by| by.within(&metal, &ours))
        };
        let word = |x: f32| Value::Float {
            bits: u64::from(x.to_bits()),
            width: FloatWidth::Single,
        };
        let single = |x: f64| word(x as f32);
        let texel = "k\tprecise\t0\t4\t-\t0\tf32\ttexel\t-";
        assert!(holds(texel, word(f32::from_bits(1)), single(0.0)));
        assert!(!holds(texel, single(1.0), word(1.0f32.next_up())));
        assert!(!holds(texel, single(f64::NAN), single(0.5)));
        let srgb = "k\tprecise\t0\t4\t-\t0\tf32\tsrgb-texel\t-";
        // Codes 128 and 129, and 130, decoded.
        assert!(holds(srgb, single(0.215861), single(0.219526)));
        assert!(!holds(srgb, single(0.215861), single(0.223228)));
        let code = "k\tprecise\t0\t1\t-\t0\tu8\tsrgb-code\t-";
        assert!(holds(code, Value::Uint(7), Value::Uint(8)));
        assert!(!holds(code, Value::Uint(7), Value::Uint(9)));
        let half = "k\tprecise\t0\t4\t-\t0\thalf(f32)\thalf-texel\t-";
        let step = 2f64.powi(-11);
        assert!(holds(half, single(1.0), single(1.0 - step)));
        // Below the smallest normal `half` a step is 2^-24, whatever the number.
        let least = 2f64.powi(-24);
        assert!(holds(half, single(256.0 * least), single(255.0 * least)));
        assert!(!holds(half, single(256.0 * least), single(254.0 * least)));
        assert!(holds(half, single(f64::INFINITY), single(65535.0)));
        assert!(!holds(half, single(f64::INFINITY), single(65504.0)));
        assert!(!holds(half, single(f64::INFINITY), single(-65535.0)));
        let least = "k\tprecise\t0\t4\t-\t0\tf32\tfmin\t0:f32:16:0 0:f32:16:4";
        assert!(holds(least, word(f32::from_bits(1)), single(0.0)));
        assert!(!holds(half, single(1.0), single(1.0 - 2.0 * step)));
        let bicubic = "k\tprecise\t0\t4\t-\t0\tf32\tbicubic\t-";
        assert!(holds(bicubic, single(0.5), single(0.5014)));
        assert!(!holds(bicubic, single(0.5), single(0.5015)));
        // Two axes of texels 2 apart: four 256ths, and 2/1024 for the conversion.
        let linear = "k\tprecise\t0\t4\t-\t0\tf32\tlinear\tk=2 k=2";
        assert!(holds(linear, single(0.5), single(0.517)));
        assert!(!holds(linear, single(0.5), single(0.518)));
    }

    /// A row's bytes compare as its columns' leaves, and those no column covers as they are.
    #[test]
    fn the_nodes_hold_every_byte_once() {
        let entry = "nan_arith";
        assert_eq!(of(entry, "")[0].function, "add");
        let input = [1f32, 2.0, 3.0, 0.0, 1e-40, 1e-40, 1.0, 0.0];
        let input: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
        let answer: Vec<u8> = (0..64).collect();
        let buffers = BTreeMap::from([(0, &input[..])]);
        let nodes = nodes(entry, "", &answer, &buffers).expect("the operands are there");
        let bytes = |name: &str| match &nodes.iter().find(|node| node.name == name) {
            Some(node) => match &node.observed.value {
                Value::Bytes(bytes) => bytes.clone(),
                other => panic!("{name}: {other:?}"),
            },
            None => panic!("no {name}"),
        };
        assert_eq!(bytes("0-add"), [0, 1, 2, 3]);
        let left_out = nodes.iter().find(|node| node.name == "left out");
        let Some(Value::Lines(lines)) = left_out.map(|node| &node.observed.value) else {
            panic!("the second element's denormals decide a quotient");
        };
        assert!(
            lines.contains(&format!("12-div: 1 of 2: {DENORMAL}")),
            "{lines:?}"
        );
    }
}
