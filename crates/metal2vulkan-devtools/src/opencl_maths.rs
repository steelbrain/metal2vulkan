//! OpenCL C's maths functions that MSL has not, for the tests that hold an answer to its bound: the
//! bounds of OpenCL C 1.2's table 7.2, a `double` reference, and operands to try. A function is
//! named by its OpenCL C name.

use crate::opencl_functions::Function;

use std::f64::consts::PI;

/// The operands of one call: `x`, `y` and the integer that a power or a root takes in `y`'s place.
pub type Operands = (f32, f32, i32);

/// Each function whose answer is one of a bound of them, with the bound in units of the last place.
/// OpenCL C states none of `lgamma`; its bound here is this translator's, for an operand above 0.
pub const BOUNDS: [(&str, f64); 15] = [
    ("acospi", 5.0),
    ("asinpi", 5.0),
    ("atanpi", 5.0),
    ("atan2pi", 6.0),
    ("cbrt", 2.0),
    ("erf", 16.0),
    ("erfc", 16.0),
    ("expm1", 3.0),
    ("hypot", 4.0),
    ("log1p", 2.0),
    ("logb", 0.0),
    ("pown", 16.0),
    ("rootn", 16.0),
    ("tgamma", 16.0),
    ("lgamma", 16.0),
];

/// What `stem` must answer within its bound, or `None` where its operands or its answer are where a
/// device may flush a value, where the answer is no number, or where the bound is of no use.
pub fn bounded(stem: &str, x: f32, y: f32, n: i32) -> Option<f64> {
    if !x.is_normal() {
        return None;
    }
    let want = reference(stem, f64::from(x), f64::from(y), n);
    let normal = want == 0.0 || want.abs() >= f64::from(f32::MIN_POSITIVE);
    let given = match stem {
        "atan2pi" | "hypot" => y.is_normal(),
        "rootn" => n != 0 && (x > 0.0 || n % 2 != 0),
        // `ln|gamma|` has zeros below 0, by which no relative bound holds.
        "lgamma" => x > 0.0,
        _ => true,
    };
    (want.is_finite() && normal && given).then_some(want)
}

/// `erfc(x)` for `x` from 0.5 on, by its continued fraction from the end back.
fn erfc_far(x: f64) -> f64 {
    let fraction = (1..=400).rev().fold(x, |t, k| x + f64::from(k) / 2.0 / t);
    (-x * x).exp() / PI.sqrt() / fraction
}

/// `erf(x)` by its series, for `x` below 3.
fn erf_near(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for k in 1..200 {
        let k = f64::from(k);
        term *= x * x * 2.0 / (2.0 * k + 1.0);
        sum += term;
    }
    sum * 2.0 / PI.sqrt() * (-x * x).exp()
}

fn erf(x: f64) -> f64 {
    match x.abs() < 2.0 {
        true => erf_near(x),
        false => (1.0 - erfc_far(x.abs())).copysign(x),
    }
}

fn erfc(x: f64) -> f64 {
    match x {
        x if x > 1.0 => erfc_far(x),
        x if x < -2.0 => 2.0 - erfc_far(-x),
        x => 1.0 - erf_near(x),
    }
}

/// `ln(gamma(x))` for a positive `x`: Stirling's series after steps up to 20.
fn ln_gamma(mut x: f64) -> f64 {
    let mut steps = 1.0;
    while x < 20.0 {
        steps *= x;
        x += 1.0;
    }
    let z = 1.0 / (x * x);
    let series = (1.0 / 12.0 - z * (1.0 / 360.0 - z * (1.0 / 1260.0 - z / 1680.0))) / x;
    (x - 0.5) * x.ln() - x + 0.5 * (2.0 * PI).ln() + series - steps.ln()
}

fn gamma(x: f64) -> f64 {
    match x > 0.5 {
        true => ln_gamma(x).exp(),
        // `sin(pi x)` of `x`'s distance to the nearest integer.
        false => {
            let n = x.round();
            let sine = (PI * (x - n)).sin() * if n.rem_euclid(2.0) == 0.0 { 1.0 } else { -1.0 };
            PI / (sine * gamma(1.0 - x))
        }
    }
}

/// The function `stem`'s value for `x` and, where it takes one, `y` or `n`.
pub fn reference(stem: &str, x: f64, y: f64, n: i32) -> f64 {
    match stem {
        "acospi" => x.acos() / PI,
        "asinpi" => x.asin() / PI,
        "atanpi" => x.atan() / PI,
        "atan2pi" => x.atan2(y) / PI,
        "cbrt" => x.cbrt(),
        "erf" => erf(x),
        "erfc" => erfc(x),
        "expm1" => x.exp_m1(),
        "hypot" => x.hypot(y),
        "lgamma" | "lgamma_r" => match x > 0.0 {
            true => ln_gamma(x),
            false => gamma(x).abs().ln(),
        },
        "log1p" => x.ln_1p(),
        "logb" => x.abs().log2().floor(),
        "pown" => match x < 0.0 && n % 2 != 0 {
            true => -(x.abs().ln() * f64::from(n)).exp(),
            false => (x.abs().ln() * f64::from(n)).exp(),
        },
        "rootn" => (x.abs().ln() / f64::from(n)).exp().copysign(x),
        "tgamma" => gamma(x),
        "remainder" | "remquo" => {
            let n = (x / y).round_ties_even();
            x - n * y
        }
        _ => panic!("no maths function: {stem}"),
    }
}

/// `remquo(x, y)`, and the quotient's low seven bits with its sign; `None` where the quotient is no
/// exact `double`, or an operand is none a device keeps.
pub fn remquo(x: f32, y: f32) -> Option<(f32, i32)> {
    if !x.is_normal() || !y.is_normal() || (x / y).abs() > 2e8 {
        return None;
    }
    let (dx, dy) = (f64::from(x), f64::from(y));
    let mut whole = (dx / dy).round_ties_even();
    let mut left = (-whole).mul_add(dy, dx);
    // The division rounded across a half.
    let half = dy.abs() / 2.0;
    if left.abs() > half || (left.abs() == half && whole % 2.0 != 0.0) {
        let by = (left * dy).signum();
        whole += by;
        left -= by * dy;
    }
    let value = match left == 0.0 {
        true => 0.0_f32.copysign(x),
        false => left as f32,
    };
    let low = (whole.abs() as u64 & 0x7f) as i32;
    let low = if (x < 0.0) != (y < 0.0) { -low } else { low };
    (value == 0.0 || value.is_normal()).then_some((value, low))
}

/// The distance of `got` from `want` in units of `want`'s last place as a `float`.
pub fn ulps(got: f32, want: f64) -> f64 {
    let near = want as f32;
    if near.is_infinite() || got.is_infinite() {
        return match got == near || (got.is_infinite() && want.abs() > 3.4028e38) {
            true => 0.0,
            false => f64::INFINITY,
        };
    }
    let exponent = want.abs().log2().floor().max(-126.0);
    (f64::from(got) - want).abs() / (exponent - 23.0).exp2()
}

/// `xorshift` words.
pub fn words() -> impl FnMut() -> u32 {
    let mut state = 0x9e37_79b9_u32;
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    }
}

/// Operands of the function `stem` from three of `next`'s words: now and then any `float`, and else
/// within the range the function changes in.
pub fn operands(stem: &str, mut next: impl FnMut() -> u32) -> Operands {
    let within =
        |bits: u32, low: f32, high: f32| low + (high - low) * (bits as f32 / 4_294_967_296.0);
    let any = |bits: u32| f32::from_bits(bits);
    let (a, b, c) = (next(), next(), next());
    let mixed = |low: f32, high: f32| match c % 3 {
        0 => any(a),
        _ => within(a, low, high),
    };
    let x = match stem {
        "acospi" | "asinpi" => mixed(-1.0, 1.0),
        "atanpi" | "atan2pi" | "hypot" | "cbrt" | "logb" => mixed(-8.0, 8.0),
        "erf" => mixed(-4.0, 4.0),
        "erfc" => mixed(-4.0, 10.2),
        "expm1" => mixed(-20.0, 88.8),
        "log1p" => mixed(-1.0, 4.0),
        "tgamma" => mixed(-35.0, 35.1),
        "lgamma" | "lgamma_r" => mixed(0.01, 40.0),
        "pown" | "rootn" => mixed(-3.0, 3.0),
        _ => mixed(-1000.0, 1000.0),
    };
    let y = match c % 5 {
        0 | 1 => any(b),
        _ => within(b, -8.0, 8.0),
    };
    let n = match c % 7 {
        0 => b.cast_signed(),
        1..4 => (b % 41).cast_signed() - 20,
        _ => (b % 4001).cast_signed() - 2000,
    };
    (x, y, n)
}

/// What each buffer of `function` holds before a dispatch of it on the operands `of`: them, then
/// zeros.
#[must_use]
pub fn held(function: &Function, of: &[Operands]) -> Vec<Vec<u8>> {
    let mut held = vec![of.iter().flat_map(|(x, ..)| x.to_le_bytes()).collect()];
    held.extend(function.operands.get(1).map(|second| {
        let words = of.iter().map(|(_, y, n)| match second.is_float() {
            true => y.to_le_bytes(),
            false => n.to_le_bytes(),
        });
        words.flatten().collect()
    }));
    held.resize(function.buffers().len(), vec![0; of.len() * 4]);
    held
}
