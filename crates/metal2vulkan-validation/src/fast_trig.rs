//! Metal's bound on the fast trigonometric functions, held on every run of the public case that
//! probes them.
//!
//! The product computes fast `sin`, `cos` and `tan` with the device's own instructions, and fast
//! `sinpi`, `cospi` and `tanpi` with its `Sin` and `Cos` around their exact reduction. The note it
//! records for them, [`PrecisionNote::NativeTranscendentals`], has no bound of its own, so a
//! differing word of theirs is a noted difference whatever its value. MSL Table 8.2 bounds them:
//! `sin` and `cos` within `2^-13` on `[-pi, pi]`, `sinpi` and `cospi` on `[-1, 1]`, `tan` as
//! `sin(x) * (1 / cos(x))` and `tanpi` as `tan(x * pi)`. [`bounded`] takes the notes away from a
//! word of [`CASE`] outside that bound, so the word is a mismatch where it differs from Metal's.
//! Outside those domains, and for a tangent whose cosine may be zero within its bound, Metal states
//! no accuracy, and the note stands.
//!
//! [`PrecisionNote::NativeTranscendentals`]: metal2vulkan::pipeline::PrecisionNote::NativeTranscendentals

use crate::case::AuthoredCase;
use crate::observation_contract::words::{OutputWords, WordFacts};
use base64::Engine as _;
use std::f64::consts::PI;

/// The case `math-library-accuracy-at-1024-operand-pairs-under-fast-math`, over the public fixture
/// `trn_math_fast`: thread `t` reads `x`, element `2t` of buffer 0, and writes 32 words from word
/// `32t`.
const CASE: &str = "f6524207c4b2f5cd7ef709315414acfd46e960e6fc38a42e23f38550bc8be9f5";
const WORDS_A_THREAD: usize = 32;

/// Table 8.2's absolute error of the sine and the cosine.
const BOUND: f64 = 1.0 / 8192.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    Sin,
    Cos,
    Tan,
}

/// Each fast trigonometric word of a thread: its offset among the thread's words, what it
/// computes, and whether of `x * pi` instead of `x`.
const FUNCTIONS: [(usize, Function, bool); 8] = [
    (0, Function::Sin, false),
    (1, Function::Cos, false),
    (2, Function::Tan, false),
    (3, Function::Sin, false),
    (4, Function::Cos, false),
    (26, Function::Sin, true),
    (27, Function::Cos, true),
    (28, Function::Tan, true),
];

/// `words` of an observation of `case` whose output is `candidate`, a word of [`CASE`] outside
/// Metal's bound reached by no note.
pub(crate) fn bounded(case: &AuthoredCase, words: OutputWords, candidate: &[u8]) -> OutputWords {
    if case.case_id != CASE {
        return words;
    }
    let operands = (case.buffers.iter())
        .find(|buffer| buffer.binding == 0)
        .and_then(|buffer| buffer.bytes_b64.as_deref())
        .and_then(|bytes| {
            let bytes = base64::engine::general_purpose::STANDARD.decode(bytes);
            bytes.ok()
        })
        .unwrap_or_default();
    let operands = floats(&operands);
    let words = (floats(candidate).iter().enumerate())
        .map(|(index, &value)| {
            let (thread, offset) = (index / WORDS_A_THREAD, index % WORDS_A_THREAD);
            let function = FUNCTIONS.iter().find(|function| function.0 == offset);
            // An operand the case does not state bounds nothing in, so nothing excuses its words.
            let x = operands.get(2 * thread).copied();
            match (function, x) {
                (Some(&(_, function, of_pi)), Some(x)) if within(function, of_pi, x, value) => {
                    words.word(index)
                }
                (Some(_), _) => WordFacts::UNWRITTEN,
                (None, _) => words.word(index),
            }
        })
        .collect();
    OutputWords {
        words,
        written_words: None,
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| f32::from_le_bytes(*word)).collect()
}

/// Whether `value` is an answer Table 8.2 admits for `function` of `x`, or of `x * pi`; so is
/// every value where it states no accuracy.
fn within(function: Function, of_pi: bool, x: f32, value: f32) -> bool {
    let (x, value) = (f64::from(x), f64::from(value));
    let (angle, edge) = if of_pi { (x * PI, 1.0) } else { (x, PI) };
    // A NaN is outside every domain.
    if !(-edge..=edge).contains(&x) {
        return true;
    }
    // Beside the bound, what the steps around the sine and the cosine round: `x * pi`, and the
    // tangent's reciprocal and product. Each is under 2^-22 of its value.
    let slack = |of: f64| BOUND + of.abs() * f64::from(f32::EPSILON) * 4.0;
    let (sine, cosine) = angle.sin_cos();
    match function {
        Function::Sin => (value - sine).abs() <= slack(1.0),
        Function::Cos => (value - cosine).abs() <= slack(1.0),
        Function::Tan => {
            let range = |of: f64| [of - slack(1.0), of + slack(1.0)];
            let [low, high] = range(cosine);
            if low <= 0.0 && high >= 0.0 {
                return true;
            }
            let quotients = range(sine).map(|sine| [sine / low, sine / high]);
            let quotients = quotients.as_flattened();
            let least = quotients.iter().copied().fold(f64::INFINITY, f64::min);
            let most = quotients.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let rounding = |of: f64| of.abs() * f64::from(f32::EPSILON) * 4.0;
            (least - rounding(least)..=most + rounding(most)).contains(&value)
        }
    }
}

#[cfg(test)]
mod tests;
