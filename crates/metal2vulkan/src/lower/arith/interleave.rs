//! The bit interleave: `air.interleave`, `air.deinterleave` and `llvm.agx2.shfl`, by the
//! mask-and-shift steps that move the halves of ever smaller groups of bits. SPIR-V has no
//! instruction for either; every step is exact on every device.
//!
//! Both halves of a pair are held in one two-lane `u32` vector, so the steps run once for both. A
//! `ulong` is two words of them: no 64-bit shift is emitted.

use crate::lower::arith::legal::{Form, Held};
use crate::lower::arith::ops::{low_word, splat, ty};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp};

/// The steps, widest first: how far a group's upper half moves, and the bits it and the lower half
/// then hold.
const STEPS: [(u8, u64); 4] = [
    (8, 0x00FF_00FF),
    (4, 0x0F0F_0F0F),
    (2, 0x3333_3333),
    (1, 0x5555_5555),
];

/// `lanes` lanes of `bits` bits, held in 32.
pub fn narrow(bits: u8, lanes: u8) -> Form {
    Form {
        held: Held::Int {
            bits,
            container: 32,
        },
        lanes,
    }
}

/// The form of the pair whose bits a word of form `word` holds.
pub fn pair(word: Form) -> Form {
    narrow(word.bits() / 2, 2)
}

/// `x op k` in every lane of `f`.
fn by(fb: &mut FunctionBuilder<'_>, f: Form, op: BinOp, x: Value, k: u64) -> BResult<Value> {
    let k = splat(fb, f, k)?;
    fb.binary(op, x, k)
}

/// The low `f.bits()` bits of each lane of `x` (at most 16, held zero-extended) at the even bits of
/// that lane's word, bit `i` at bit `2i`.
pub fn spread(fb: &mut FunctionBuilder<'_>, f: Form, mut x: Value) -> BResult<Value> {
    for (step, mask) in STEPS {
        if step < f.bits() {
            let up = by(fb, f, BinOp::ShiftLeftLogical, x, u64::from(step))?;
            let both = fb.binary(BinOp::BitwiseOr, x, up)?;
            x = by(fb, f, BinOp::BitwiseAnd, both, mask)?;
        }
    }
    Ok(x)
}

/// [`spread`]'s inverse: the even bits of each lane's word, of `2 * f.bits()` bits, as the low bits
/// of the lane.
fn gather(fb: &mut FunctionBuilder<'_>, f: Form, x: Value) -> BResult<Value> {
    // A step's groups after it are the groups before the next wider one.
    let mut x = by(fb, f, BinOp::BitwiseAnd, x, 0x5555_5555)?;
    let mut masks = STEPS.iter().rev().map(|(_, mask)| *mask).skip(1);
    for (step, _) in STEPS.iter().rev() {
        if *step < f.bits() {
            let down = by(fb, f, BinOp::ShiftRightLogical, x, u64::from(*step))?;
            let both = fb.binary(BinOp::BitwiseOr, x, down)?;
            x = by(
                fb,
                f,
                BinOp::BitwiseAnd,
                both,
                masks.next().unwrap_or(0xFFFF),
            )?;
        }
    }
    Ok(x)
}

/// The word of at most 32 bits whose even bits are lane 0 of `x` (form `f`) and odd bits lane 1.
fn join(fb: &mut FunctionBuilder<'_>, f: Form, x: Value) -> BResult<Value> {
    let x = spread(fb, f, x)?;
    let even = fb.composite_extract(x, &[0])?;
    let odd = fb.composite_extract(x, &[1])?;
    let odd = by(fb, narrow(32, 1), BinOp::ShiftLeftLogical, odd, 1)?;
    fb.binary(BinOp::BitwiseOr, even, odd)
}

/// [`join`]'s inverse on word `w`.
fn part(fb: &mut FunctionBuilder<'_>, f: Form, w: Value) -> BResult<Value> {
    let odd = by(fb, narrow(32, 1), BinOp::ShiftRightLogical, w, 1)?;
    let t = ty(fb, f)?;
    let x = fb.composite_construct(t, &[w, odd])?;
    gather(fb, f, x)
}

/// `air.interleave`: the pair `x` (form [`pair`] of `word`) as the word whose even bits are lane
/// 0's and odd bits lane 1's.
pub fn interleave(fb: &mut FunctionBuilder<'_>, word: Form, x: Value) -> BResult<Value> {
    if word.container() == 32 {
        return join(fb, pair(word), x);
    }
    let half = narrow(16, 2);
    let low = by(fb, half, BinOp::BitwiseAnd, x, 0xFFFF)?;
    let high = by(fb, half, BinOp::ShiftRightLogical, x, 16)?;
    let low = join(fb, half, low)?;
    let high = join(fb, half, high)?;
    let t = ty(fb, pair(word))?;
    let words = fb.composite_construct(t, &[low, high])?;
    let t = ty(fb, word)?;
    fb.convert(ConvOp::Bitcast, words, t)
}

/// `air.deinterleave`: word `w`'s even bits as lane 0 and its odd bits as lane 1.
pub fn deinterleave(fb: &mut FunctionBuilder<'_>, word: Form, w: Value) -> BResult<Value> {
    if word.container() == 32 {
        return part(fb, pair(word), w);
    }
    let half = narrow(16, 2);
    let low = low_word(fb, w)?;
    let high = by(fb, word, BinOp::ShiftRightLogical, w, 32)?;
    let high = low_word(fb, high)?;
    let low = part(fb, half, low)?;
    let high = part(fb, half, high)?;
    let high = by(fb, half, BinOp::ShiftLeftLogical, high, 16)?;
    fb.binary(BinOp::BitwiseOr, low, high)
}

/// An upper estimate of the SPIR-V words of [`interleave`] or [`deinterleave`] of a word of form
/// `word`: for each 32 bits of it four steps of three instructions of 5 words and the few
/// instructions around them, and a 64-bit word's splitting or joining.
pub fn words(word: Form) -> u32 {
    if word.container() == 32 {
        120
    } else {
        280
    }
}
