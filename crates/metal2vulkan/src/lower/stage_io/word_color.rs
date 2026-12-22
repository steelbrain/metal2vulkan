//! A fragment function's color outputs to attachments the device renders through a word view
//! (`LoweringInputs::word_colors`, `metal::format::WordAttachment`).
//!
//! Such an attachment is a view of the texture's bits as the unsigned integer format of its word,
//! so the function writes each `float` or `half` output to one as the word Metal stores for it,
//! through an output variable of one unsigned 32-bit component ([`plan`], [`encode`]): each
//! channel's value rounded to `half` to nearest even, clamped to `[0, 1]` (a NaN 0), times the
//! channel's maximum code, rounded to nearest even, and the codes packed into their fields (the
//! measurement is `metal::format::WordAttachment`'s). The interface variable keeps the Metal
//! output's type (`StageIo::outputs`), which link checks against the attachment's format as for
//! any other color.
//!
//! The product of a `half` in `[0, 1]` and a maximum code of at most 6 bits is exact in `f32`
//! (eleven significant bits times six), so `RoundEven` of it is Metal's code: its only ties are
//! the products at one half, which Metal stores even.
//!
//! An `RGB9E5Float` word takes a `float` output's word: the mantissas truncated under the largest
//! channel's exponent (`texture::rgb9e5_word`, the rule of its kernel writes). A `half` output's
//! mantissas are rounded half up, the exponent raised where the largest reaches 512, from the
//! `float` the `half` was converted from, under fast math and without it (`WordAttachment`'s
//! docs). Where the output's `half` at a return is a conversion of a `float` that nothing else
//! reads, the conversion is held as that `float` (`ArithPlan::float_held_conversions`), which the
//! encode rounds: Metal's word. A `half` no conversion reaches, such as one the function loads, is
//! the value Metal rounds too. Where the output's `half` reaches a conversion any other way
//! (through a phi, a select, a lane's move, or a conversion read elsewhere too), the encode rounds
//! the `half`, and the module records `PrecisionNote::HalfOutputPrecision` ([`plan`]): the word
//! can differ from Metal's only where a channel's `float` lies within half a `half` step of a tie
//! of its mantissa, by one code (at the largest channel's tie of 511.5, the exponent and every
//! mantissa).

//! An integer output to such an attachment is Metal's pipeline error: it is not encoded, and link
//! refuses it (`ColorAttachment`).

use crate::air::intrinsics::{AirIntrinsic, NumKind, PackFormat};
use crate::air::ir::{Callee, CastOp, InstId, InstKind, Type as AirType, Value as AirValue};
use crate::error::Error;
use crate::lower::arith::color_write::half_rounded;
use crate::lower::arith::ops::{fsplat, splat, ty};
use crate::lower::arith::{pack, FloatFmt, Form, Held};
use crate::lower::select::SelectCx;
use crate::metal::format::WordAttachment;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::stage_io::{IoNumeric, IoType};
use crate::pipeline::sym::Stage;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, UnOp};

/// Plan output `f` (dual-source `index`, returned field `field`) of a fragment function to color
/// attachment `color`: where `LoweringInputs::word_colors` lists the attachment and the output is
/// `float` or `half` of dual-source index 0, record the attachment on the interface
/// (`StageIo::word_colors`) and the encode each return stores (`StageIoPlan::words_written`), and
/// give the word's type the output variable is declared with (`StageIo::declared_type`). `None`
/// where the output is stored as it is: another attachment's, or an integer output (link refuses
/// it). A `half` output to an `RGB9E5Float` word takes [`plan_half_shared_exponent`].
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    (index, field): (u32, u32),
    f: Form,
) -> Result<Option<IoType>, Error> {
    if cx.stage != Stage::Fragment || index != 0 {
        return Ok(None);
    }
    let Some(word) = cx.inputs.word_colors.get(&color).copied() else {
        return Ok(None);
    };
    if !matches!(f.float_fmt(), Some(FloatFmt::F32 | FloatFmt::Half)) {
        return Ok(None);
    }
    if word == WordAttachment::Rgb9e5 && f.float_fmt() == Some(FloatFmt::Half) {
        plan_half_shared_exponent(cx, field);
    }
    cx.families
        .stage_io
        .interface
        .word_colors
        .insert(color, word);
    cx.families.stage_io.words_written.insert(color, word);
    match word {
        // An 8-bit sRGB word encodes by the device's conversion.
        WordAttachment::Srgb8 { .. } => {
            cx.precision.insert(PrecisionNote::DevicePackConversion);
        }
        WordAttachment::Rgb9e5 => {}
        // A packed channel takes a NaN as 0 by `OpIsNan` ([`encode`]).
        WordAttachment::Packed16 { .. } => cx.families.arith.tests_nan(),
    }
    Ok(Some(IoType {
        numeric: IoNumeric::Uint,
        components: 1,
        source_bits: 32,
        bfloat: false,
    }))
}

/// Plan a `half` output at returned field `field` to an `RGB9E5Float` word (the module docs): the
/// conversions [`half_words`] finds are held as the `float` they convert
/// (`ArithPlan::float_held_conversions`), so the encode rounds that `float`, as Metal's store does;
/// where a return's field may hold a conversion's `half` the encode rounds instead, the module
/// records `PrecisionNote::HalfOutputPrecision`.
fn plan_half_shared_exponent(cx: &mut SelectCx<'_>, field: u32) {
    let words = half_words(cx, field);
    cx.families.arith.float_held_conversions.extend(words.held);
    if words.rounded {
        cx.precision.insert(PrecisionNote::HalfOutputPrecision);
    }
}

/// Whether a `half` output to color `color` (dual-source `index`, returned field `field`) of a
/// module that names its math mode stores Metal's word at every return: the attachment an
/// `RGB9E5Float` word (`LoweringInputs::word_colors`), and every return's field a conversion
/// [`half_words`] holds as its `float`. Metal's store rounds that `float` under fast math and
/// without it alike (the conformance cases `shared-exponent-draw-converted` and `-safe`), so the
/// output's precision note (`arith::output_precision`) has nothing to record.
pub(super) fn stores_metals_word(
    cx: &SelectCx<'_>,
    color: u32,
    (index, field): (u32, u32),
) -> bool {
    let word = cx.inputs.word_colors.get(&color) == Some(&WordAttachment::Rgb9e5);
    if cx.stage != Stage::Fragment || index != 0 || !word || cx.entry.compile.fast_math.is_none() {
        return false;
    }
    let words = half_words(cx, field);
    !words.rounded && !words.held.is_empty()
}

/// What a `half` output at returned field `field` to an `RGB9E5Float` word holds at the entry's
/// returns ([`half_words`]).
struct HalfWords {
    /// The conversions of a `float` to `half` held as that `float`: at each return whose field is
    /// a conversion ([`converted_float`]) that nothing else reads, through insertions into the
    /// returned struct that nothing else reads.
    held: Vec<InstId>,
    /// Whether some return's field reaches a conversion otherwise (through a phi, a select, a
    /// lane's move or an insertion, or a conversion read elsewhere too), or is built by an
    /// instruction [`inserted_member`] does not follow: its encode rounds the conversion's `half`,
    /// which may store a word apart from Metal's. A field no conversion reaches is a `half` the
    /// function holds as it is, whose word is Metal's.
    rounded: bool,
}

/// The entry's returns' [`HalfWords`] for returned field `field`.
fn half_words(cx: &SelectCx<'_>, field: u32) -> HalfWords {
    let module = &cx.entry.module;
    let returns_struct =
        module
            .func(cx.entry.func)
            .is_some_and(|func| match module.types().get(func.ty) {
                Some(AirType::Function { ret, .. }) => {
                    matches!(module.types().get(*ret), Some(AirType::Struct { .. }))
                }
                _ => false,
            });
    let body = cx.body;
    let mut uses = vec![0u32; body.insts.len()];
    for inst in body.insts.values() {
        inst.kind.for_each_value(|v| {
            if let AirValue::Inst(d) = v {
                if let Some(n) = uses.get_mut(d.raw() as usize) {
                    *n = n.saturating_add(1);
                }
            }
        });
    }
    let once = |v: AirValue| match v {
        AirValue::Inst(d) => uses.get(d.raw() as usize) == Some(&1),
        _ => false,
    };
    let mut words = HalfWords {
        held: Vec::new(),
        rounded: false,
    };
    for inst in body.insts.values() {
        let InstKind::Ret(Some(returned)) = &inst.kind else {
            continue;
        };
        let member = match returns_struct {
            false => Some((*returned, true)),
            true => inserted_member(cx, *returned, field, &once),
        };
        match member {
            Some((AirValue::Inst(i), true))
                if once(AirValue::Inst(i)) && converted_float(cx, AirValue::Inst(i)).is_some() =>
            {
                words.held.push(i);
            }
            Some((v, _)) => words.rounded |= reaches_conversion(cx, v),
            None => words.rounded = true,
        }
    }
    words
}

/// The value insertions into the returned struct `v` write at member `field`, and whether every
/// struct from `v` down to that insertion is read once (`once`): by the next insertion, or by the
/// return. `None` where an instruction this does not follow builds the struct, or the member is a
/// constant's.
fn inserted_member(
    cx: &SelectCx<'_>,
    mut v: AirValue,
    field: u32,
    once: &impl Fn(AirValue) -> bool,
) -> Option<(AirValue, bool)> {
    let mut alone = true;
    for _ in 0..=cx.body.insts.len() {
        let AirValue::Inst(i) = v else {
            return None;
        };
        alone &= once(v);
        match &cx.body.insts.get(i)?.kind {
            InstKind::InsertValue { agg, val, indices } => match indices[..] {
                [f] if f == field => return Some((*val, alone)),
                [f, ..] if f == field => return None,
                _ => v = *agg,
            },
            _ => return None,
        }
    }
    None
}

/// The `float` that conversion `v` to `half` converts: `v` an `fptrunc` of a `float`, or an
/// `air.convert` of a `float` to a `half` that names no rounding. `None` for any other value.
fn converted_float(cx: &SelectCx<'_>, v: AirValue) -> Option<AirValue> {
    let (from, to) = conversion(cx, v)?;
    (scalar(cx, from) == Some(AirType::Float) && scalar(cx, to) == Some(AirType::Half))
        .then_some(from)
}

/// The operand and result of `v` where it converts one float type to another: an `fptrunc`, or
/// an `air.convert` between floats that names no rounding.
fn conversion(cx: &SelectCx<'_>, v: AirValue) -> Option<(AirValue, AirValue)> {
    let AirValue::Inst(i) = v else {
        return None;
    };
    let from = match &cx.body.insts.get(i)?.kind {
        InstKind::Cast {
            op: CastOp::FPTrunc,
            v: from,
        } => *from,
        InstKind::Call(call) => match &call.callee {
            Callee::Air {
                op: AirIntrinsic::Convert(c),
                ..
            } if c.dst_kind == NumKind::Float
                && c.src_kind == NumKind::Float
                && c.src_fp8.is_none()
                && c.rounding.is_none() =>
            {
                *call.args.first()?
            }
            _ => return None,
        },
        _ => return None,
    };
    Some((from, v))
}

/// The scalar type of value `v`'s type: the element of a vector, else the type itself.
fn scalar(cx: &SelectCx<'_>, v: AirValue) -> Option<AirType> {
    let types = cx.entry.module.types();
    match types.get(cx.value_ty(v)?)? {
        AirType::Vector { elem, .. } => types.get(*elem).cloned(),
        other => Some(other.clone()),
    }
}

/// Whether value `v` holds a conversion's `half` in some lane: `v` a conversion of a float to
/// `half` ([`conversion`]), or a phi, select, freeze, lane extraction, insertion or shuffle, or
/// member extraction or insertion, of a value that does. Any other instruction computes its own
/// value.
fn reaches_conversion(cx: &SelectCx<'_>, v: AirValue) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack = vec![v];
    while let Some(v) = stack.pop() {
        let AirValue::Inst(i) = v else {
            continue;
        };
        if !seen.insert(i) {
            continue;
        }
        if conversion(cx, v).is_some() && scalar(cx, v) == Some(AirType::Half) {
            return true;
        }
        let Some(inst) = cx.body.insts.get(i) else {
            continue;
        };
        match &inst.kind {
            InstKind::Phi { incoming, .. } => stack.extend(incoming.iter().map(|&(v, _)| v)),
            InstKind::Select { t, f, .. } => stack.extend([*t, *f]),
            InstKind::Freeze(x) | InstKind::ExtractElement { vec: x, .. } => stack.push(*x),
            InstKind::InsertElement { vec, elt, .. } => stack.extend([*vec, *elt]),
            InstKind::ShuffleVector { a, b, .. } => stack.extend([*a, *b]),
            InstKind::ExtractValue { agg, .. } => stack.push(*agg),
            InstKind::InsertValue { agg, val, .. } => stack.extend([*agg, *val]),
            _ => {}
        }
    }
    false
}

/// The word Metal stores for output `x` (form `f`, `float` or `half` lanes held in 32-bit
/// containers) to a word attachment `word` (the module docs), as a `u32`. A channel the output
/// lacks is 0, a missing alpha 1. An 8-bit sRGB word encodes by the device's conversion
/// (`arith::pack::pack` of `unorm4x8_srgb`, `PrecisionNote::DevicePackConversion`). An
/// `RGB9E5Float` word takes the output's red, green and blue (`texture::rgb9e5_word`): a `float`
/// output's mantissas truncated, a `half` output's rounded half up from the value its lanes hold
/// (the `float` of a conversion [`plan`] holds unrounded, else the `half`).
pub(crate) fn encode(
    fb: &mut FunctionBuilder<'_>,
    word: WordAttachment,
    (f, x): (Form, Value),
) -> BResult<Value> {
    let s = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 1,
    };
    if let WordAttachment::Rgb9e5 = word {
        let mut lanes = Vec::with_capacity(3);
        for lane in 0..3u8 {
            lanes.push(match lane < f.lanes {
                true if f.lanes == 1 => x,
                true => fb.composite_extract(x, &[u32::from(lane)])?,
                false => fsplat(fb, s, 0.0)?,
            });
        }
        let f3 = Form {
            held: Held::Float(FloatFmt::F32),
            lanes: 3,
        };
        let t = ty(fb, f3)?;
        let x3 = fb.composite_construct(t, &lanes)?;
        let half = f.float_fmt() == Some(FloatFmt::Half);
        return crate::lower::texture::rgb9e5_word(fb, x3, half);
    }
    if let WordAttachment::Srgb8 { .. } = word {
        // The output's four lanes (a lane it lacks 0), packed by the device's sRGB encode: red's byte
        // first, then green's; the word keeps the format's.
        let mut lanes = Vec::with_capacity(4);
        for lane in 0..4u8 {
            lanes.push(match lane < f.lanes {
                true if f.lanes == 1 => x,
                true => fb.composite_extract(x, &[u32::from(lane)])?,
                false => fsplat(fb, s, 0.0)?,
            });
        }
        let f4 = Form {
            held: Held::Float(FloatFmt::F32),
            lanes: 4,
        };
        let t = ty(fb, f4)?;
        let x4 = fb.composite_construct(t, &lanes)?;
        let packed = pack::pack(fb, PackFormat::Unorm4x8Srgb, f4, x4)?;
        let u = Form {
            held: Held::Int {
                bits: 32,
                container: 32,
            },
            lanes: 1,
        };
        let mask = match word.word_format() {
            crate::vk::Format::R8_UINT => 0xff,
            _ => 0xffff,
        };
        let mask = splat(fb, u, mask)?;
        return fb.binary(BinOp::BitwiseAnd, packed, mask);
    }
    let u = Form {
        held: Held::Int {
            bits: 32,
            container: 32,
        },
        lanes: 1,
    };
    let ut = ty(fb, u)?;
    let mut out = splat(fb, u, 0)?;
    for (lane, field) in word.fields().iter().enumerate() {
        let Some(field) = field else {
            continue;
        };
        let v = match u8::try_from(lane).is_ok_and(|l| l < f.lanes) {
            true if f.lanes == 1 => x,
            true => fb.composite_extract(x, &[lane as u32])?,
            false => fsplat(fb, s, if lane == 3 { 1.0 } else { 0.0 })?,
        };
        // The `half` nearest the value (a `half` output is one already), a NaN 0, in `[0, 1]`.
        let h = half_rounded(fb, s, v)?;
        let is_nan = fb.unary(UnOp::IsNan, h)?;
        let zero = fsplat(fb, s, 0.0)?;
        let h = fb.select(is_nan, zero, h)?;
        let one = fsplat(fb, s, 1.0)?;
        let h = fb.glsl(GlslOp::NClamp, &[h, zero, one])?;
        let m = fsplat(fb, s, f64::from((1u32 << field.bits) - 1))?;
        let p = fb.binary_no_contraction(BinOp::FMul, h, m)?;
        let c = fb.glsl(GlslOp::RoundEven, &[p])?;
        let c = fb.convert(ConvOp::ConvertFToU, c, ut)?;
        let c = match field.shift {
            0 => c,
            shift => {
                let shift = splat(fb, u, u64::from(shift))?;
                fb.binary(BinOp::ShiftLeftLogical, c, shift)?
            }
        };
        out = fb.binary(BinOp::BitwiseOr, out, c)?;
    }
    Ok(out)
}
