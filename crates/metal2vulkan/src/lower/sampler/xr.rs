// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! Linear-light sampling of a single-level 2D BGR10_XR_sRGB slot. Vulkan
//! sees UNORM codes. A linear sample of those codes would apply the
//! transfer to their mean. Decode each tap through the slot's swizzle
//! and substitute border values in linear light.
//!
//! The site keeps the device sample, including its implicit derivatives.
//! One routine per binding, texel type and offset shape reads the slot
//! and handles both paths. Only ordinary values cross the call.

use crate::lower::emit::EmitCx;
use crate::lower::texture::extended_unorm::{self as xr, Lanes, Word};
use crate::metal::bicubic::BicubicTexels;
use crate::metal::sampler::SamplerWord;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp, ImageQuery};

use super::bicubic::{
    footprint_of_image, missing_routine, scalar, value, Addressing, Bits, TapBase, Taps, Tys,
};
use super::routine::{Shape, XrLinear};
use super::{chroma, emit, SampleOp, Sampling};

/// The slot and sampler tests, two axes of addresses, four fetches and
/// transfer calls, and the bilinear mix on Metal's signed grid.
pub(super) const WORDS: u32 = 704
    + super::linear::WORD_WORDS
    + 2 * (super::position::POSITION_WORDS
        + super::position::MODE_POSITION_WORDS
        + super::position::OFFSET_RULE_WORDS)
    + 4 * super::linear::WORD_TAP_WORDS
    + 4 * crate::lower::texture::extended_unorm::ARM_WORDS
    + super::linear::PLANE_WORDS;

/// Pass the device sample, original coordinate, sampler word and any
/// texel offset. All values of an offset share one routine.
pub(super) fn sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    r: XrLinear,
    sampled: SValue,
) -> BResult<SValue> {
    let SampleOp::Sample { offset, .. } = &s.op else {
        return Err(cx.fail("an XR filter without a sample"));
    };
    let coord = emit::plane_coord(cx, fb, s)?;
    let word = match chroma::sampler_word(cx, fb, s)? {
        chroma::Word::Read(word) => word,
        chroma::Word::Known(w) => {
            let c = fb.u32_const(w)?;
            value(fb, c)?
        }
    };
    let mut args = vec![sampled, coord, word];
    let (constant, dynamic) = chroma::offsets(cx, fb, offset.as_ref(), 2)?;
    if let Some(k) = constant {
        args.push(emit::const_offset(fb, k)?);
    }
    if let Some((offset, _)) = dynamic {
        args.push(offset);
    }
    let types = args
        .iter()
        .map(|&v| fb.value_ty(v))
        .collect::<BResult<Vec<_>>>()?;
    let shape = Shape::XrLinear(r);
    let id = match cx.sampling.get(&shape, &types) {
        Some(id) => id,
        None => {
            let mut scope = cx.for_new_function();
            // Share only the transfer functions of this module, never
            // a value remembered in another function.
            scope.xr_transfers.clone_from(&cx.xr_transfers);
            let made = define(&mut scope, fb.module(), r, &types);
            cx.xr_transfers.extend(&scope.xr_transfers);
            cx.adopt(scope);
            let id = made?;
            cx.sampling.insert(shape, types, id);
            id
        }
    };
    fb.call(id, &args)?.ok_or_else(missing_routine)
}

fn define<'a>(
    cx: &mut EmitCx<'a>,
    mb: &mut ModuleBuilder,
    r: XrLinear,
    types: &[TypeId],
) -> BResult<FuncId> {
    let [rgba, uv, u, tail @ ..] = types else {
        return Err(cx.fail("an XR filter missing its arguments"));
    };
    let mut fb = mb.kept_routine(*rgba)?;
    let sampled = fb.param(*rgba)?;
    let coord = fb.param(*uv)?;
    let word = fb.param(*u)?;
    let offset = match (r.offset, tail) {
        (false, []) => None,
        (true, [ty]) => Some((fb.param(*ty)?, 2)),
        _ => return Err(cx.fail("an XR filter missing its offset")),
    };
    let t = Tys::new(&mut fb)?;
    let (img, sampling) = emit::identity_image(cx, &mut fb, r.key)?;
    let texture = crate::lower::texture::identity_word(cx, &mut fb, r.key.texture)?;
    let srgb = xr::srgb_slot(&mut fb, texture)?;
    let levels = fb.query(ImageQuery::Levels, img)?;
    let one = fb.u32_const(1)?;
    let one = value(&mut fb, one)?;
    let single = fb.binary(BinOp::IEqual, levels, one)?;
    let filter = fb.binary(BinOp::LogicalAnd, srgb, single)?;
    let filter = if matches!(r.key.sampler, crate::pipeline::sym::SamplerRef::Slot(_)) {
        // Anisotropy and different min and mag filters still need the device.
        let mask = fb.u32_const(SamplerWord::LINEAR | SamplerWord::ANISOTROPIC)?;
        let mask = value(&mut fb, mask)?;
        let have = fb.binary(BinOp::BitwiseAnd, word, mask)?;
        let want = fb.u32_const(SamplerWord::LINEAR)?;
        let want = value(&mut fb, want)?;
        let linear = fb.binary(BinOp::IEqual, have, want)?;
        fb.binary(BinOp::LogicalAnd, filter, linear)?
    } else {
        filter
    };
    let slot = Word::Slot(r.key.texture);
    let yes: ArmFn<'_, EmitCx<'a>> = Box::new(|fb, cx| {
        let taps = Taps {
            addressing: Addressing::Word { word, axes: 2 },
            offset: None,
            span: &[0, 1],
            base: TapBase::Quantized,
            level: None,
        };
        // Each lane's three border bits already follow the view swizzle.
        let shift = fb.u32_const(BicubicTexels::BORDER)?;
        let shift = value(fb, shift)?;
        let bits = Bits(fb.binary(BinOp::ShiftLeftLogical, texture, shift)?);
        let fp = footprint_of_image(
            fb,
            &t,
            (coord, None, offset),
            (img, sampling.combined()),
            bits,
            &taps,
        )?;
        let [a, b, c, d, kx, ky] = super::extended::quad(cx, fb, &t, &fp, |fb, cx, site| {
            let (at, inside) = fp.site(fb, site)?;
            let raw = fp.read(fb, img, at)?;
            let decoded = xr::decoded(cx, fb, slot, raw, (Lanes::Texel, xr::Source::Texel), None)?;
            fp.border(fb, decoded, inside)
        })?;
        let v = xr_weighted(fb, &t, [a, b, c, d], kx, ky)?;
        let v = if r.half { xr_half(fb, &t, v)? } else { v };
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let no: ArmFn<'_, EmitCx<'a>> = Box::new(move |fb, cx| {
        let x = xr::decoded(
            cx,
            fb,
            slot,
            sampled,
            (Lanes::Texel, xr::Source::Filtered),
            None,
        )?;
        Ok(ArmEnd::FallThrough(vec![x]))
    });
    let Merged(merged) = fb.if_(cx, filter, yes, Some(no))?;
    let [x] = merged[..] else {
        return Err(cx.fail("a linear XR filter without its result"));
    };
    fb.ret(Some(x))?;
    fb.finish()
}

/// Round the grid result to half with ties away from zero. Any nonzero
/// step has magnitude at least 2^-13 and below 2, within the normal half
/// range. Add half of a step in the significand and drop the low 13 bits.
/// A carry increments the exponent for either sign, and zero stays zero.
fn xr_half(fb: &mut FunctionBuilder<'_>, t: &Tys, x: SValue) -> BResult<SValue> {
    let ty = fb.module().ty(crate::spirv::ir::Type::Vector {
        elem: t.u32_,
        len: 4,
    })?;
    let splat = |fb: &mut FunctionBuilder<'_>, bits| {
        let c = scalar(fb, t.u32_, bits)?;
        let c = value(fb, c)?;
        fb.composite_construct(ty, &[c; 4])
    };
    let bits = fb.convert(ConvOp::Bitcast, x, ty)?;
    let bias = splat(fb, 0x1000)?;
    let keep = splat(fb, 0xffff_e000)?;
    let up = fb.binary(BinOp::IAdd, bits, bias)?;
    let rounded = fb.binary(BinOp::BitwiseAnd, up, keep)?;
    fb.convert(ConvOp::Bitcast, rounded, t.vec4)
}

/// The product weights are in 65536ths, the values in 8192nds. Metal
/// rounds each signed term down to 1/512 of a value step, then
/// rounds to a whole step, ties up. Measured on an M4 Pro: every pair of
/// 256ths over 1,048,576 four-texel footprints, three colour channels each.
/// Rounding the sum alone misses a step near a tie. All four terms fit i32
/// even before their shifts (the largest lane is below 2).
fn xr_weighted(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    [a, b, c, d]: [SValue; 4],
    x: SValue,
    y: SValue,
) -> BResult<SValue> {
    use crate::lower::arith::extended_range::per_lane_f;
    let ints = fb.module().ty(crate::spirv::ir::Type::Vector {
        elem: t.i32_,
        len: 4,
    })?;
    let splat = |fb: &mut FunctionBuilder<'_>, bits| {
        let v = scalar(fb, t.i32_, bits)?;
        let v = value(fb, v)?;
        fb.composite_construct(ints, &[v; 4])
    };
    let scale = per_lane_f(fb, [8192.0; 4])?;
    let seven = splat(fb, 7)?;
    let term = |fb: &mut FunctionBuilder<'_>, v, dx, dy| {
        let w = fb.binary(BinOp::IMul, dx, dy)?;
        let w = fb.convert(ConvOp::Bitcast, w, t.i32_)?;
        let w = fb.composite_construct(ints, &[w; 4])?;
        let steps = fb.binary(BinOp::FMul, v, scale)?;
        let steps = fb.convert(ConvOp::ConvertFToS, steps, ints)?;
        let product = fb.binary(BinOp::IMul, steps, w)?;
        fb.binary(BinOp::ShiftRightArithmetic, product, seven)
    };
    let unit = scalar(fb, t.u32_, 256)?;
    let unit = value(fb, unit)?;
    let left = fb.binary(BinOp::ISub, unit, x)?;
    let top = fb.binary(BinOp::ISub, unit, y)?;
    let a = term(fb, a, left, top)?;
    let b = term(fb, b, x, top)?;
    let c = term(fb, c, left, y)?;
    let d = term(fb, d, x, y)?;
    let ab = fb.binary(BinOp::IAdd, a, b)?;
    let cd = fb.binary(BinOp::IAdd, c, d)?;
    let sum = fb.binary(BinOp::IAdd, ab, cd)?;
    let half = splat(fb, 256)?;
    let nine = splat(fb, 9)?;
    let rounded = fb.binary(BinOp::IAdd, sum, half)?;
    let steps = fb.binary(BinOp::ShiftRightArithmetic, rounded, nine)?;
    let steps = fb.convert(ConvOp::ConvertSToF, steps, t.vec4)?;
    let step = per_lane_f(fb, [1.0 / 8192.0; 4])?;
    fb.binary(BinOp::FMul, steps, step)
}
