//! A texture buffer's swizzle, applied in the shader.
//!
//! A texel-buffer view has no component mapping, and a texture buffer's resource ID says nothing of
//! its swizzle (`docs/RESOURCE-ID.md`). So a function compiled under
//! `LoweringInputs::texel_swizzles` looks up what each texture buffer it reads was made with, by the
//! index of its resource ID: a table in device memory at the pushed `PushField::TexelSwizzles`, one
//! [`TexelSwizzle`](crate::metal::resource_word::TexelSwizzle) an index, 0 for each channel's
//! own. The index is the slot's or the handle's alike, so a texture reached either way, or by a
//! merge of both, takes its own.

use super::{words, ImageRef};
use crate::lower::emit::EmitCx;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, Constant, ConvOp, MemAccess, Type as SType};

/// The words a read of a texture buffer adds under the input, at most: its entry's address and
/// load, and each lane's source and choice, for its texel and again for its border texel, in both
/// arms of a site of `texture::words`.
pub(super) const TEXEL_SWIZZLE_WORDS: u32 = 4 * 384;

/// The entry (a `u32`) of the texture buffer `image` names.
pub(super) fn entry(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: ImageRef,
) -> BResult<SValue> {
    let (element, _) = words::element_word(cx, fb, image)?;
    let (u32_, u64_) = (fb.uint_ty(32)?, fb.uint_ty(64)?);
    let table = cx.push_field(fb, PushField::TexelSwizzles)?;
    let element = fb.convert(ConvOp::UConvert, element, u64_)?;
    let four = fb.u64_value(4)?;
    let at = fb.binary(BinOp::IMul, element, four)?;
    let at = fb.binary(BinOp::IAdd, table, at)?;
    let place = fb.device_place_read_only(at, u32_)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

/// Texel `x` (four lanes of `float`, `half` or a 32-bit integer) as a texture buffer of entry
/// `entry` reads it: each lane the channel its source names, 0 or 1.
pub(super) fn applied(fb: &mut FunctionBuilder<'_>, x: SValue, entry: SValue) -> BResult<SValue> {
    use crate::spirv::error::{BuildError, TypeRule};
    let ty = fb.value_ty(x)?;
    let not_a_texel = || BuildError::Type(TypeRule::FunctionSignature);
    let elem = match fb.module().types().get(ty)? {
        SType::Vector { elem, len: 4 } => *elem,
        _ => return Err(not_a_texel()),
    };
    let one = match fb.module().types().get(elem)? {
        SType::Float { width: 32 } => u64::from(1.0f32.to_bits()),
        SType::Float { width: 16 } => 0x3c00,
        SType::Int { width: 32, .. } => 1,
        _ => return Err(not_a_texel()),
    };
    let one = fb.scalar_value(elem, one)?;
    let nil = fb.module().constant(Constant::Null { ty: elem })?;
    let nil = fb.module().const_value(nil)?;
    let (three, four, five, seven) = (
        fb.u32_value(3)?,
        fb.u32_value(4)?,
        fb.u32_value(5)?,
        fb.u32_value(7)?,
    );
    let mut lanes = Vec::with_capacity(4);
    for lane in 0..4u32 {
        let shift = fb.u32_value(3 * lane)?;
        let field = fb.binary(BinOp::ShiftRightLogical, entry, shift)?;
        let field = fb.binary(BinOp::BitwiseAnd, field, seven)?;
        let own = fb.u32_value(lane)?;
        let source = fb.binary(BinOp::BitwiseXor, field, own)?;
        let channel = fb.binary(BinOp::BitwiseAnd, source, three)?;
        let channel = fb.vector_extract_dynamic(x, channel)?;
        let is_one = fb.binary(BinOp::IEqual, source, five)?;
        let constant = fb.select(is_one, one, nil)?;
        let named = fb.binary(BinOp::ULessThan, source, four)?;
        lanes.push(fb.select(named, channel, constant)?);
    }
    fb.composite_construct(ty, &lanes)
}
