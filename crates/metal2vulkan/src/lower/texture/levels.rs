//! The levels of a storage texture an argument buffer holds.
//!
//! A storage image's descriptor is a view of one level, and an argument buffer's texture is known
//! by its resource ID alone, which says nothing of the views of its other levels. So an access
//! through a handle at a level other than the constant 0 looks them up by the index of the ID: a
//! table in device memory at the pushed `PushField::HandleLevels`, one
//! [`HandleLevels`] an index. Its run is the one a slot of the same texture reads
//! (`PushField::TextureLevelBase`), with the same clamp and test of the level; an entry of 0 is a
//! texture of one level.
//!
//! Level 0 is the texture's own element, never the run's: the accesses at the constant level 0 and
//! the atomics take it there, and Vulkan's memory model has a shader's barrier order the accesses
//! made through one descriptor and none made through two (Appendix B, "Reference" and
//! "Location-Ordered").

use crate::lower::emit::EmitCx;
use crate::metal::resource_word::HandleLevels;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, MemAccess};

/// The words a level of a handle's texture adds to an access, at most, in each of the arms a
/// `float` access may have (a padded plane's and another format's views').
pub(super) const WORDS: u32 = 3 * 96;

/// The element of set 1's storage array that holds level `level` of the texture at index `element`,
/// and whether the texture has the level: past its last one the element is the last one's.
pub(super) fn element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    element: SValue,
    level: SValue,
) -> BResult<(SValue, SValue)> {
    let (first, last) = entry(cx, fb, PushField::HandleLevels, element)?;
    let within = fb.binary(BinOp::ULessThanEqual, level, last)?;
    let level = fb.glsl(GlslOp::UMin, &[level, last])?;
    let zero = fb.u32_value(0)?;
    let own = fb.binary(BinOp::IEqual, level, zero)?;
    let at = fb.binary(BinOp::IAdd, first, level)?;
    Ok((fb.select(own, element, at)?, within))
}

/// The element of set 1's storage array that holds the 64-bit view of level `level` (`None`: 0) of
/// the `ulong` texture at index `element` (`PushField::HandleWords`), and whether the texture has
/// the level: past its last one the element is the last one's. A texture made for no atomic, which
/// has no such view, answers element 0, the null descriptor.
pub(super) fn words_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    element: SValue,
    level: Option<SValue>,
) -> BResult<(SValue, Option<SValue>)> {
    let (first, last) = entry(cx, fb, PushField::HandleWords, element)?;
    let Some(level) = level else {
        return Ok((first, None));
    };
    let within = fb.binary(BinOp::ULessThanEqual, level, last)?;
    let level = fb.glsl(GlslOp::UMin, &[level, last])?;
    Ok((fb.binary(BinOp::IAdd, first, level)?, Some(within)))
}

/// The entry of the texture at index `element` in the table whose address `table` pushes, a
/// [`HandleLevels`]: the first element of its run, and its last level.
fn entry(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    table: PushField,
    element: SValue,
) -> BResult<(SValue, SValue)> {
    let (u32_, u64_) = (fb.uint_ty(32)?, fb.uint_ty(64)?);
    let table = cx.push_field(fb, table)?;
    let index = fb.convert(ConvOp::UConvert, element, u64_)?;
    let four = fb.u64_value(4)?;
    let at = fb.binary(BinOp::IMul, index, four)?;
    let at = fb.binary(BinOp::IAdd, table, at)?;
    let place = fb.device_place_read_only(at, u32_)?;
    let aligned = MemAccess {
        aligned: Some(4),
        ..MemAccess::default()
    };
    let entry = fb.load(place, aligned)?;
    let mask = fb.u32_value((1 << HandleLevels::LAST_SHIFT) - 1)?;
    let first = fb.binary(BinOp::BitwiseAnd, entry, mask)?;
    let shift = fb.u32_value(HandleLevels::LAST_SHIFT)?;
    let last = fb.binary(BinOp::ShiftRightLogical, entry, shift)?;
    Ok((first, last))
}
