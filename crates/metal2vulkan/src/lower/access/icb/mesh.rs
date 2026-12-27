//! What a function encodes of an indirect command buffer's mesh draws (`render_command`): the
//! words of a draw and of an object or a mesh buffer in the command's record
//! (`pipeline::IndirectMeshLayout`), and, as facts of the function ([`RuntimeFact`]), what the
//! pipeline that draws the command is asked for and no record holds.
//!
//! - `draw_mesh_threadgroups` and `draw_mesh_threads` write the draw in both forms a command's
//!   state may draw it in, as an encoding by the CPU does: the object threadgroups with an object
//!   function, and the launcher's one workgroup with its mesh threadgroups without one; and both
//!   functions' regions. A threadgroup side of 0 or past Metal's 1024 draws nothing in the forms
//!   that run it. Each threadgroup size the function names as a constant, through selects and phis
//!   too, is a fact ([`RuntimeFact::EncodedMeshThreadgroup`]).
//! - `set_object_buffer` and `set_mesh_buffer` write the slot's word, as the other functions'
//!   setters do.
//! - `set_object_threadgroup_memory_length` is a fact alone.
//!
//! Only a buffer of mesh draws has the mark in its header (`pipeline::indirect_meshes`), and in one
//! of any other commands these write nothing. `set_fragment_buffer` and `reset` write a buffer of
//! either kind by the parent module's own words.

use super::dispatch::{integers, lanes, packed, side_of, sizes, MOST_SIDE};
use super::put_words;
use crate::air::ir::{Value, ValueId};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::{IndirectMeshLayout as Records, Stage, NONUNIFORM};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, Type as SType};

/// SPIR-V words of a mesh draw's encoding, an upper estimate past the header's reads.
pub const WORDS: u32 = 1_600;

/// States the threadgroup sizes that reach `object` and `mesh`, a draw's.
pub(super) fn state_sizes(cx: &mut SelectCx<'_>, object: Value, mesh: Value) {
    for (stage, size) in [(Stage::Object, object), (Stage::Mesh, mesh)] {
        for size in sizes(cx, size) {
            cx.facts
                .insert(RuntimeFact::EncodedMeshThreadgroup { stage, size });
        }
    }
}

/// States the object threadgroup memory a command is given: the lengths that reach `length` at the
/// indices that reach `index`.
pub(super) fn state_lengths(cx: &mut SelectCx<'_>, length: Value, index: Value) {
    let (lengths, indices) = (integers(cx, length), integers(cx, index));
    for &index in &indices {
        for &length in &lengths {
            cx.facts
                .insert(RuntimeFact::EncodedObjectMemory { index, length });
        }
    }
}

/// Whether the header's `word`, the `u64` at its reset index address, is a buffer of mesh draws',
/// and its low `u32`.
fn marked(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<(SValue, SValue)> {
    let u32_ = fb.uint_ty(32)?;
    let word = fb.convert(ConvOp::UConvert, word, u32_)?;
    let (mark, zero) = (fb.u32_value(Records::MARK)?, fb.u32_value(0)?);
    let bit = fb.binary(BinOp::BitwiseAnd, word, mark)?;
    Ok((fb.binary(BinOp::INotEqual, bit, zero)?, word))
}

/// Where the word of slot `slot` of the object function, or of the mesh function (`mesh`), lies in
/// a command (a `u32`), and whether the command holds it, of a buffer whose header's word is `word`.
pub(super) fn slot(
    fb: &mut FunctionBuilder<'_>,
    word: SValue,
    (slot, mesh): (SValue, bool),
) -> BResult<(SValue, SValue)> {
    let (holds, word) = marked(fb, word)?;
    let mask = fb.u32_value((1 << Records::SLOTS_BITS) - 1)?;
    let count = |fb: &mut FunctionBuilder<'_>, from: u32| {
        let from = fb.u32_value(from)?;
        let count = fb.binary(BinOp::ShiftRightLogical, word, from)?;
        fb.binary(BinOp::BitwiseAnd, count, mask)
    };
    let object = count(fb, Records::SLOTS_FROM)?;
    let (count, place) = match mesh {
        false => (object, slot),
        true => {
            let count = count(fb, Records::SLOTS_FROM + Records::SLOTS_BITS)?;
            (count, fb.binary(BinOp::IAdd, object, slot)?)
        }
    };
    let bound = fb.binary(BinOp::ULessThan, slot, count)?;
    let holds = fb.binary(BinOp::LogicalAnd, holds, bound)?;
    let eight = fb.u32_value(Records::SLOT_BYTES)?;
    let place = fb.binary(BinOp::IMul, place, eight)?;
    let regions = fb.u32_value(Records::REGION_BYTES)?;
    Ok((fb.binary(BinOp::IAdd, regions, place)?, holds))
}

/// A threadgroup size as a draw's words hold it.
struct Size {
    /// Its sides, 1 for one no region holds.
    sides: [SValue; 3],
    /// They, as a region packs them.
    nominal: SValue,
    /// Whether a region holds every one.
    held: SValue,
}

/// The size `v` (a `uint3`).
fn size(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, v: ValueId) -> BResult<Size> {
    let mut sides = lanes(cx, fb, v)?;
    let bool_ = fb.module().ty(SType::Bool)?;
    let mut held = fb.scalar_value(bool_, 1)?;
    let mut nominal = fb.u32_value(0)?;
    let most = fb.u32_value(MOST_SIDE)?;
    for (side, shift) in sides.iter_mut().zip([0, 10, 20]) {
        let (own, of) = side_of(fb, *side, most)?;
        held = fb.binary(BinOp::LogicalAnd, held, own)?;
        nominal = packed(fb, nominal, of, shift)?;
        *side = of;
    }
    Ok(Size {
        sides,
        nominal,
        held,
    })
}

/// Puts in `stores` the words of a draw of `grid` at threadgroup sizes `object` and `mesh` (each a
/// `uint3`), `grid` in threads where `threads`, of the command at `command` whose slots' words end
/// at `token`. Answers whether the header's `word` is a buffer of mesh draws'.
pub(super) fn put_draw(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (command, token, word): (SValue, SValue, SValue),
    ([grid, object, mesh], threads): ([ValueId; 3], bool),
    stores: &mut Vec<(SValue, SValue, u8)>,
) -> BResult<SValue> {
    let grid = lanes(cx, fb, grid)?;
    let (object, mesh) = (size(cx, fb, object)?, size(cx, fb, mesh)?);
    let (zero, one) = (fb.u32_value(0)?, fb.u32_value(1)?);
    let (mut objects, mut meshes) = (grid, grid);
    let mut ragged = zero;
    if threads {
        for ((objects, meshes), (object, mesh)) in
            (objects.iter_mut().zip(&mut meshes)).zip(object.sides.into_iter().zip(mesh.sides))
        {
            // The object threadgroups that cover the grid, and the mesh threadgroups it holds.
            let n = *objects;
            let whole = fb.binary(BinOp::UDiv, n, object)?;
            let left = fb.binary(BinOp::UMod, n, object)?;
            let part = fb.binary(BinOp::INotEqual, left, zero)?;
            let part = fb.select(part, one, zero)?;
            *objects = fb.binary(BinOp::IAdd, whole, part)?;
            ragged = fb.binary(BinOp::BitwiseOr, ragged, part)?;
            *meshes = fb.binary(BinOp::UDiv, n, mesh)?;
        }
    }
    let both = fb.binary(BinOp::LogicalAnd, object.held, mesh.held)?;
    let mut launches = mesh.held;
    for count in &mut objects {
        *count = fb.select(both, *count, zero)?;
    }
    for count in &mut meshes {
        *count = fb.select(mesh.held, *count, zero)?;
        let any = fb.binary(BinOp::INotEqual, *count, zero)?;
        launches = fb.binary(BinOp::LogicalAnd, launches, any)?;
    }
    let launcher = [fb.select(launches, one, zero)?; 3];
    let flag = fb.u32_value(NONUNIFORM)?;
    let ragged = fb.binary(BinOp::IMul, ragged, flag)?;
    let [x, y, z] = match threads {
        true => grid,
        false => [zero; 3],
    };
    let regions = [
        [zero, zero, zero, object.nominal, x, y, z, ragged],
        [zero, zero, zero, mesh.nominal, zero, zero, zero, zero],
    ];
    for (at, region) in Records::REGIONS.into_iter().zip(regions) {
        put_words(fb, stores, (command, at), &region)?;
    }
    let counts = [objects, launcher, meshes].concat();
    put_words(fb, stores, (token, Records::COUNTS_PAST_SLOTS), &counts)?;
    Ok(marked(fb, word)?.0)
}
