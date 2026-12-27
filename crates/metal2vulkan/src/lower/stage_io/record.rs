//! A function compiled under `LoweringInputs::indirect_records`: what an indirect command buffer's
//! command states, read from the command's own record (`pipeline::IndirectDrawLayout`), for an
//! execution that runs its commands as the draws of one multi-draw.
//!
//! **The record.** The command is the draw's index in its multi-draw past the multi-draw's first
//! command (`PushField::IndirectBase`): a vertex function reads `DrawIndex` and adds it, a
//! post-tessellation one reads the patch input its control stage hands on
//! (`TessellationStage::COMMAND_LOCATION`), a fragment function the flat varying its vertex
//! function stores ([`IoRole::IndirectCommand`](crate::pipeline::stage_io::IoRole)). Its record lies
//! that many records past the device address `PushField::IndirectRecords`, a record's bytes
//! told by `PushField::IndirectLayout` ([`IndirectDrawLayout::push_word`]).
//!
//! **Buffer slots.** The word of a slot the commands bind themselves (`PushField::SlotGuestBase`)
//! is the one the record holds, any other slot's the pushed one ([`slot_words`]): one select by the
//! pushed counts, over a load whose address is inside the record either way.
//!
//! **An indexed command** is a draw without an index buffer: its
//! `VkDrawIndexedIndirectCommand`'s first four words are the draw's `VkDrawIndirectCommand`, so
//! the draw runs `indexCount` vertices from vertex `firstIndex`, and its first instance is the
//! command's vertex offset. The vertex function reads the index at its `VertexIndex` in the
//! index buffer the record names (a `u16` one from the aligned word that holds it), unchecked,
//! and takes for `[[vertex_id]]` that index plus the vertex offset, for `[[base_vertex]]` the vertex
//! offset, for `[[base_instance]]` the record's first instance and for `[[instance_id]]` the
//! draw's instance from it ([`builtin_value`]). No vertex is shared between two triangles, and
//! nothing restarts, so a consumer draws commands of indexed strips through an index buffer it
//! binds, their word not that of indexed draws: their builtins are then the draw's own.
//!
//! **Spilled slots of a function that reads no record.** A vertex function compiled under
//! `LoweringInputs::indirect_range` alone is pushed each slot word its command binds, a token a
//! word. The words its push window does not hold lie in its parameter block, which every command
//! of an execution shares, so it reads those in its command's record too, found by the buffer's
//! header (`PushField::CommandHeader`, [`spilled_slot_words`]).
//!
//! A direct draw is pushed a layout word of 0 and the address of a record of zeros: its slots and
//! its builtins are its own.
//!
//! **A kernel** (`pipeline::IndirectDispatchLayout`) runs one command a dispatch, each pushed its
//! own record's address at `PushField::IndirectRecords`. Its buffer slots are found as a draw's
//! are, and the regions its builtins and its stage-in fetch read are the record's: the dispatch's
//! words (`PushField::DispatchRegion`) and the address of the stage-in region's
//! (`PushField::StageInRegionAddress`), which nothing pushes ([`regions`]).
//!
//! **An object, mesh or fragment function of a mesh render pipeline**, compiled under
//! `LoweringInputs::mesh_records` (`pipeline::IndirectMeshLayout`), is pushed its own command's
//! record too, one draw a command: the draw comes first in it, at one place whatever slots the
//! commands hold, so a direct draw's record is a draw alone, and an object or mesh function reads
//! its region there ([`mesh_region`]). Each function's slots follow, counted by its byte of the
//! layout word.

use crate::lower::emit::{CommandMemo, EmitCx};
use crate::pipeline::interface::{PushLoc, PushPlacement};
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::pipeline::{IndirectDispatchLayout, IndirectDrawLayout, IndirectMeshLayout};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp, IoDir, MemAccess, Type as SType};

use crate::lower::access::region_value;
use crate::lower::select::SelectCx;

use super::fetch::load_raw_builtin;
use super::{IoObject, Link, Place};

/// Where a function reads its command's index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommandIndex {
    /// A vertex function: `DrawIndex`, stage-IO object `index`, plus `PushField::IndirectBase`.
    Draw { index: usize },
    /// A post-tessellation vertex function: the command patch input (`lower::tessellation`).
    Patch,
    /// A fragment function: the varying its vertex function stores, stage-IO object `object`.
    Varying { object: usize },
    /// A kernel: none, as `PushField::IndirectRecords` is its own command's record. The regions it
    /// reads there: its dispatch's, and its stage-in region.
    Own { regions: [bool; 2] },
    /// A function of a mesh render pipeline: none, as a kernel. Whether it reads its region there.
    Mesh { region: bool },
}

/// What a function compiled under `LoweringInputs::indirect_records` reads of its command (the
/// module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CommandRecord {
    pub index: CommandIndex,
    /// The varying a vertex function stores the command's index to at entry.
    pub output: Option<usize>,
    /// The `BaseInstance` object of a vertex function that reads a draw's vertex or instance, whose
    /// builtins are its command's.
    pub base_instance: Option<usize>,
}

/// The builtins of a draw an indexed command states its own way.
pub(super) const COMMAND_BUILTINS: [crate::spv::BuiltIn; 4] = [
    crate::spv::BuiltIn::VertexIndex,
    crate::spv::BuiltIn::InstanceIndex,
    crate::spv::BuiltIn::BaseVertex,
    crate::spv::BuiltIn::BaseInstance,
];

/// The regions a kernel reads of its record, in the order [`CommandIndex::Own`] says which.
const REGIONS: [PushField; 2] = [PushField::DispatchRegion, PushField::StageInRegionAddress];

/// Plan what a kernel compiled under `LoweringInputs::indirect_records`, or a function of a mesh
/// render pipeline compiled under `LoweringInputs::mesh_records`, reads of its command's record:
/// its place and layout, pushed, and there the regions it would be pushed; nothing for a function
/// that takes neither a region nor a buffer argument. Called once every other field is planned, before
/// the slots' forms are.
pub(crate) fn plan_own(cx: &mut SelectCx<'_>) {
    let index = match cx.stage {
        Stage::Kernel if cx.inputs.indirect_records => CommandIndex::Own {
            regions: REGIONS.map(|region| cx.push.remove(&region)),
        },
        Stage::Object | Stage::Mesh | Stage::Fragment if cx.inputs.mesh_records => {
            use crate::air::abi::ParamRole::{ArgumentBuffer, Buffer};
            // An object function reads its region whatever it asks (`access::object_region`), which is
            // planned with its slots, after this.
            let region = cx.push.remove(&PushField::DispatchRegion) || cx.stage == Stage::Object;
            let mut params = cx.entry.ep.params.iter();
            if !region && !params.any(|p| matches!(p.role, Buffer(_) | ArgumentBuffer(_))) {
                return;
            }
            CommandIndex::Mesh { region }
        }
        _ => return,
    };
    cx.push.insert(PushField::IndirectRecords);
    cx.push.insert(PushField::IndirectLayout);
    cx.families.stage_io.record = Some(CommandRecord {
        index,
        output: None,
        base_instance: None,
    });
}

/// The buffer slots of vertex placement `placement` whose words lie in the parameter block.
fn spilled_slots(placement: &PushPlacement) -> impl Iterator<Item = SlotRef> + '_ {
    (placement.fields.iter()).filter_map(|placed| match (placed.field, placed.loc) {
        (PushField::SlotGuestBase(slot), PushLoc::ArgumentTable { .. })
            if slot.class == SlotClass::Buffer =>
        {
            Some(slot)
        }
        _ => None,
    })
}

/// Plan where a vertex function made for indirect command buffers that reads no record finds the
/// words of its slots past its push window, `placement` its fields' places (the module docs):
/// whether it takes the field, and its fields are to be placed again.
pub(crate) fn plan_spilled_slots(cx: &mut SelectCx<'_>, placement: &PushPlacement) -> bool {
    let of_commands =
        cx.stage == Stage::Vertex && cx.inputs.indirect_range && !cx.inputs.indirect_records;
    of_commands
        && spilled_slots(placement).next().is_some()
        && cx.push.insert(PushField::CommandHeader)
}

/// The access of a record's words: every field is a multiple of 4.
fn words() -> MemAccess {
    MemAccess {
        aligned: Some(4),
        ..MemAccess::default()
    }
}

/// `bits` bits of `word` from bit `at`.
fn field(fb: &mut FunctionBuilder<'_>, word: SValue, at: u32, bits: u32) -> BResult<SValue> {
    let shifted = match at {
        0 => word,
        _ => {
            let at = fb.u32_value(at)?;
            fb.binary(BinOp::ShiftRightLogical, word, at)?
        }
    };
    let mask = fb.u32_value((1 << bits) - 1)?;
    fb.binary(BinOp::BitwiseAnd, shifted, mask)
}

/// The command's index in its buffer, a `u32`, made once in the function's first block.
pub(super) fn command(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    cx.command_value(fb, CommandMemo::Index, |cx, fb| {
        let Some(record) = cx.plan.families.stage_io.record else {
            return Err(cx.fail("a command read without its plan"));
        };
        match record.index {
            CommandIndex::Draw { index } => {
                let draw = load_raw_builtin(cx, fb, index)?;
                let base = cx.push_field(fb, PushField::IndirectBase)?;
                fb.binary(BinOp::IAdd, draw, base)
            }
            CommandIndex::Patch => crate::lower::tessellation::command(cx, fb),
            CommandIndex::Varying { object } => {
                let g = super::global(cx, object)?;
                let p = fb.module().global_value(g)?;
                fb.load(p, MemAccess::default())
            }
            CommandIndex::Own { .. } | CommandIndex::Mesh { .. } => {
                Err(cx.fail("a command read by its index whose record is pushed"))
            }
        }
    })
}

/// The command the draw of a vertex function compiled under `LoweringInputs::indirect_range` is, a
/// `u32`: the one whose record it reads ([`command`]), or the one it is pushed.
pub(super) fn executed(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    if cx.plan.families.stage_io.record.is_some() {
        return command(cx, fb);
    }
    let sequence = cx.push_field(fb, PushField::IndirectSequence)?;
    let base = cx.push_field(fb, PushField::IndirectBase)?;
    fb.binary(BinOp::IAdd, sequence, base)
}

/// The vertex slots the header at the pushed address `header` counts, a `u32`, and the header's
/// address moved by the command's place among the commands, a `u64`: the command's record lies
/// `IndirectDrawLayout::HEADER_BYTES` past it. A header of zeros counts none and moves nothing.
fn past_header(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    header: PushField,
) -> BResult<(SValue, SValue)> {
    let header = cx.push_field(fb, header)?;
    let command = executed(cx, fb)?;
    let u32_ = fb.uint_ty(32)?;
    let u64_ = fb.uint_ty(64)?;
    let word = |fb: &mut FunctionBuilder<'_>, at: u32| {
        let at = fb.u64_value(u64::from(at))?;
        let place = fb.binary(BinOp::IAdd, header, at)?;
        let place = fb.device_place_read_only(place, u32_)?;
        fb.load(place, words())
    };
    let count = word(fb, IndirectDrawLayout::VERTEX_SLOTS_AT)?;
    let bytes = word(fb, IndirectDrawLayout::STRIDE_AT)?;
    let command = fb.convert(ConvOp::UConvert, command, u64_)?;
    let bytes = fb.convert(ConvOp::UConvert, bytes, u64_)?;
    let past = fb.binary(BinOp::IMul, command, bytes)?;
    let moved = fb.binary(BinOp::IAdd, header, past)?;
    Ok((count, moved))
}

/// Makes the word of each spilled slot of a vertex function that reads no record the one its
/// command's record holds, where the command binds the slot itself (the module docs): one select by
/// the header's count, over a load inside the record or the header either way. A command past the
/// execution range is still one of the buffer's.
fn spilled_slot_words(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let plan = cx.plan;
    if !(plan.push.fields.iter()).any(|placed| placed.field == PushField::CommandHeader) {
        return Ok(());
    }
    let (count, record) = past_header(cx, fb, PushField::CommandHeader)?;
    for slot in spilled_slots(&plan.push) {
        let index = fb.u32_value(slot.index)?;
        let own = fb.binary(BinOp::ULessThan, index, count)?;
        let at = IndirectDrawLayout::HEADER_BYTES + IndirectDrawLayout::SLOT_BYTES * slot.index;
        let at = fb.u64_value(u64::from(at))?;
        let zero = fb.u64_value(0)?;
        let at = fb.select(own, at, zero)?;
        slot_word(cx, fb, (slot, own), (record, at))?;
    }
    Ok(())
}

/// Makes buffer slot `slot`'s word the one `at` bytes past `record` where `own`, its own pushed
/// one otherwise.
fn slot_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (slot, own): (SlotRef, SValue),
    (record, at): (SValue, SValue),
) -> BResult<()> {
    let place = fb.binary(BinOp::IAdd, record, at)?;
    let u32_ = fb.uint_ty(32)?;
    let pair = fb.module().ty(SType::Vector { elem: u32_, len: 2 })?;
    let place = fb.device_place_read_only(place, pair)?;
    let held = fb.load(place, words())?;
    let field = PushField::SlotGuestBase(slot);
    let pushed = cx.push_field(fb, field)?;
    let word = fb.select(own, held, pushed)?;
    cx.replace_push_field(fb, field, word);
    Ok(())
}

/// Makes the stride of each buffer of `LoweringInputs::command_strides` the one the command's
/// record holds, where the command binds the buffer itself, before anything fetches an attribute
/// and past the test of the execution range: a command in it is the buffer's.
///
/// The header at `PushField::CommandStrides` counts the vertex slots and the bytes of a command: a
/// slot past the count, every slot under a direct draw's header of zeros, has the pushed stride.
pub(super) fn strides(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let plan = cx.plan;
    let dynamic = &plan.families.stage_io.command_strides;
    if dynamic.is_empty() {
        return Ok(());
    }
    let (count, record) = past_header(cx, fb, PushField::CommandStrides)?;
    let u32_ = fb.uint_ty(32)?;
    let u64_ = fb.uint_ty(64)?;
    // The first stride's offset from the header's address, past the header and the vertex slots.
    let slot_bytes = fb.u32_value(IndirectDrawLayout::SLOT_BYTES)?;
    let first = fb.binary(BinOp::IMul, count, slot_bytes)?;
    let first_command = fb.u32_value(IndirectDrawLayout::HEADER_BYTES)?;
    let first = fb.binary(BinOp::IAdd, first, first_command)?;
    for placed in &plan.push.fields {
        let field = placed.field;
        let PushField::VertexBufferStride(slot) = field else {
            continue;
        };
        if !dynamic.contains(&slot) {
            continue;
        }
        let index = fb.u32_value(slot)?;
        let own = fb.binary(BinOp::ULessThan, index, count)?;
        let at = fb.u32_value(4 * slot)?;
        let at = fb.binary(BinOp::IAdd, first, at)?;
        let zero = fb.u32_value(0)?;
        let at = fb.select(own, at, zero)?;
        let at = fb.convert(ConvOp::UConvert, at, u64_)?;
        let place = fb.binary(BinOp::IAdd, record, at)?;
        let place = fb.device_place_read_only(place, u32_)?;
        let held = fb.load(place, words())?;
        let pushed = cx.push_field(fb, field)?;
        let stride = fb.select(own, held, pushed)?;
        cx.replace_push_field(fb, field, stride);
    }
    Ok(())
}

/// The device address of the command's record, a `u64`, made once in the function's first block.
fn address(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    cx.command_value(fb, CommandMemo::Address, |cx, fb| {
        let records = cx.push_field(fb, PushField::IndirectRecords)?;
        let record = cx.plan.families.stage_io.record;
        let own = |record: CommandRecord| {
            let own = matches!(record.index, CommandIndex::Own { .. });
            own || matches!(record.index, CommandIndex::Mesh { .. })
        };
        if record.is_some_and(own) {
            return Ok(records);
        }
        let layout = cx.push_field(fb, PushField::IndirectLayout)?;
        let command = command(cx, fb)?;
        record_address(fb, records, layout, command)
    })
}

/// The device address of command `command`'s record, `records` the buffer's first and `layout` its
/// layout word (`PushField::IndirectRecords`, `PushField::IndirectLayout`).
pub(crate) fn record_address(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    layout: SValue,
    command: SValue,
) -> BResult<SValue> {
    let slots = slot_bytes(fb, layout)?;
    let tail = fb.u64_value(u64::from(IndirectDrawLayout::TAIL_BYTES))?;
    let stride = fb.binary(BinOp::IAdd, slots, tail)?;
    let u64_ = fb.uint_ty(64)?;
    let command = fb.convert(ConvOp::UConvert, command, u64_)?;
    let offset = fb.binary(BinOp::IMul, command, stride)?;
    fb.binary(BinOp::IAdd, records, offset)
}

/// The bytes of a record's slot words, a `u64`: where its fields past them start.
pub(crate) fn slot_bytes(fb: &mut FunctionBuilder<'_>, layout: SValue) -> BResult<SValue> {
    let slots = field(fb, layout, 0, IndirectDrawLayout::PUSHED_BITS)?;
    let size = fb.u32_value(IndirectDrawLayout::SLOT_BYTES)?;
    let bytes = fb.binary(BinOp::IMul, slots, size)?;
    let u64_ = fb.uint_ty(64)?;
    fb.convert(ConvOp::UConvert, bytes, u64_)
}

/// The value of type `ty` at byte `at` past the slot words of the record at `record`.
pub(crate) fn load_past_slots(
    fb: &mut FunctionBuilder<'_>,
    record: SValue,
    layout: SValue,
    at: u32,
    ty: TypeId,
) -> BResult<SValue> {
    let slots = slot_bytes(fb, layout)?;
    let mut place = fb.binary(BinOp::IAdd, record, slots)?;
    if at != 0 {
        let at = fb.u64_value(u64::from(at))?;
        place = fb.binary(BinOp::IAdd, place, at)?;
    }
    let place = fb.device_place_read_only(place, ty)?;
    fb.load(place, words())
}

/// Makes each buffer slot's word the one its command holds, where the command binds the slot itself
/// (the module docs), in the function's first block once the push fields are loaded there.
pub(crate) fn slot_words(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    if cx.plan.families.stage_io.record.is_none() {
        return spilled_slot_words(cx, fb);
    }
    let plan = cx.plan;
    let record = plan.families.stage_io.record;
    let of_mesh = record.is_some_and(|of| matches!(of.index, CommandIndex::Mesh { .. }));
    let slots = (plan.push.fields.iter()).filter_map(|placed| match placed.field {
        PushField::SlotGuestBase(slot) if slot.class == SlotClass::Buffer => Some(slot),
        _ => None,
    });
    let mut own_slots = None;
    for slot in slots {
        let record = address(cx, fb)?;
        let layout = cx.push_field(fb, PushField::IndirectLayout)?;
        let bits = IndirectDrawLayout::PUSHED_BITS;
        // The slots of the stage a command binds, and where the stage's words start: a fragment
        // function's end the record's slot words.
        let (count, start) = match own_slots {
            Some(own) => own,
            None => {
                let zero = fb.u32_value(0)?;
                let made = match slot.stage {
                    _ if of_mesh => mesh_slots(fb, layout, slot.stage)?,
                    Stage::Vertex | Stage::Kernel => (field(fb, layout, bits, bits)?, zero),
                    _ => {
                        let count = field(fb, layout, 2 * bits, bits)?;
                        let all = field(fb, layout, 0, bits)?;
                        (count, fb.binary(BinOp::ISub, all, count)?)
                    }
                };
                *own_slots.insert(made)
            }
        };
        let index = fb.u32_value(slot.index)?;
        let own = fb.binary(BinOp::ULessThan, index, count)?;
        let at = fb.binary(BinOp::IAdd, start, index)?;
        let size = fb.u32_value(IndirectDrawLayout::SLOT_BYTES)?;
        let mut at = fb.binary(BinOp::IMul, at, size)?;
        if of_mesh {
            let regions = fb.u32_value(IndirectMeshLayout::REGION_BYTES)?;
            at = fb.binary(BinOp::IAdd, at, regions)?;
        }
        let zero = fb.u32_value(0)?;
        let at = fb.select(own, at, zero)?;
        let u64_ = fb.uint_ty(64)?;
        let at = fb.convert(ConvOp::UConvert, at, u64_)?;
        slot_word(cx, fb, (slot, own), (record, at))?;
    }
    Ok(())
}

/// The buffer slots a mesh command binds of the function of `stage`, and where the function's
/// words start among the commands' (`IndirectMeshLayout::push_word`).
fn mesh_slots(
    fb: &mut FunctionBuilder<'_>,
    layout: SValue,
    stage: Stage,
) -> BResult<(SValue, SValue)> {
    let bits = IndirectDrawLayout::PUSHED_BITS;
    let of = match stage {
        Stage::Object => 0,
        Stage::Mesh => 1,
        _ => 2,
    };
    let mut start = fb.u32_value(0)?;
    for before in 0..of {
        let count = field(fb, layout, before * bits, bits)?;
        start = fb.binary(BinOp::IAdd, start, count)?;
    }
    Ok((field(fb, layout, of * bits, bits)?, start))
}

/// Whether the function reads its region of its command's record ([`mesh_region`]).
pub(crate) fn reads_mesh_region(cx: &EmitCx<'_>) -> bool {
    let record = cx.plan.families.stage_io.record;
    record.is_some_and(|of| matches!(of.index, CommandIndex::Mesh { region: true }))
}

/// The region of an object or mesh function its command's record holds, in place of
/// `PushField::DispatchRegion`'s value, made in the open block.
pub(crate) fn mesh_region(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let record = address(cx, fb)?;
    let [object, mesh] = IndirectMeshLayout::REGIONS;
    let at = match cx.plan.stage {
        Stage::Object => object,
        _ => mesh,
    };
    let at = fb.u64_value(u64::from(at))?;
    let place = fb.binary(BinOp::IAdd, record, at)?;
    load_region(fb, place)
}

/// The value of the region whose words lie at `place`.
fn load_region(fb: &mut FunctionBuilder<'_>, place: SValue) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let first = fb.device_place_read_only(place, uvec4)?;
    let first = fb.load(first, words())?;
    let half = fb.u64_value(16)?;
    let second = fb.binary(BinOp::IAdd, place, half)?;
    let second = fb.device_place_read_only(second, uvec4)?;
    let second = fb.load(second, words())?;
    region_value(fb, [first, second])
}

/// Makes each region a kernel's builtins and its stage-in fetch read the one its command's record
/// holds (the module docs), in the function's first block once the push fields are loaded there:
/// the dispatch's by its words, the stage-in one by its address in the record. A mesh render
/// pipeline's function has its one made there too.
pub(crate) fn regions(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let regions = match cx.plan.families.stage_io.record.map(|record| record.index) {
        Some(CommandIndex::Own { regions }) => regions,
        Some(CommandIndex::Mesh { region: true }) => {
            cx.push_field(fb, PushField::DispatchRegion)?;
            return Ok(());
        }
        _ => return Ok(()),
    };
    for (region, _) in REGIONS.into_iter().zip(regions).filter(|(_, read)| *read) {
        let record = address(cx, fb)?;
        let layout = cx.push_field(fb, PushField::IndirectLayout)?;
        let past = match region {
            PushField::StageInRegionAddress => fb.u64_value(u64::from(
                IndirectDispatchLayout::STAGE_IN_REGION_PAST_SLOTS,
            ))?,
            _ => {
                let tiles = field(fb, layout, IndirectDispatchLayout::TILES_BIT, 1)?;
                let zero = fb.u32_value(0)?;
                let tiles = fb.binary(BinOp::INotEqual, tiles, zero)?;
                let of_tiles = IndirectDispatchLayout::TILE_REGION_PAST_SLOTS;
                let of_tiles = fb.u64_value(u64::from(of_tiles))?;
                let of_groups = IndirectDispatchLayout::REGION_PAST_SLOTS;
                let of_groups = fb.u64_value(u64::from(of_groups))?;
                fb.select(tiles, of_tiles, of_groups)?
            }
        };
        let slots = slot_bytes(fb, layout)?;
        let place = fb.binary(BinOp::IAdd, record, slots)?;
        let place = fb.binary(BinOp::IAdd, place, past)?;
        if region == PushField::StageInRegionAddress {
            cx.replace_push_field(fb, region, place);
            continue;
        }
        let value = load_region(fb, place)?;
        cx.replace_push_field(fb, region, value);
    }
    Ok(())
}

/// Stores the command's index to the function's varying, where it writes one.
pub(super) fn store_command(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let output = (cx.plan.families.stage_io.record).and_then(|record| record.output);
    let Some(object) = output else {
        return Ok(());
    };
    let index = command(cx, fb)?;
    let link = Link {
        object,
        place: Place::Whole,
        form: super::fetch::u32_scalar(),
    };
    super::store(cx, fb, &link, index)
}

/// Makes the draw's builtins the command's (the module docs), each once, before anything reads
/// one.
pub(super) fn command_builtins(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let base = (cx.plan.families.stage_io.record).and_then(|record| record.base_instance);
    let Some(base) = base else {
        return Ok(());
    };
    let of = |b: crate::spv::BuiltIn| {
        (cx.plan.families.stage_io.objects.iter()).position(
            |o| matches!(o, IoObject::Builtin { builtin, dir: IoDir::Input, .. } if *builtin == b),
        )
    };
    let [vertex, instance, base_vertex, _] = COMMAND_BUILTINS.map(of);
    let record = address(cx, fb)?;
    let layout = cx.push_field(fb, PushField::IndirectLayout)?;
    let indexed = field(fb, layout, IndirectDrawLayout::INDEXED_BIT, 1)?;
    let zero = fb.u32_value(0)?;
    let indexed = fb.binary(BinOp::INotEqual, indexed, zero)?;
    // An indexed command's vertex offset lies at the draw's first instance.
    let raw_base = load_raw_builtin(cx, fb, base)?;
    if let Some(vertex) = vertex {
        let position = load_raw_builtin(cx, fb, vertex)?;
        let index = command_index(fb, (record, layout), indexed, position)?;
        let moved = fb.binary(BinOp::IAdd, index, raw_base)?;
        let value = fb.select(indexed, moved, position)?;
        cx.remember_command(fb, CommandMemo::Builtin(vertex), value);
    }
    if let Some(base_vertex) = base_vertex {
        let own = load_raw_builtin(cx, fb, base_vertex)?;
        let value = fb.select(indexed, raw_base, own)?;
        cx.remember_command(fb, CommandMemo::Builtin(base_vertex), value);
    }
    let u32_ = fb.uint_ty(32)?;
    let at = IndirectDrawLayout::FIRST_INSTANCE_PAST_SLOTS;
    let first = load_past_slots(fb, record, layout, at, u32_)?;
    let first = fb.select(indexed, first, raw_base)?;
    cx.remember_command(fb, CommandMemo::Builtin(base), first);
    if let Some(instance) = instance {
        let own = load_raw_builtin(cx, fb, instance)?;
        let from = fb.binary(BinOp::ISub, own, raw_base)?;
        let value = fb.binary(BinOp::IAdd, first, from)?;
        cx.remember_command(fb, CommandMemo::Builtin(instance), value);
    }
    Ok(())
}

/// The index at `position` in the index buffer the record names, where `indexed`; any word of the
/// record otherwise.
fn command_index(
    fb: &mut FunctionBuilder<'_>,
    (record, layout): (SValue, SValue),
    indexed: SValue,
    position: SValue,
) -> BResult<SValue> {
    let (u32_, u64_) = (fb.uint_ty(32)?, fb.uint_ty(64)?);
    // The index token: the indices' address, their bytes and their `VkIndexType`.
    let token_ty = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let token = load_past_slots(fb, record, layout, 0, token_ty)?;
    let indices = fb.vector_shuffle(token, token, &[0, 1])?;
    let indices = fb.convert(ConvOp::Bitcast, indices, u64_)?;
    let ty = fb.composite_extract(token, &[3])?;
    let wide_type = fb.u32_value(IndirectDrawLayout::INDEX_UINT32)?;
    let wide = fb.binary(BinOp::IEqual, ty, wide_type)?;
    let (one, two) = (fb.u32_value(1)?, fb.u32_value(2)?);
    let shift = fb.select(wide, two, one)?;
    let offset = fb.convert(ConvOp::UConvert, position, u64_)?;
    let offset = fb.binary(BinOp::ShiftLeftLogical, offset, shift)?;
    let at = fb.binary(BinOp::IAdd, indices, offset)?;
    let at = fb.select(indexed, at, record)?;
    let mask = fb.u64_value(!3)?;
    let word_at = fb.binary(BinOp::BitwiseAnd, at, mask)?;
    let place = fb.device_place_read_only(word_at, u32_)?;
    let word = fb.load(place, words())?;
    // Bit 1 of a `u16`'s address selects the word's high half: a shift of 0 or 16.
    let low = fb.convert(ConvOp::UConvert, at, u32_)?;
    let half = fb.binary(BinOp::BitwiseAnd, low, two)?;
    let three = fb.u32_value(3)?;
    let half = fb.binary(BinOp::ShiftLeftLogical, half, three)?;
    let shifted = fb.binary(BinOp::ShiftRightLogical, word, half)?;
    let bits = fb.u32_value(0xffff)?;
    let narrow = fb.binary(BinOp::BitwiseAnd, shifted, bits)?;
    fb.select(wide, word, narrow)
}

/// The command's value of the draw builtin of stage-IO object `object`, where the function reads
/// its command's ([`command_builtins`]); `None` for any other object.
pub(super) fn builtin_value(
    cx: &mut EmitCx<'_>,
    fb: &FunctionBuilder<'_>,
    object: usize,
) -> BResult<Option<SValue>> {
    let held = cx.recall_command(fb, CommandMemo::Builtin(object));
    let stage_io = &cx.plan.families.stage_io;
    let of_command = (stage_io.record).is_some_and(|record| record.base_instance.is_some())
        && matches!(stage_io.objects.get(object),
            Some(IoObject::Builtin { builtin, dir: IoDir::Input, .. })
                if COMMAND_BUILTINS.contains(builtin));
    match held.is_none() && of_command {
        true => Err(cx.fail("a command's draw builtin read where its value does not reach")),
        false => Ok(held),
    }
}
