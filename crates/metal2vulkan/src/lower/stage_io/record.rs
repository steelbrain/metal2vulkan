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
//! nothing restarts: a command draws a triangle list.
//!
//! A direct draw is pushed a layout word of 0 and the address of a record of zeros: its slots and
//! its builtins are its own.

use crate::lower::emit::{CommandMemo, EmitCx};
use crate::memory::leaf::k32;
use crate::memory::roots::k64;
use crate::pipeline::sym::{PushField, SlotClass, Stage};
use crate::pipeline::IndirectDrawLayout;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp, IoDir, MemAccess, Type as SType};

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

/// The access of a record's words: every field is a multiple of 4.
fn words() -> MemAccess {
    MemAccess {
        aligned: Some(4),
        ..MemAccess::default()
    }
}

fn u32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })
}

fn u64_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })
}

/// `bits` bits of `word` from bit `at`.
fn field(fb: &mut FunctionBuilder<'_>, word: SValue, at: u32, bits: u32) -> BResult<SValue> {
    let shifted = match at {
        0 => word,
        _ => {
            let at = k32(fb, at)?;
            fb.binary(BinOp::ShiftRightLogical, word, at)?
        }
    };
    let mask = k32(fb, (1 << bits) - 1)?;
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
        }
    })
}

/// The device address of the command's record, a `u64`, made once in the function's first block.
fn address(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    cx.command_value(fb, CommandMemo::Address, |cx, fb| {
        let records = cx.push_field(fb, PushField::IndirectRecords)?;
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
    let tail = k64(fb, u64::from(IndirectDrawLayout::TAIL_BYTES))?;
    let stride = fb.binary(BinOp::IAdd, slots, tail)?;
    let u64_ = u64_ty(fb)?;
    let command = fb.convert(ConvOp::UConvert, command, u64_)?;
    let offset = fb.binary(BinOp::IMul, command, stride)?;
    fb.binary(BinOp::IAdd, records, offset)
}

/// The bytes of a record's slot words, a `u64`: where its fields past them start.
pub(crate) fn slot_bytes(fb: &mut FunctionBuilder<'_>, layout: SValue) -> BResult<SValue> {
    let slots = field(fb, layout, 0, IndirectDrawLayout::PUSHED_BITS)?;
    let size = k32(fb, IndirectDrawLayout::SLOT_BYTES)?;
    let bytes = fb.binary(BinOp::IMul, slots, size)?;
    let u64_ = u64_ty(fb)?;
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
        let at = k64(fb, u64::from(at))?;
        place = fb.binary(BinOp::IAdd, place, at)?;
    }
    let place = fb.device_place_read_only(place, ty)?;
    fb.load(place, words())
}

/// Makes each buffer slot's word the one its command holds, where the command binds the slot itself
/// (the module docs), in the function's first block once the push fields are loaded there.
pub(crate) fn slot_words(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    if cx.plan.families.stage_io.record.is_none() {
        return Ok(());
    }
    let plan = cx.plan;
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
                let zero = k32(fb, 0)?;
                let made = match slot.stage {
                    Stage::Vertex => (field(fb, layout, bits, bits)?, zero),
                    _ => {
                        let count = field(fb, layout, 2 * bits, bits)?;
                        let all = field(fb, layout, 0, bits)?;
                        (count, fb.binary(BinOp::ISub, all, count)?)
                    }
                };
                *own_slots.insert(made)
            }
        };
        let index = k32(fb, slot.index)?;
        let own = fb.binary(BinOp::ULessThan, index, count)?;
        let at = fb.binary(BinOp::IAdd, start, index)?;
        let size = k32(fb, IndirectDrawLayout::SLOT_BYTES)?;
        let at = fb.binary(BinOp::IMul, at, size)?;
        let zero = k32(fb, 0)?;
        let at = fb.select(own, at, zero)?;
        let u64_ = u64_ty(fb)?;
        let at = fb.convert(ConvOp::UConvert, at, u64_)?;
        let place = fb.binary(BinOp::IAdd, record, at)?;
        let u32_ = u32_ty(fb)?;
        let pair = fb.module().ty(SType::Vector { elem: u32_, len: 2 })?;
        let place = fb.device_place_read_only(place, pair)?;
        let held = fb.load(place, words())?;
        let field = PushField::SlotGuestBase(slot);
        let pushed = cx.push_field(fb, field)?;
        let word = fb.select(own, held, pushed)?;
        cx.replace_push_field(fb, field, word);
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
    let zero = k32(fb, 0)?;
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
    let u32_ = u32_ty(fb)?;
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
    let (u32_, u64_) = (u32_ty(fb)?, u64_ty(fb)?);
    // The index token: the indices' address, their bytes and their `VkIndexType`.
    let token_ty = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let token = load_past_slots(fb, record, layout, 0, token_ty)?;
    let indices = fb.vector_shuffle(token, token, &[0, 1])?;
    let indices = fb.convert(ConvOp::Bitcast, indices, u64_)?;
    let ty = fb.composite_extract(token, &[3])?;
    let wide_type = k32(fb, IndirectDrawLayout::INDEX_UINT32)?;
    let wide = fb.binary(BinOp::IEqual, ty, wide_type)?;
    let (one, two) = (k32(fb, 1)?, k32(fb, 2)?);
    let shift = fb.select(wide, two, one)?;
    let offset = fb.convert(ConvOp::UConvert, position, u64_)?;
    let offset = fb.binary(BinOp::ShiftLeftLogical, offset, shift)?;
    let at = fb.binary(BinOp::IAdd, indices, offset)?;
    let at = fb.select(indexed, at, record)?;
    let mask = k64(fb, !3)?;
    let word_at = fb.binary(BinOp::BitwiseAnd, at, mask)?;
    let place = fb.device_place_read_only(word_at, u32_)?;
    let word = fb.load(place, words())?;
    // Bit 1 of a `u16`'s address selects the word's high half: a shift of 0 or 16.
    let low = fb.convert(ConvOp::UConvert, at, u32_)?;
    let half = fb.binary(BinOp::BitwiseAnd, low, two)?;
    let three = k32(fb, 3)?;
    let half = fb.binary(BinOp::ShiftLeftLogical, half, three)?;
    let shifted = fb.binary(BinOp::ShiftRightLogical, word, half)?;
    let bits = k32(fb, 0xffff)?;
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
