//! GPU-encoded draws under the identity domains: a function's `render_command` buffer setters,
//! plain, indexed, patch and indexed patch draws, reset and copy write the records of an indirect
//! command buffer (`pipeline::IndirectDrawLayout`) through its `gpuResourceID`, the records'
//! device address, which an argument buffer's `command_buffer` member holds (its handle load is
//! `object`'s word, a `u64`).
//!
//! Each operation reads the header's capacity, slot counts and stride, and writes only where the
//! command's index is below the capacity and, for a buffer setter, the slot below its stage's
//! count; any other write, which Metal leaves undefined, writes nothing. A command buffer word of
//! 0, a nil command buffer's `gpuResourceID` (a guest's encoder over a command buffer the runtime
//! refused to make holds it), holds no records: the operation reads its header only where the word
//! is not 0, and takes a capacity of 0 where it is, so it reads no byte at address 0 and writes
//! nothing. An execution reads the addresses an encoding writes as they are, so an address of 0,
//! a nil buffer's (a vertex or fragment buffer, an indexed draw's indices, a patch draw's factors
//! or control-point indices), is written as the nil buffer's address the header names
//! (`IndirectDrawLayout::NIL_AT`), 64 KiB of zeros: an execution reads zeros there, not address 0.
//! A read 64 KiB or more past a nil buffer reads past those zeros, and a write through one lands
//! in them. A draw's patch indices' address of 0 stays 0, Metal's "no patch indices". Every write
//! is a plain `PhysicalStorageBuffer` store at `address + HEADER_BYTES + index * stride + field`:
//!
//! - `set_vertex_buffer` and `set_fragment_buffer` write the buffer's Metal address less 2^31 (the
//!   word an execution pushes as the slot's `SlotGuestBase`) at the slot's word. The attribute
//!   stride form is lowered only for the constant all ones, the pipeline's own stride, as MSL's
//!   plain setter spells it.
//! - `draw_indexed_primitives` of the constant triangle type writes the index token's data (the
//!   indices' address, `count` indices' bytes and the index type of the overload),
//!   `VkDrawIndexedIndirectCommand` (`count`, the instances, first index 0, the base vertex and the
//!   base instance), and a vertex count of 0 at the plain draw's place, so that an execution of
//!   plain draws over the command draws nothing there. Another primitive type is refused: an
//!   execution draws one topology.
//! - `draw_primitives` of the constant triangle type writes `VkDrawIndirectCommand` (the vertex
//!   count, the instances, the vertex start and the base instance) at the plain draw's place
//!   (`Records::plain_draw`), and the index token and indexed draw of a reset (the header's reset
//!   index address with no bytes, and an index count of 0), so that an execution of indexed draws
//!   over the command binds a buffer that lives and draws nothing there: a buffer of plain and
//!   indexed draws executes each command through each kind's layout, and only its own kind's
//!   draws. A plain draw's layout reads no index token. Another primitive type is refused, as for
//!   an indexed draw.
//! - `draw_patches` writes `VkDrawIndirectCommand` (the patch count, the instances, the patch
//!   start and the base instance) at the indexed draw's place, a vertex count of 0 at the plain
//!   draw's, and, in the index token's place, the
//!   tessellation factors' Metal address and the patch indices' (0 for the null pointer), which an
//!   execution pushes where the pipeline's control stage reads them, each patch one control point
//!   of a patch list as a direct patch draw's. The control-point count is not read: the function's
//!   own `[[patch(_, N)]]` count is what Metal draws. Neither is the factors' instance stride, read
//!   only under a per-instance factor step function, nor the factor scale, read only under
//!   `tessellationFactorScaleEnabled`, each of which the runtime refuses at the pipeline state.
//! - `draw_indexed_patches` writes what `draw_patches` writes and the control-point indices'
//!   Metal address past the index token's place, which an execution pushes too.
//! - `reset` writes the index token at the header's reset index address with no bytes and draws
//!   of nothing at both draws' places, which is a draw of nothing of any kind; the command's slot
//!   words stay.
//! - `copy_command` writes every byte of another command, of the same buffer or of another, over
//!   the command, eight bytes at a time: its slot words, its index token and its draws. It writes
//!   nothing where either index is at or past its buffer's capacity, either word is 0, or the two
//!   buffers' commands hold different numbers of vertex or fragment slots, between which Metal
//!   leaves a copy undefined.
//!
//! `command_buffer::size` reads the header's capacity, the commands the buffer was made to hold, 0
//! for a nil command buffer. It writes nothing, so it needs no stage's store feature.
//!
//! Every other indirect-command operation (compute commands, mesh draws,
//! pipeline and render state setters, barriers, compute commands' copies) is
//! `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`. A vertex or fragment function on a
//! device without its stage's store feature, and a device without device addresses, refuse every
//! operation, naming what they lack.

use std::borrow::Cow;

use crate::air::intrinsics::{AirIntrinsic, CommandStage, IndirectCommand};
use crate::air::ir::{Callee, Inst, InstKind, Value, ValueId};
use crate::budget::Meter;
use crate::error::{
    AccessCause, Capability, DiagName, Error, Feature, InternalError, InternalKind, Unsupported,
};
use crate::lower::arith::LoweredConst;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::k32;
use crate::memory::provenance::Repr;
use crate::memory::roots::k64;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::IndirectDrawLayout as Records;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, MemAccess, Type as SType};

use super::{buffer_roots, dynamic, operand, pointer, refuse, Target, SLOT_ADDRESS_BIAS};

/// One operation's writes into its command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    /// The command buffer's word: its records' device address.
    pub records: ValueId,
    /// The command's index (`i32`, read as unsigned).
    pub index: ValueId,
    pub write: Write,
}

/// What an operation writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Write {
    /// A buffer's address at `slot` (`i32`) of the vertex slots, or of the fragment slots.
    Buffer {
        fragment: bool,
        address: Address,
        slot: ValueId,
    },
    /// An indexed draw of triangles: `count` indices of 16 or 32 bits (`wide`) at `indices`.
    Indexed {
        count: ValueId,
        indices: Address,
        wide: bool,
        instances: ValueId,
        base_vertex: ValueId,
        base_instance: ValueId,
    },
    /// A plain draw of triangles: `count` vertices from `start`.
    Plain {
        start: ValueId,
        count: ValueId,
        instances: ValueId,
        base_instance: ValueId,
    },
    /// A patch draw: `count` patches from `start`, their factors at `factors`, their patch
    /// indices at `patch_indices` and, for an indexed patch draw, their control-point indices at
    /// `control_points`.
    Patches {
        start: ValueId,
        count: ValueId,
        patch_indices: Address,
        control_points: Option<Address>,
        instances: ValueId,
        base_instance: ValueId,
        factors: Address,
    },
    /// A reset.
    Reset,
    /// A copy of command `index` (`i32`, read as unsigned) of the buffer of word `records`.
    Copy { records: ValueId, index: ValueId },
}

/// A buffer pointer's Metal address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Address {
    /// The null pointer constant: 0.
    Null,
    /// A static-root fat pointer: its slot's address plus its displacement
    /// (`dynamic::static_guest_address`).
    Static { ptr: ValueId, targets: Vec<Target> },
    /// A wide pointer: the address it carries (`dynamic::guest_address`).
    Wide(ValueId),
}

/// The commands a command buffer holds (`command_buffer::size`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Count {
    /// The command buffer's word: its records' device address.
    pub records: ValueId,
}

impl Count {
    /// The census name.
    pub const NAME: &'static str = "access.commands.size";

    /// An upper estimate of the SPIR-V words one use emits: one guarded load.
    pub const WORDS: u32 = 60;
}

/// SPIR-V words of an operation: the header's guarded loads, the checks, its stores and the
/// constructs.
const WORDS: u32 = 400;

/// The offset of an indexed or patch draw's arguments past the index token's place
/// ([`Records::draw`] less [`Records::index`]).
const DRAW_AT: u32 = 28;

/// The offset of a plain draw's arguments past the index token's place ([`Records::plain_draw`]
/// less [`Records::index`]).
const PLAIN_AT: u32 = 48;

/// The offset of a patch draw's patch indices' address past the index token's place
/// ([`Records::patch_indices`] less [`Records::index`]); its factors' address is at the place
/// itself ([`Records::factors`]).
const PATCH_INDICES_AT: u32 = 8;

/// The offset of an indexed patch draw's control-point indices' address past the index token's
/// place ([`Records::control_point_indices`] less [`Records::index`]).
const CONTROL_POINTS_AT: u32 = 16;

impl Command {
    /// The census name (`access.commands.<op>`).
    pub fn name(&self) -> Cow<'static, str> {
        match self.write {
            Write::Buffer {
                fragment: false, ..
            } => "access.commands.vertex_buffer".into(),
            Write::Buffer { fragment: true, .. } => "access.commands.fragment_buffer".into(),
            Write::Indexed { .. } => "access.commands.draw_indexed".into(),
            Write::Plain { .. } => "access.commands.draw".into(),
            Write::Patches {
                control_points: None,
                ..
            } => "access.commands.draw_patches".into(),
            Write::Patches {
                control_points: Some(_),
                ..
            } => "access.commands.draw_indexed_patches".into(),
            Write::Reset => "access.commands.reset".into(),
            Write::Copy { .. } => "access.commands.copy".into(),
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        WORDS
    }
}

/// The integer bits of constant `v`, zero-extended from its width; `None` for any other value.
fn constant_bits(cx: &SelectCx<'_>, v: Value) -> Option<u64> {
    match cx.constant(v)? {
        LoweredConst::Scalar { bits, .. } => Some(bits),
        _ => None,
    }
}

/// A non-pointer operand: an instruction or parameter value, or a constant the arith family
/// materializes.
fn value(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    if matches!(v, Value::Const(_)) && cx.constant(v).is_none() {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    cx.values
        .id(v)
        .ok_or_else(|| cx.invariant("an encoder operand out of the value range"))
}

/// The Metal address of buffer pointer `v`, planned.
fn address(cx: &mut SelectCx<'_>, v: Value, m: &mut Meter) -> Result<Address, Error> {
    if pointer::null_constant(cx, v) {
        return Ok(Address::Null);
    }
    match cx.memory.repr(v) {
        Some(Repr::BufPtr { wide: true, .. }) => Ok(Address::Wide(dynamic::plan_entry(cx, v)?)),
        Some(Repr::BufPtr { wide: false, .. }) => {
            let (targets, _, in_blob) = buffer_roots(cx, v, m)?;
            // A pointer into the constant blob has no Metal address.
            if in_blob {
                return Err(refuse(AccessCause::ConstantAddress));
            }
            dynamic::plan_static_guest(cx, &targets)?;
            Ok(Address::Static {
                ptr: operand(cx, v)?,
                targets,
            })
        }
        _ => Err(refuse(AccessCause::PointerForm)),
    }
}

/// The refusal of every operation on a device that cannot write the records: a vertex or fragment
/// function's without its stage's store feature.
fn needs(cx: &SelectCx<'_>) -> Result<(), Error> {
    let enabled = &cx.profile.fields().enabled.features;
    if let Some(feature) = dynamic::stage_stores(cx.stage).find(|f| !enabled.contains(f)) {
        return Err(Unsupported::needs(
            Feature::GpuEncodedIndirectCommands,
            Capability::Feature(feature),
        )
        .into());
    }
    Ok(())
}

/// Command buffer `records`'s word, which must be an object word: any other command handle is its
/// family's refusal.
fn word(cx: &SelectCx<'_>, records: Value) -> Result<ValueId, Error> {
    if !matches!(records, Value::Inst(i) if cx.families.access.objects.contains(&i)) {
        return Err(Unsupported::not_implemented(Feature::ArgumentBufferObjects).into());
    }
    operand(cx, records)
}

/// Select the read of a command buffer's size; `None` for any other instruction.
pub fn select_count(cx: &SelectCx<'_>, inst: &Inst) -> Result<Option<Count>, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Ok(None);
    };
    let Callee::Air {
        op: AirIntrinsic::IndirectCommand(IndirectCommand::Size),
        ..
    } = call.callee
    else {
        return Ok(None);
    };
    let records = (call.args.first().copied())
        .ok_or_else(|| cx.invariant("a command buffer's size without the buffer"))?;
    Ok(Some(Count {
        records: word(cx, records)?,
    }))
}

/// Select the strategy of `inst`: an indirect-command operation's writes, or its refusal; `None`
/// for any other instruction.
pub fn select(cx: &mut SelectCx<'_>, inst: &Inst, m: &mut Meter) -> Result<Option<Command>, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Ok(None);
    };
    let Callee::Air {
        op: AirIntrinsic::IndirectCommand(op),
        ..
    } = call.callee
    else {
        return Ok(None);
    };
    let args = &call.args;
    let arg = |i: usize| -> Result<Value, Error> {
        args.get(i).copied().ok_or_else(|| {
            Error::Internal(InternalError::new(
                InternalKind::Invariant,
                "an encoder operation without its operands",
            ))
        })
    };
    let records = word(cx, arg(0)?)?;
    let unbuilt =
        || -> Error { Unsupported::not_implemented(Feature::GpuEncodedIndirectCommands).into() };
    // `MTLPrimitiveTypeTriangle` at operand `at`: an execution draws a triangle list.
    let triangles = |cx: &SelectCx<'_>, at: usize| -> Result<(), Error> {
        match constant_bits(cx, arg(at)?) {
            Some(3) => Ok(()),
            _ => Err(
                Unsupported::not_implemented(Feature::GpuEncodedIndirectCommands)
                    .naming(DiagName::new(
                        "a draw of another primitive type than triangles",
                    ))
                    .into(),
            ),
        }
    };
    let write = match op {
        IndirectCommand::SetBuffer { stage, strided, .. }
            if matches!(stage, CommandStage::Vertex | CommandStage::Fragment) =>
        {
            // The attribute stride form, lowered for the pipeline's own stride alone.
            if strided && constant_bits(cx, arg(3)?) != Some(u64::MAX) {
                return Err(unbuilt());
            }
            needs(cx)?;
            Write::Buffer {
                fragment: stage == CommandStage::Fragment,
                address: address(cx, arg(2)?, m)?,
                slot: value(cx, arg(if strided { 4 } else { 3 })?)?,
            }
        }
        IndirectCommand::DrawIndexedPrimitives { wide, .. } => {
            triangles(cx, 2)?;
            needs(cx)?;
            Write::Indexed {
                count: value(cx, arg(3)?)?,
                indices: address(cx, arg(4)?, m)?,
                wide,
                instances: value(cx, arg(5)?)?,
                base_vertex: value(cx, arg(6)?)?,
                base_instance: value(cx, arg(7)?)?,
            }
        }
        IndirectCommand::DrawPrimitives => {
            triangles(cx, 2)?;
            needs(cx)?;
            Write::Plain {
                start: value(cx, arg(3)?)?,
                count: value(cx, arg(4)?)?,
                instances: value(cx, arg(5)?)?,
                base_instance: value(cx, arg(6)?)?,
            }
        }
        // The control points (operand 2), the factors' instance stride (9) and the factor scale
        // (10) are not read (the module's doc).
        IndirectCommand::DrawPatches { .. } => {
            needs(cx)?;
            Write::Patches {
                start: value(cx, arg(3)?)?,
                count: value(cx, arg(4)?)?,
                patch_indices: address(cx, arg(5)?, m)?,
                control_points: None,
                instances: value(cx, arg(6)?)?,
                base_instance: value(cx, arg(7)?)?,
                factors: address(cx, arg(8)?, m)?,
            }
        }
        // The same, the control-point indices at operand 6 and every later operand one on.
        IndirectCommand::DrawIndexedPatches { .. } => {
            needs(cx)?;
            Write::Patches {
                start: value(cx, arg(3)?)?,
                count: value(cx, arg(4)?)?,
                patch_indices: address(cx, arg(5)?, m)?,
                control_points: Some(address(cx, arg(6)?, m)?),
                instances: value(cx, arg(7)?)?,
                base_instance: value(cx, arg(8)?)?,
                factors: address(cx, arg(9)?, m)?,
            }
        }
        IndirectCommand::ResetRenderCommand => {
            needs(cx)?;
            Write::Reset
        }
        IndirectCommand::CopyRenderCommand => {
            needs(cx)?;
            cx.facts.insert(RuntimeFact::CommandCopies);
            Write::Copy {
                records: word(cx, arg(2)?)?,
                index: value(cx, arg(3)?)?,
            }
        }
        _ => return Err(unbuilt()),
    };
    Ok(Some(Command {
        records,
        index: value(cx, arg(1)?)?,
        write,
    }))
}

// ---- Emission ----

/// `x` (a `u32`) as a `u64`.
fn wide(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    fb.convert(ConvOp::UConvert, x, u64_)
}

/// The `u32` of the header at `records` (a `u64`) plus `at`.
fn header(fb: &mut FunctionBuilder<'_>, records: SValue, at: u32) -> BResult<SValue> {
    let at = k64(fb, u64::from(at))?;
    let p = fb.binary(BinOp::IAdd, records, at)?;
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let place = fb.device_place_read_only(p, u32_)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

/// The Metal address of `a`, a `u64`.
fn emit_address(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, a: &Address) -> BResult<SValue> {
    match a {
        Address::Null => k64(fb, 0),
        Address::Wide(p) => {
            // A wide pointer is the address it holds.
            cx.operand(fb, *p)
        }
        Address::Static { ptr, targets } => {
            let fat = cx.operand(fb, *ptr)?;
            dynamic::static_guest_address(cx, fb, targets, fat)
        }
    }
}

/// The header's capacity, vertex slots, fragment slots and stride at `records` (a `u64`), and the
/// header's address at `address` (a `u64`: a reset's or a plain draw's reset index address, an
/// address write's nil buffer address), each read only where `records` is not 0: a word of 0, a nil command buffer's
/// `gpuResourceID`, holds no records, and its header is all zeros, a capacity of 0, so the
/// operation writes nothing and reads no byte at address 0.
fn headers(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    address: Option<u32>,
) -> BResult<Vec<SValue>> {
    let zero = k64(fb, 0)?;
    let present = fb.binary(BinOp::INotEqual, records, zero)?;
    let read: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let mut words = Vec::with_capacity(5);
        for at in [
            Records::CAPACITY_AT,
            Records::VERTEX_SLOTS_AT,
            Records::FRAGMENT_SLOTS_AT,
            Records::STRIDE_AT,
        ] {
            words.push(header(fb, records, at)?);
        }
        if let Some(at) = address {
            let at = k64(fb, u64::from(at))?;
            let at = fb.binary(BinOp::IAdd, records, at)?;
            let u64_ = fb.module().ty(SType::Int {
                width: 64,
                signed: false,
            })?;
            let place = fb.device_place_read_only(at, u64_)?;
            words.push(fb.load(
                place,
                MemAccess {
                    aligned: Some(8),
                    ..MemAccess::default()
                },
            )?);
        }
        Ok(ArmEnd::FallThrough(words))
    });
    let none: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let mut words = vec![k32(fb, 0)?; 4];
        if address.is_some() {
            words.push(k64(fb, 0)?);
        }
        Ok(ArmEnd::FallThrough(words))
    });
    Ok(fb.if_(&mut (), present, read, Some(none))?.0)
}

/// Emit the commands command buffer `c` holds, defining value `vid`: its header's capacity, read
/// only where its word is not 0, else 0.
pub fn emit_count(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    c: &Count,
) -> BResult<()> {
    let records = cx.operand(fb, c.records)?;
    let zero = k64(fb, 0)?;
    let present = fb.binary(BinOp::INotEqual, records, zero)?;
    let read: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let capacity = header(fb, records, Records::CAPACITY_AT)?;
        Ok(ArmEnd::FallThrough(vec![capacity]))
    });
    let none: ArmFn<'_, ()> = Box::new(move |fb, _| Ok(ArmEnd::FallThrough(vec![k32(fb, 0)?])));
    let values = fb.if_(&mut (), present, read, Some(none))?.0;
    let &[capacity] = values.as_slice() else {
        return Err(cx.fail("a command buffer's size without its value"));
    };
    cx.define(vid, capacity);
    Ok(())
}

/// `address` (a `u64`), or `nil` where it is 0: a nil buffer's address of 0 is written as the nil
/// buffer's, so that no execution reads at address 0.
fn or_nil(fb: &mut FunctionBuilder<'_>, address: SValue, nil: SValue) -> BResult<SValue> {
    let zero = k64(fb, 0)?;
    let null = fb.binary(BinOp::IEqual, address, zero)?;
    fb.select(null, nil, address)
}

/// The first byte of command `index` of the records at `records` (a `u64`) whose commands are
/// `stride` bytes each: the records past the header, `index` strides on.
fn command_at(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    index: SValue,
    stride: SValue,
) -> BResult<SValue> {
    let i = wide(fb, index)?;
    let s = wide(fb, stride)?;
    let scaled = fb.binary(BinOp::IMul, i, s)?;
    let first = k64(fb, u64::from(Records::HEADER_BYTES))?;
    let past = fb.binary(BinOp::IAdd, records, first)?;
    fb.binary(BinOp::IAdd, past, scaled)
}

/// Emit the copy of command `source` over command `target` (each a buffer's word and a command's
/// index): `stride` bytes, eight at a time, where both indices lie below their buffer's capacity
/// and the two buffers' commands hold the same slots, so the same stride.
fn emit_copy(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    target: (SValue, SValue),
    source: (SValue, SValue),
) -> BResult<()> {
    let to = headers(fb, target.0, None)?;
    let from = headers(fb, source.0, None)?;
    let (&[written, to_vertex, to_fragment, stride], &[read, from_vertex, from_fragment, _]) =
        (to.as_slice(), from.as_slice())
    else {
        return Err(cx.fail("an indirect command buffer's header without its words"));
    };
    let mut valid = fb.binary(BinOp::ULessThan, target.1, written)?;
    let readable = fb.binary(BinOp::ULessThan, source.1, read)?;
    valid = fb.binary(BinOp::LogicalAnd, valid, readable)?;
    for (to, from) in [(to_vertex, from_vertex), (to_fragment, from_fragment)] {
        let same = fb.binary(BinOp::IEqual, to, from)?;
        valid = fb.binary(BinOp::LogicalAnd, valid, same)?;
    }
    let copy: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let u32_ = fb.module().ty(SType::Int {
            width: 32,
            signed: false,
        })?;
        let u64_ = fb.module().ty(SType::Int {
            width: 64,
            signed: false,
        })?;
        let to = command_at(fb, target.0, target.1, stride)?;
        let from = command_at(fb, source.0, source.1, stride)?;
        let at = fb.local_var(u32_, None)?;
        let at = fb.var_ptr(at)?;
        let zero = k32(fb, 0)?;
        fb.store(at, zero, MemAccess::default())?;
        let word = MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        };
        let body: LoopFn<'_, ()> = Box::new(move |fb, cx, lc| {
            let byte = fb.load(at, MemAccess::default())?;
            let done = fb.binary(BinOp::UGreaterThanEqual, byte, stride)?;
            let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
                lc.break_(fb)?;
                Ok(ArmEnd::Exits)
            });
            fb.if_(cx, done, exit, None)?;
            let offset = wide(fb, byte)?;
            let read = fb.binary(BinOp::IAdd, from, offset)?;
            let read = fb.device_place(read, u64_)?;
            let bytes = fb.load(read, word)?;
            let write = fb.binary(BinOp::IAdd, to, offset)?;
            let write = fb.device_place(write, u64_)?;
            fb.store(write, bytes, word)?;
            let eight = k32(fb, 8)?;
            let next = fb.binary(BinOp::IAdd, byte, eight)?;
            fb.store(at, next, MemAccess::default())
        });
        fb.loop_(&mut (), LoopSpec::default(), body)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), valid, copy, None)?;
    Ok(())
}

/// Emit command `c`'s writes, where its index is below the capacity (and its slot below its
/// stage's count); a command buffer word of 0 reads and writes nothing ([`headers`]).
pub fn emit(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, c: &Command) -> BResult<()> {
    let records = cx.operand(fb, c.records)?;
    if let Write::Copy {
        records: source,
        index,
    } = c.write
    {
        let target = (records, cx.operand(fb, c.index)?);
        let source = (cx.operand(fb, source)?, cx.operand(fb, index)?);
        return emit_copy(cx, fb, target, source);
    }
    let address = match &c.write {
        Write::Reset | Write::Plain { .. } => Some(Records::RESET_INDEX_AT),
        Write::Buffer { .. } | Write::Indexed { .. } | Write::Patches { .. } => {
            Some(Records::NIL_AT)
        }
        Write::Copy { .. } => return Err(cx.fail("a command's copy past its own emission")),
    };
    let words = headers(fb, records, address)?;
    let [capacity, vertex_slots, fragment_slots, stride, extra @ ..] = words.as_slice() else {
        return Err(cx.fail("an indirect command buffer's header without its words"));
    };
    let (capacity, vertex_slots, fragment_slots, stride) =
        (*capacity, *vertex_slots, *fragment_slots, *stride);
    // The reset index address of a reset or a plain draw, the nil buffer's address of an address
    // write.
    let extra = extra.first().copied();
    let nil = |cx: &mut EmitCx<'_>| {
        extra.ok_or_else(|| cx.fail("an address write without its header's nil buffer address"))
    };
    let index = cx.operand(fb, c.index)?;
    let mut valid = fb.binary(BinOp::ULessThan, index, capacity)?;
    let command = command_at(fb, records, index, stride)?;
    let eight = k32(fb, Records::SLOT_BYTES)?;
    let slots = fb.binary(BinOp::IAdd, vertex_slots, fragment_slots)?;
    let index_at = fb.binary(BinOp::IMul, slots, eight)?;
    let index_at = wide(fb, index_at)?;
    let token = fb.binary(BinOp::IAdd, command, index_at)?;
    // Each store: its address (a `u64`), its value, and its bytes (4 or 8).
    let mut stores: Vec<(SValue, SValue, u8)> = Vec::new();
    match &c.write {
        Write::Copy { .. } => {}
        Write::Buffer {
            fragment,
            address,
            slot,
        } => {
            let slot = cx.operand(fb, *slot)?;
            let (count, first) = match fragment {
                false => (vertex_slots, None),
                true => (fragment_slots, Some(vertex_slots)),
            };
            let bound = fb.binary(BinOp::ULessThan, slot, count)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, bound)?;
            let at = match first {
                None => slot,
                Some(v) => fb.binary(BinOp::IAdd, v, slot)?,
            };
            let at = fb.binary(BinOp::IMul, at, eight)?;
            let at = wide(fb, at)?;
            let to = fb.binary(BinOp::IAdd, command, at)?;
            let address = emit_address(cx, fb, address)?;
            let address = or_nil(fb, address, nil(cx)?)?;
            let bias = k64(fb, SLOT_ADDRESS_BIAS)?;
            let word = fb.binary(BinOp::ISub, address, bias)?;
            stores.push((to, word, 8));
        }
        Write::Indexed {
            count,
            indices,
            wide: wide_indices,
            instances,
            base_vertex,
            base_instance,
        } => {
            let count = cx.operand(fb, *count)?;
            let address = emit_address(cx, fb, indices)?;
            let address = or_nil(fb, address, nil(cx)?)?;
            stores.push((token, address, 8));
            let (unit, ty) = match wide_indices {
                true => (4, Records::INDEX_UINT32),
                false => (2, Records::INDEX_UINT16),
            };
            let unit = k32(fb, unit)?;
            let bytes = fb.binary(BinOp::IMul, count, unit)?;
            let ty = k32(fb, ty)?;
            let zero = k32(fb, 0)?;
            let draw = [
                count,
                cx.operand(fb, *instances)?,
                zero,
                cx.operand(fb, *base_vertex)?,
                cx.operand(fb, *base_instance)?,
            ];
            // The plain draw's vertex count: 0.
            let words = [(8, bytes), (12, ty)]
                .into_iter()
                .chain(
                    (draw.into_iter().enumerate()).map(|(word, x)| (DRAW_AT + 4 * word as u32, x)),
                )
                .chain([(PLAIN_AT, zero)]);
            for (at, x) in words {
                let at = k64(fb, u64::from(at))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
        }
        Write::Plain {
            start,
            count,
            instances,
            base_instance,
        } => {
            let draw = [*count, *instances, *start, *base_instance];
            for (word, x) in draw.into_iter().enumerate() {
                let x = cx.operand(fb, x)?;
                let at = k64(fb, u64::from(PLAIN_AT + 4 * word as u32))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
            // The index token of a reset, and the indexed draw's index count: 0.
            let Some(reset) = extra else {
                return Err(cx.fail("a plain draw without its header's reset index address"));
            };
            stores.push((token, reset, 8));
            let ty = k32(fb, Records::INDEX_UINT32)?;
            let zero = k32(fb, 0)?;
            for (at, x) in [(8, zero), (12, ty), (DRAW_AT, zero)] {
                let at = k64(fb, u64::from(at))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
        }
        Write::Patches {
            start,
            count,
            patch_indices,
            control_points,
            instances,
            base_instance,
            factors,
        } => {
            let nil = nil(cx)?;
            let factors = emit_address(cx, fb, factors)?;
            let factors = or_nil(fb, factors, nil)?;
            stores.push((token, factors, 8));
            let patch_indices = emit_address(cx, fb, patch_indices)?;
            let at = k64(fb, u64::from(PATCH_INDICES_AT))?;
            let to = fb.binary(BinOp::IAdd, token, at)?;
            stores.push((to, patch_indices, 8));
            if let Some(control_points) = control_points {
                let control_points = emit_address(cx, fb, control_points)?;
                let control_points = or_nil(fb, control_points, nil)?;
                let at = k64(fb, u64::from(CONTROL_POINTS_AT))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, control_points, 8));
            }
            let draw = [*count, *instances, *start, *base_instance];
            for (word, x) in draw.into_iter().enumerate() {
                let x = cx.operand(fb, x)?;
                let at = k64(fb, u64::from(DRAW_AT + 4 * word as u32))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
            // The plain draw's vertex count: 0.
            let zero = k32(fb, 0)?;
            let at = k64(fb, u64::from(PLAIN_AT))?;
            let to = fb.binary(BinOp::IAdd, token, at)?;
            stores.push((to, zero, 4));
        }
        Write::Reset => {
            let Some(reset) = extra else {
                return Err(cx.fail("a reset without its header's reset index address"));
            };
            stores.push((token, reset, 8));
            let ty = k32(fb, Records::INDEX_UINT32)?;
            let zero = k32(fb, 0)?;
            let words = [(8, zero), (12, ty)]
                .into_iter()
                .chain((0..5u32).map(|word| (DRAW_AT + 4 * word, zero)))
                .chain((0..4u32).map(|word| (PLAIN_AT + 4 * word, zero)));
            for (at, x) in words {
                let at = k64(fb, u64::from(at))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
        }
    }
    let write: ArmFn<'_, ()> = Box::new(move |fb, _| {
        for (to, x, bytes) in stores {
            let ty = fb.module().ty(SType::Int {
                width: 8 * bytes,
                signed: false,
            })?;
            let place = fb.device_place(to, ty)?;
            fb.store(
                place,
                x,
                MemAccess {
                    aligned: Some(u32::from(bytes)),
                    ..MemAccess::default()
                },
            )?;
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), valid, write, None)?;
    Ok(())
}
