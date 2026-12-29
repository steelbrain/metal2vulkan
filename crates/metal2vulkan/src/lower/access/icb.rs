//! GPU-encoded draws under the identity domains: a function's `render_command` buffer setters,
//! plain, indexed, patch and indexed patch draws, reset and copy write the records of an indirect
//! command buffer (`pipeline::IndirectDrawLayout`) through its `gpuResourceID`, the records'
//! device address, which an argument buffer's `command_buffer` member holds (its handle load is
//! `object`'s word, a `u64`; one the function chooses, keeps or passes on is a device pointer's
//! eight bytes).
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
//!   word an execution pushes as the slot's `SlotGuestBase`) at the slot's word. A vertex buffer's
//!   attribute stride form writes the stride's low 32 bits too, at the slot's stride
//!   ([`Records::vertex_stride`]), where the buffer's commands hold strides
//!   (`supportDynamicAttributeStride`), and none elsewhere, where Metal defines no such call; the
//!   constant all ones is the pipeline's own stride (`MTLAttributeStrideStatic`), as MSL's plain
//!   setter spells it, and writes none. The stride an earlier encoding left in the record then
//!   stays there and is read by nothing: only a layout whose stride is set per bind
//!   (`MTLBufferLayoutStrideDynamic`) reads a record's, and of a slot of such a layout Metal asks
//!   the stride form at every bind.
//! - A plain or an indexed draw writes the word of its primitive type, and 0 at every other
//!   type's ([`Records::draws`]), so that a consumer that draws a buffer of several types runs each
//!   command under its own. Each type the function names, or that it finds one as it runs, is a
//!   fact ([`RuntimeFact::EncodedDraw`]), with whether the draw is indexed: the index that restarts
//!   a strip is one the consumer states with the index buffer it binds, which only the record of an
//!   indexed strip names.
//! - `draw_indexed_primitives` writes the index token's data (the
//!   indices' address, `count` indices' bytes and the index type of the overload),
//!   `VkDrawIndexedIndirectCommand` (`count`, the instances, first index 0, the base vertex and the
//!   base instance), and a vertex count of 0 at the plain draw's place, so that an execution of
//!   plain draws over the command draws nothing there.
//! - `draw_primitives` writes `VkDrawIndirectCommand` (the vertex
//!   count, the instances, the vertex start and the base instance) at the plain draw's place
//!   (`Records::plain_draw`), and the index token and indexed draw of a reset (the header's reset
//!   index address with no bytes, and an index count of 0), so that an execution of indexed draws
//!   over the command binds a buffer that lives and draws nothing there: a buffer of plain and
//!   indexed draws executes each command through each kind's layout, and only its own kind's
//!   draws. A plain draw's layout reads no index token.
//! - `draw_patches` writes `VkDrawIndirectCommand` (the patch count, the instances, the patch
//!   start and the base instance) at the indexed draw's place, a vertex count of 0 at the plain
//!   draw's, and, in the index token's place, the
//!   tessellation factors' Metal address and the patch indices' (0 for the null pointer), which an
//!   execution pushes where the pipeline's control stage reads them, each patch one control point
//!   of a patch list as a direct patch draw's. The control-point count lies in the word of the factor
//!   scale (`Records::patch_word`), where the control stage of a function that states none reads it;
//!   any other's own `[[patch(_, N)]]` count is what Metal draws. The factors' instance stride is
//!   not read: it counts only under a per-instance factor step function, which the runtime refuses
//!   at the pipeline state. The factor scale, which Metal multiplies the factors by whatever the pipeline state's
//!   `tessellationFactorScaleEnabled`, is written as the control stage takes it
//!   (`bind::tessellation_factor_scale`): folded where it is a constant, else rounded to `half` by
//!   integer operations. Under a scale Metal draws no patch by (0, one that rounds to it, a negative
//!   one or a NaN) the command holds no instances and a scale of 1.
//! - `draw_indexed_patches` writes what `draw_patches` writes and the control-point indices'
//!   Metal address past the index token's place, which an execution pushes too.
//! - `reset` writes the index token at the header's reset index address with no bytes and draws
//!   of nothing at both draws' places, which is a draw of nothing of any kind; the command's slot
//!   words stay.
//! - `copy_command` writes every byte of another command, of the same buffer or of another, over
//!   the command, eight bytes at a time: its slot words, its index token and its draws. It writes
//!   nothing where either index is at or past its buffer's capacity, either word is 0, or the two
//!   buffers' commands hold different numbers of vertex slots or of bytes, between which Metal
//!   leaves a copy undefined.
//!
//! A kernel's encoding of a buffer of dispatches ([`dispatch`]) writes the same way: a kernel
//! buffer's address at its slot's word, and the dispatch past the slots. Its copy of a command
//! writes the dispatch over the command's, and the words of the slots and the threadgroup memory
//! lengths both buffers' commands hold: a command that inherits its buffers holds no slot.
//!
//! A function's encoding of a buffer of mesh draws ([`mesh`]) writes an object or a mesh buffer's
//! address and the draw, where the header says that the buffer is one. Its fragment buffer's word,
//! its reset and its copy are the ones above: the record's layout is made for them
//! (`pipeline::IndirectMeshLayout`).
//!
//! `command_buffer::size` reads the header's capacity, the commands the buffer was made to hold, 0
//! for a nil command buffer. It writes nothing, so it needs no stage's store feature.
//!
//! A kernel's `set_compute_pipeline_state` writes the low 32 bits of the state's word, its
//! `gpuResourceID`, in the command's record, and states that it does
//! (`RuntimeFact::EncodedDispatchState`). A `set_render_pipeline_state` does the same in the bytes of
//! the command past the last one ([`Records::state`], `RuntimeFact::EncodedDrawState`).
//!
//! A `set_barrier` of a render command writes nothing: the function states it
//! (`RuntimeFact::EncodedDrawBarrier`), and a `clear_barrier` is nothing, as a consumer that orders a
//! command no program ordered draws it right.
//!
//! Every other indirect-command operation (a render command's render state setters, a
//! dispatch's imageblock size, and a compute command of a vertex or fragment function) is
//! `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`. A vertex or fragment function on a
//! device without its stage's store feature, and a device without device addresses, refuse every
//! operation, naming what they lack.

use std::borrow::Cow;

use crate::air::intrinsics::{AirIntrinsic, CommandStage, IndirectCommand};
use crate::air::ir::{Callee, Inst, InstKind, Value, ValueId};
use crate::bind::graphics::{tessellation_factor_scale, LARGEST_FACTOR_SCALE};
use crate::budget::Meter;
use crate::error::{AccessCause, Capability, Error, Feature, Unsupported};
use crate::lower::arith::legal::{FloatFmt, Form, Held};
use crate::lower::arith::texel_round::{self, HalfRounding};
use crate::lower::arith::LoweredConst;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::metal::PrimitiveType;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::{type_word, IndirectDrawLayout as Records, Stage, TypeWord};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, MemAccess};

mod dispatch;
mod mesh;

use super::pointer::{emit_address, loaded_address, metal_address, Addr};
use super::{dynamic, operand, refuse, SLOT_ADDRESS_BIAS};

/// One operation's writes into its command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    /// The command buffer's word: its records' device address.
    pub records: Addr,
    /// The command's index (`i32`, read as unsigned).
    pub index: ValueId,
    pub write: Write,
}

/// What an operation writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Write {
    /// A buffer's address at `slot` (`i32`) of the vertex slots, or of the fragment slots; a
    /// kernel buffer's of a dispatch, whose slots lie at the vertex slots' place.
    Buffer {
        fragment: bool,
        address: Addr,
        slot: ValueId,
        /// The attribute stride (`i64`) a vertex buffer is bound with, of its own.
        stride: Option<ValueId>,
    },
    /// An indexed draw of `primitive`: `count` indices of 16 or 32 bits (`wide`) at
    /// `indices`.
    Indexed {
        primitive: Primitive,
        count: ValueId,
        indices: Addr,
        wide: bool,
        instances: ValueId,
        base_vertex: ValueId,
        base_instance: ValueId,
    },
    /// A plain draw of `primitive`: `count` vertices from `start`.
    Plain {
        primitive: Primitive,
        start: ValueId,
        count: ValueId,
        instances: ValueId,
        base_instance: ValueId,
    },
    /// A patch draw: `count` patches from `start` of `points` control points each, their factors at `factors`, their patch
    /// indices at `patch_indices` and, for an indexed patch draw, their control-point indices at
    /// `control_points`.
    Patches {
        start: ValueId,
        count: ValueId,
        points: ValueId,
        patch_indices: Addr,
        control_points: Option<Addr>,
        instances: ValueId,
        base_instance: ValueId,
        factors: Addr,
        scale: FactorScale,
    },
    /// The address of a buffer at `slot` (`i32`) of the object function of a mesh draw, or of its
    /// mesh function (`mesh`).
    MeshBuffer {
        mesh: bool,
        address: Addr,
        slot: ValueId,
    },
    /// A mesh draw: `draw` its grid, its object and its mesh threadgroup's size (each a `uint3`),
    /// the grid in threads where `threads`.
    Mesh { draw: [ValueId; 3], threads: bool },
    /// A reset.
    Reset,
    /// A dispatch: `grid` its grid and its threadgroup's size (each a `uint3`), the grid in threads
    /// where `threads`.
    Dispatch { grid: [ValueId; 2], threads: bool },
    /// A dispatch's stage-in region: its origin and its size, each a `uint3`.
    StageIn { region: [ValueId; 2] },
    /// A dispatch's threadgroup memory `length` at `index` (each an `i32`, read as unsigned).
    Length { length: ValueId, index: ValueId },
    /// A dispatch's reset.
    ResetDispatch,
    /// A dispatch's pipeline state, by its word.
    DispatchState { state: Addr },
    /// A draw's pipeline state, by its word.
    DrawState { state: Addr },
    /// Nothing: the function's facts state it.
    Stated,
    /// A copy of command `index` (`i32`, read as unsigned) of the buffer of word `records`: a
    /// dispatch where `dispatch`, else a draw.
    Copy {
        records: Addr,
        index: ValueId,
        dispatch: bool,
    },
}

/// The primitive type a draw names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    /// A constant.
    Constant(PrimitiveType),
    /// A value of the function's (`i32`, an `MTLPrimitiveType`).
    Value(ValueId),
}

/// A patch draw's tessellation factor scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorScale {
    /// A constant: the bits of what the control stage multiplies by; `None` draws no patch.
    Constant(Option<u32>),
    /// A value of the function's (`float`).
    Value(ValueId),
}

/// The commands a command buffer holds (`command_buffer::size`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Count {
    /// The command buffer's word: its records' device address.
    pub records: Addr,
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

/// SPIR-V words of a run-time factor scale's rounding, past [`WORDS`].
const SCALE_WORDS: u32 = 300;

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
            Write::MeshBuffer { mesh: false, .. } => "access.commands.object_buffer".into(),
            Write::MeshBuffer { mesh: true, .. } => "access.commands.mesh_buffer".into(),
            Write::Mesh { .. } => "access.commands.draw_mesh".into(),
            Write::Reset | Write::ResetDispatch => "access.commands.reset".into(),
            Write::Dispatch { .. } => "access.commands.dispatch".into(),
            Write::StageIn { .. } => "access.commands.stage_in_region".into(),
            Write::Length { .. } => "access.commands.threadgroup_memory_length".into(),
            Write::DispatchState { .. } => "access.commands.dispatch_state".into(),
            Write::DrawState { .. } => "access.commands.draw_state".into(),
            Write::Stated => "access.commands.stated".into(),
            Write::Copy { .. } => "access.commands.copy".into(),
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self.write {
            Write::Patches {
                scale: FactorScale::Value(_),
                ..
            } => WORDS + SCALE_WORDS,
            Write::Dispatch { .. } => WORDS + dispatch::WORDS,
            Write::Mesh { .. } => WORDS + mesh::WORDS,
            Write::Stated => 0,
            _ => WORDS,
        }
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

/// The factor scale operand `v`.
fn factor_scale(cx: &SelectCx<'_>, v: Value) -> Result<FactorScale, Error> {
    let constant = constant_bits(cx, v).and_then(|bits| u32::try_from(bits).ok());
    Ok(match constant {
        Some(bits) => {
            FactorScale::Constant(tessellation_factor_scale(f32::from_bits(bits)).map(f32::to_bits))
        }
        None => FactorScale::Value(value(cx, v)?),
    })
}

/// The primitive type `v` of a draw, `indexed` or not, stated of the function
/// ([`RuntimeFact::EncodedDraw`]): each constant that reaches it, or that it is found as the
/// function runs.
fn primitive(cx: &mut SelectCx<'_>, v: Value, indexed: bool) -> Result<Primitive, Error> {
    let mut types: Vec<Option<PrimitiveType>> = Vec::new();
    for raw in dispatch::integers(cx, v) {
        let of = raw.and_then(|raw| PrimitiveType::try_from(raw).ok());
        if !types.contains(&of) {
            types.push(of);
        }
    }
    for &primitive_type in &types {
        cx.facts.insert(RuntimeFact::EncodedDraw {
            primitive_type,
            indexed,
        });
    }
    Ok(match types.as_slice() {
        &[Some(of)] => Primitive::Constant(of),
        _ => Primitive::Value(value(cx, v)?),
    })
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

/// Command buffer `records`'s word: an object word, or the eight bytes of a pointer the function
/// loaded from memory, chose or passed on, which are the word of the field they came from. A
/// pointer to anything the function was given is no command buffer, and its family's refusal.
fn word(cx: &mut SelectCx<'_>, records: Value) -> Result<Addr, Error> {
    if matches!(records, Value::Inst(i) if cx.families.access.objects.contains(&i)) {
        return Ok(Addr::Wide(operand(cx, records)?));
    }
    loaded_address(cx, records)?
        .ok_or_else(|| Unsupported::not_implemented(Feature::ArgumentBufferObjects).into())
}

/// Select the read of a command buffer's size; `None` for any other instruction.
pub fn select_count(cx: &mut SelectCx<'_>, inst: &Inst) -> Result<Option<Count>, Error> {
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
        args.get(i)
            .copied()
            .ok_or_else(|| crate::error::invariant("an encoder operation without its operands"))
    };
    let records = word(cx, arg(0)?)?;
    let unbuilt =
        || -> Error { Unsupported::not_implemented(Feature::GpuEncodedIndirectCommands).into() };
    let kernel = cx.stage == Stage::Kernel;
    let write = match op {
        IndirectCommand::SetBuffer { stage, strided, .. }
            if matches!(stage, CommandStage::Vertex | CommandStage::Fragment)
                || stage == CommandStage::Kernel && kernel =>
        {
            // The attribute stride form of all ones is the pipeline's own stride. Of a kernel
            // buffer no other is lowered.
            let stride = match strided && constant_bits(cx, arg(3)?) != Some(u64::MAX) {
                true if stage == CommandStage::Vertex => Some(value(cx, arg(3)?)?),
                true => return Err(unbuilt()),
                false => None,
            };
            needs(cx)?;
            Write::Buffer {
                fragment: stage == CommandStage::Fragment,
                stride,
                address: metal_address(cx, arg(2)?, m)?,
                slot: value(cx, arg(if strided { 4 } else { 3 })?)?,
            }
        }
        IndirectCommand::SetBuffer {
            stage: stage @ (CommandStage::Object | CommandStage::Mesh),
            ..
        } => {
            needs(cx)?;
            Write::MeshBuffer {
                mesh: stage == CommandStage::Mesh,
                address: metal_address(cx, arg(2)?, m)?,
                slot: value(cx, arg(3)?)?,
            }
        }
        IndirectCommand::DrawMesh { threads } => {
            needs(cx)?;
            mesh::state_sizes(cx, arg(3)?, arg(4)?);
            Write::Mesh {
                draw: [
                    value(cx, arg(2)?)?,
                    value(cx, arg(3)?)?,
                    value(cx, arg(4)?)?,
                ],
                threads,
            }
        }
        IndirectCommand::SetObjectThreadgroupMemoryLength => {
            mesh::state_lengths(cx, arg(2)?, arg(3)?);
            Write::Stated
        }
        IndirectCommand::DrawIndexedPrimitives { wide, .. } => {
            let primitive = primitive(cx, arg(2)?, true)?;
            needs(cx)?;
            Write::Indexed {
                primitive,
                count: value(cx, arg(3)?)?,
                indices: metal_address(cx, arg(4)?, m)?,
                wide,
                instances: value(cx, arg(5)?)?,
                base_vertex: value(cx, arg(6)?)?,
                base_instance: value(cx, arg(7)?)?,
            }
        }
        IndirectCommand::DrawPrimitives => {
            let primitive = primitive(cx, arg(2)?, false)?;
            needs(cx)?;
            Write::Plain {
                primitive,
                start: value(cx, arg(3)?)?,
                count: value(cx, arg(4)?)?,
                instances: value(cx, arg(5)?)?,
                base_instance: value(cx, arg(6)?)?,
            }
        }
        // The factors' instance stride (operand 9) is not read (the module's doc).
        IndirectCommand::DrawPatches { .. } => {
            needs(cx)?;
            Write::Patches {
                start: value(cx, arg(3)?)?,
                count: value(cx, arg(4)?)?,
                points: value(cx, arg(2)?)?,
                patch_indices: metal_address(cx, arg(5)?, m)?,
                control_points: None,
                instances: value(cx, arg(6)?)?,
                base_instance: value(cx, arg(7)?)?,
                factors: metal_address(cx, arg(8)?, m)?,
                scale: factor_scale(cx, arg(10)?)?,
            }
        }
        // The same, the control-point indices at operand 6 and every later operand one on.
        IndirectCommand::DrawIndexedPatches { .. } => {
            needs(cx)?;
            Write::Patches {
                start: value(cx, arg(3)?)?,
                count: value(cx, arg(4)?)?,
                points: value(cx, arg(2)?)?,
                patch_indices: metal_address(cx, arg(5)?, m)?,
                control_points: Some(metal_address(cx, arg(6)?, m)?),
                instances: value(cx, arg(7)?)?,
                base_instance: value(cx, arg(8)?)?,
                factors: metal_address(cx, arg(9)?, m)?,
                scale: factor_scale(cx, arg(11)?)?,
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
                dispatch: false,
            }
        }
        IndirectCommand::CopyComputeCommand if kernel => {
            cx.facts.insert(RuntimeFact::DispatchCopies);
            Write::Copy {
                records: word(cx, arg(2)?)?,
                index: value(cx, arg(3)?)?,
                dispatch: true,
            }
        }
        IndirectCommand::Dispatch { exact_threads } if kernel => {
            dispatch::state_sizes(cx, arg(3)?, exact_threads);
            Write::Dispatch {
                grid: dispatch::pair(cx, arg(2)?, arg(3)?)?,
                threads: exact_threads,
            }
        }
        IndirectCommand::SetThreadgroupMemoryLength if kernel => {
            dispatch::state_lengths(cx, arg(2)?, arg(3)?);
            Write::Length {
                length: value(cx, arg(2)?)?,
                index: value(cx, arg(3)?)?,
            }
        }
        IndirectCommand::SetStageInRegion if kernel => Write::StageIn {
            region: dispatch::pair(cx, arg(2)?, arg(3)?)?,
        },
        IndirectCommand::ComputeBarrier { enabled } if kernel => {
            if enabled {
                cx.facts.insert(RuntimeFact::EncodedBarrier);
            }
            Write::Stated
        }
        IndirectCommand::RenderBarrier { enabled } => {
            if enabled {
                cx.facts.insert(RuntimeFact::EncodedDrawBarrier);
            }
            Write::Stated
        }
        IndirectCommand::ResetComputeCommand if kernel => Write::ResetDispatch,
        IndirectCommand::SetComputePipeline if kernel => {
            let state = word(cx, arg(2)?)?;
            cx.facts.insert(RuntimeFact::EncodedDispatchState);
            Write::DispatchState { state }
        }
        IndirectCommand::SetRenderPipeline => {
            needs(cx)?;
            let state = word(cx, arg(2)?)?;
            cx.facts.insert(RuntimeFact::EncodedDrawState);
            Write::DrawState { state }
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
    let u64_ = fb.uint_ty(64)?;
    fb.convert(ConvOp::UConvert, x, u64_)
}

/// The `u32` of the header at `records` (a `u64`) plus `at`.
fn header(fb: &mut FunctionBuilder<'_>, records: SValue, at: u32) -> BResult<SValue> {
    let at = fb.u64_value(u64::from(at))?;
    let p = fb.binary(BinOp::IAdd, records, at)?;
    let u32_ = fb.uint_ty(32)?;
    let place = fb.device_place_read_only(p, u32_)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

/// The header's capacity, vertex slots, fragment slots and stride at `records` (a `u64`), and the
/// header's address at each of `addresses` (a `u64`: a reset's or a plain draw's reset index
/// address, an address write's nil buffer address, a mesh draw's mark), each read only where `records` is not 0: a word of 0, a nil command buffer's
/// `gpuResourceID`, holds no records, and its header is all zeros, a capacity of 0, so the
/// operation writes nothing and reads no byte at address 0.
fn headers(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    addresses: &'static [u32],
) -> BResult<Vec<SValue>> {
    let zero = fb.u64_value(0)?;
    let present = fb.binary(BinOp::INotEqual, records, zero)?;
    let read: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let mut words = Vec::with_capacity(4 + addresses.len());
        for at in [
            Records::CAPACITY_AT,
            Records::VERTEX_SLOTS_AT,
            Records::FRAGMENT_SLOTS_AT,
            Records::STRIDE_AT,
        ] {
            words.push(header(fb, records, at)?);
        }
        for &at in addresses {
            let at = fb.u64_value(u64::from(at))?;
            let at = fb.binary(BinOp::IAdd, records, at)?;
            let u64_ = fb.uint_ty(64)?;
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
        let mut words = vec![fb.u32_value(0)?; 4];
        for _ in addresses {
            words.push(fb.u64_value(0)?);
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
    let records = emit_address(cx, fb, &c.records)?;
    let zero = fb.u64_value(0)?;
    let present = fb.binary(BinOp::INotEqual, records, zero)?;
    let read: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let capacity = header(fb, records, Records::CAPACITY_AT)?;
        Ok(ArmEnd::FallThrough(vec![capacity]))
    });
    let none: ArmFn<'_, ()> =
        Box::new(move |fb, _| Ok(ArmEnd::FallThrough(vec![fb.u32_value(0)?])));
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
    let zero = fb.u64_value(0)?;
    let null = fb.binary(BinOp::IEqual, address, zero)?;
    fb.select(null, nil, address)
}

/// The word a command holds of a buffer at `address`, `nil` for a nil buffer's.
fn buffer_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    address: &Addr,
    nil: SValue,
) -> BResult<SValue> {
    let address = emit_address(cx, fb, address)?;
    let address = or_nil(fb, address, nil)?;
    // Added as its negative, a sign extension of 32 bits: AMD's Windows compiler writes the
    // constant of a 64-bit add or subtraction as a 32-bit literal, which the hardware
    // sign-extends, so a subtracted 2^31 would be 4 GiB off.
    let bias = fb.u64_value(SLOT_ADDRESS_BIAS.wrapping_neg())?;
    fb.binary(BinOp::IAdd, address, bias)
}

/// The bits a command holds of factor scale `scale` (a `float`), a `u32`, and `instances`, 0 under
/// a scale that draws no patch: `bind::tessellation_factor_scale` of a run-time value, in integer
/// operations.
fn scaled_instances(
    fb: &mut FunctionBuilder<'_>,
    scale: SValue,
    instances: SValue,
) -> BResult<(SValue, SValue)> {
    let form = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 1,
    };
    let half = texel_round::f32_to_half(fb, form, scale, HalfRounding::NearestEven)?;
    let u32_ = fb.uint_ty(32)?;
    let bits = fb.convert(ConvOp::Bitcast, half, u32_)?;
    // Positive, and no NaN: the bits from 1 to infinity's.
    let (one, infinity) = (fb.u32_value(1)?, fb.u32_value(f32::INFINITY.to_bits())?);
    let from = fb.binary(BinOp::ISub, bits, one)?;
    let draws = fb.binary(BinOp::ULessThan, from, infinity)?;
    let infinite = fb.binary(BinOp::IEqual, bits, infinity)?;
    let largest = fb.u32_value(LARGEST_FACTOR_SCALE.to_bits())?;
    let bits = fb.select(infinite, largest, bits)?;
    let unscaled = fb.u32_value(1f32.to_bits())?;
    let bits = fb.select(draws, bits, unscaled)?;
    let zero = fb.u32_value(0)?;
    Ok((bits, fb.select(draws, instances, zero)?))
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
    let first = fb.u64_value(u64::from(Records::HEADER_BYTES))?;
    let past = fb.binary(BinOp::IAdd, records, first)?;
    fb.binary(BinOp::IAdd, past, scaled)
}

/// The address of the strips' words of command `index` of the records at `records` (a `u64`), a
/// buffer of `capacity` commands of `stride` bytes each ([`Records::strips`]).
fn strips_at(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    index: SValue,
    (capacity, stride): (SValue, SValue),
) -> BResult<SValue> {
    let past = command_at(fb, records, capacity, stride)?;
    let i = wide(fb, index)?;
    let each = fb.u64_value(u64::from(Records::STRIP_BYTES))?;
    let own = fb.binary(BinOp::IMul, i, each)?;
    fb.binary(BinOp::IAdd, past, own)
}

/// The low 32 bits of a pipeline state's word `state` (a `u64`).
fn state_word(fb: &mut FunctionBuilder<'_>, state: SValue) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    fb.convert(ConvOp::UConvert, state, u32_)
}

/// What [`copy_bytes`] writes.
#[derive(Clone, Copy)]
enum Bytes {
    /// The bytes at an address (a `u64`, a multiple of 8).
    At(SValue),
    /// Zeros.
    Zeros,
}

/// Emit the copy of `bytes` (a `u32`, a multiple of 8) bytes, eight at a time, of `from` to the
/// address `to` (a `u64`, a multiple of 8).
fn copy_bytes(fb: &mut FunctionBuilder<'_>, from: Bytes, to: SValue, bytes: SValue) -> BResult<()> {
    let u32_ = fb.uint_ty(32)?;
    let u64_ = fb.uint_ty(64)?;
    let at = fb.local_var(u32_, None)?;
    let at = fb.var_ptr(at)?;
    let zero = fb.u32_value(0)?;
    fb.store(at, zero, MemAccess::default())?;
    let word = MemAccess {
        aligned: Some(8),
        ..MemAccess::default()
    };
    let body: LoopFn<'_, ()> = Box::new(move |fb, cx, lc| {
        let byte = fb.load(at, MemAccess::default())?;
        let done = fb.binary(BinOp::UGreaterThanEqual, byte, bytes)?;
        let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(cx, done, exit, None)?;
        let offset = wide(fb, byte)?;
        let held = match from {
            Bytes::At(from) => {
                let read = fb.binary(BinOp::IAdd, from, offset)?;
                let read = fb.device_place(read, u64_)?;
                fb.load(read, word)?
            }
            Bytes::Zeros => fb.u64_value(0)?,
        };
        let write = fb.binary(BinOp::IAdd, to, offset)?;
        let write = fb.device_place(write, u64_)?;
        fb.store(write, held, word)?;
        let eight = fb.u32_value(8)?;
        let next = fb.binary(BinOp::IAdd, byte, eight)?;
        fb.store(at, next, MemAccess::default())
    });
    fb.loop_(&mut (), LoopSpec::default(), body)?;
    Ok(())
}

/// Emit the copy of command `source` over command `target` (each a buffer's word and a command's
/// index): `stride` bytes and those past the last command, eight at a time, where both indices lie below their buffer's capacity
/// and the two buffers' commands hold as many vertex slots and bytes, so the same fields.
fn emit_copy(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    target: (SValue, SValue),
    source: (SValue, SValue),
) -> BResult<()> {
    let to = headers(fb, target.0, &[])?;
    let from = headers(fb, source.0, &[])?;
    let (&[written, to_vertex, _, stride], &[read, from_vertex, _, from_stride]) =
        (to.as_slice(), from.as_slice())
    else {
        return Err(cx.fail("an indirect command buffer's header without its words"));
    };
    let mut valid = fb.binary(BinOp::ULessThan, target.1, written)?;
    let readable = fb.binary(BinOp::ULessThan, source.1, read)?;
    valid = fb.binary(BinOp::LogicalAnd, valid, readable)?;
    for (to, from) in [(to_vertex, from_vertex), (stride, from_stride)] {
        let same = fb.binary(BinOp::IEqual, to, from)?;
        valid = fb.binary(BinOp::LogicalAnd, valid, same)?;
    }
    let copy: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let u64_ = fb.uint_ty(64)?;
        let to = command_at(fb, target.0, target.1, stride)?;
        let from = command_at(fb, source.0, source.1, stride)?;
        copy_bytes(fb, Bytes::At(from), to, stride)?;
        let word = MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        };
        let from = strips_at(fb, source.0, source.1, (read, from_stride))?;
        let to = strips_at(fb, target.0, target.1, (written, stride))?;
        for at in (0..Records::STRIP_BYTES).step_by(8) {
            let at = fb.u64_value(at.into())?;
            let from = fb.binary(BinOp::IAdd, from, at)?;
            let from = fb.device_place(from, u64_)?;
            let held = fb.load(from, word)?;
            let to = fb.binary(BinOp::IAdd, to, at)?;
            let to = fb.device_place(to, u64_)?;
            fb.store(to, held, word)?;
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), valid, copy, None)?;
    Ok(())
}

/// Puts in `stores` the type words of a draw of `primitive` whose record's fields past its slot
/// words begin at `token`, and its strips' words at `strips` ([`Records::draws`]): 1 at its type's,
/// 0 at each other's.
fn put_types(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    stores: &mut Vec<(SValue, SValue, u8)>,
    (token, strips): (SValue, SValue),
    primitive: Primitive,
) -> BResult<()> {
    let (zero, one) = (fb.u32_value(0)?, fb.u32_value(1)?);
    let read = match primitive {
        Primitive::Constant(_) => None,
        Primitive::Value(v) => Some(cx.operand(fb, v)?),
    };
    for &of in PrimitiveType::ALL {
        let word = match (primitive, read) {
            (Primitive::Constant(own), _) if own == of => one,
            (Primitive::Value(_), Some(read)) => {
                let raw = fb.u32_value(of.as_raw())?;
                let same = fb.binary(BinOp::IEqual, read, raw)?;
                fb.select(same, one, zero)?
            }
            _ => zero,
        };
        let at = match type_word(of) {
            TypeWord::PastSlots(at) => (token, at),
            TypeWord::OfStrips(at) => (strips, at),
        };
        put_words(fb, stores, at, &[word])?;
    }
    Ok(())
}

/// Puts in `stores` the `u32`s `words`, from `at` bytes past the address `from` on.
fn put_words(
    fb: &mut FunctionBuilder<'_>,
    stores: &mut Vec<(SValue, SValue, u8)>,
    (from, at): (SValue, u32),
    words: &[SValue],
) -> BResult<()> {
    for (word, &x) in words.iter().enumerate() {
        let at = fb.u64_value(u64::from(at + 4 * word as u32))?;
        stores.push((fb.binary(BinOp::IAdd, from, at)?, x, 4));
    }
    Ok(())
}

/// Emit command `c`'s writes, where its index is below the capacity (and its slot below its
/// stage's count); a command buffer word of 0 reads and writes nothing ([`headers`]).
pub fn emit(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, c: &Command) -> BResult<()> {
    if c.write == Write::Stated {
        return Ok(());
    }
    let records = emit_address(cx, fb, &c.records)?;
    if let Write::Copy {
        records: source,
        index,
        dispatch,
    } = &c.write
    {
        let target = (records, cx.operand(fb, c.index)?);
        let source = (emit_address(cx, fb, source)?, cx.operand(fb, *index)?);
        return match dispatch {
            true => dispatch::emit_copy(cx, fb, target, source),
            false => emit_copy(cx, fb, target, source),
        };
    }
    let addresses: &[u32] = match &c.write {
        Write::Reset | Write::Plain { .. } | Write::Mesh { .. } => &[Records::RESET_INDEX_AT],
        Write::Buffer { .. } | Write::Indexed { .. } | Write::Patches { .. } => &[Records::NIL_AT],
        Write::MeshBuffer { .. } => &[Records::NIL_AT, Records::RESET_INDEX_AT],
        Write::Dispatch { .. }
        | Write::StageIn { .. }
        | Write::Length { .. }
        | Write::ResetDispatch
        | Write::DispatchState { .. }
        | Write::DrawState { .. } => &[],
        Write::Copy { .. } | Write::Stated => {
            return Err(cx.fail("a command's copy past its own emission"))
        }
    };
    let words = headers(fb, records, addresses)?;
    let [capacity, vertex_slots, fragment_slots, stride, extra @ ..] = words.as_slice() else {
        return Err(cx.fail("an indirect command buffer's header without its words"));
    };
    let (capacity, vertex_slots, fragment_slots, stride) =
        (*capacity, *vertex_slots, *fragment_slots, *stride);
    // A mesh buffer's mark, past the nil buffer's address.
    let mark = extra.get(1).copied();
    // The reset index address of a reset or a plain draw, a mesh draw's mark, the nil buffer's
    // address of an address write.
    let extra = extra.first().copied();
    let nil = |cx: &mut EmitCx<'_>| {
        extra.ok_or_else(|| cx.fail("an address write without its header's nil buffer address"))
    };
    let index = cx.operand(fb, c.index)?;
    let mut valid = fb.binary(BinOp::ULessThan, index, capacity)?;
    let command = command_at(fb, records, index, stride)?;
    let eight = fb.u32_value(Records::SLOT_BYTES)?;
    // Past the slots' words: of a draw's record, whose words may hold strides too, its last bytes.
    let index_at = match &c.write {
        Write::Dispatch { .. }
        | Write::StageIn { .. }
        | Write::Length { .. }
        | Write::ResetDispatch
        | Write::DispatchState { .. } => fb.binary(BinOp::IMul, vertex_slots, eight)?,
        _ => {
            let tail = fb.u32_value(Records::TAIL_BYTES)?;
            fb.binary(BinOp::ISub, stride, tail)?
        }
    };
    let token = wide(fb, index_at)?;
    let token = fb.binary(BinOp::IAdd, command, token)?;
    // Each store: its address (a `u64`), its value, and its bytes (4 or 8).
    let mut stores: Vec<(SValue, SValue, u8)> = Vec::new();
    // A `u32` store made where its condition holds too.
    let mut held: Option<(SValue, SValue, SValue)> = None;
    // The threadgroup memory lengths of a dispatch reset, past `token`: the header's fragment slots,
    // which a buffer of dispatches has none of.
    let lengths = fragment_slots;
    let zeroed = (c.write == Write::ResetDispatch).then_some(lengths);
    // Store `x`, of `bytes` bytes, `at` bytes past the token.
    let put = |fb: &mut FunctionBuilder<'_>,
               stores: &mut Vec<(SValue, SValue, u8)>,
               at: u32,
               (x, bytes): (SValue, u8)|
     -> BResult<()> {
        let at = fb.u64_value(u64::from(at))?;
        stores.push((fb.binary(BinOp::IAdd, token, at)?, x, bytes));
        Ok(())
    };
    match &c.write {
        Write::Copy { .. } | Write::Stated => {}
        Write::Dispatch { grid, threads } => {
            dispatch::put_dispatch(cx, fb, token, (*grid, *threads), &mut stores)?;
        }
        Write::StageIn { region } => {
            dispatch::put_stage_in(cx, fb, token, *region, &mut stores)?;
        }
        Write::Length { length, index } => {
            let index = cx.operand(fb, *index)?;
            let holds = fb.binary(BinOp::ULessThan, index, lengths)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, holds)?;
            let length = cx.operand(fb, *length)?;
            stores.push((dispatch::length_at(fb, token, index)?, length, 4));
        }
        Write::ResetDispatch => dispatch::put_reset(fb, token, &mut stores)?,
        Write::DispatchState { state } => {
            let state = emit_address(cx, fb, state)?;
            let state = state_word(fb, state)?;
            dispatch::put_state(fb, token, state, &mut stores)?;
        }
        Write::DrawState { state } => {
            let state = emit_address(cx, fb, state)?;
            let state = state_word(fb, state)?;
            let strips = strips_at(fb, records, index, (capacity, stride))?;
            put_words(
                fb,
                &mut stores,
                (strips, Records::STATE_OF_STRIPS),
                &[state],
            )?;
        }
        Write::Buffer {
            fragment,
            address,
            slot,
            stride: attribute_stride,
        } => {
            let slot = cx.operand(fb, *slot)?;
            let count = match fragment {
                false => vertex_slots,
                true => fragment_slots,
            };
            let bound = fb.binary(BinOp::ULessThan, slot, count)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, bound)?;
            // A vertex buffer's word lies its slot's words from the first on, a fragment buffer's
            // as many before the end of the slots' words as slots follow it.
            let at = match fragment {
                false => fb.binary(BinOp::IMul, slot, eight)?,
                true => {
                    let left = fb.binary(BinOp::ISub, count, slot)?;
                    let left = fb.binary(BinOp::IMul, left, eight)?;
                    fb.binary(BinOp::ISub, index_at, left)?
                }
            };
            let at = wide(fb, at)?;
            if let Some(attribute_stride) = attribute_stride {
                // The commands hold strides where their slots' words alone do not reach the rest.
                let slots = fb.binary(BinOp::IAdd, vertex_slots, fragment_slots)?;
                let slots = fb.binary(BinOp::IMul, slots, eight)?;
                let holds = fb.binary(BinOp::INotEqual, slots, index_at)?;
                let four = fb.u32_value(4)?;
                let past = fb.binary(BinOp::IMul, vertex_slots, eight)?;
                let own = fb.binary(BinOp::IMul, slot, four)?;
                let place = fb.binary(BinOp::IAdd, past, own)?;
                let place = wide(fb, place)?;
                let place = fb.binary(BinOp::IAdd, command, place)?;
                let read = cx.operand(fb, *attribute_stride)?;
                let u32_ = fb.uint_ty(32)?;
                let read = fb.convert(ConvOp::UConvert, read, u32_)?;
                held = Some((holds, place, read));
            }
            let to = fb.binary(BinOp::IAdd, command, at)?;
            let word = nil(cx)?;
            stores.push((to, buffer_word(cx, fb, address, word)?, 8));
        }
        Write::MeshBuffer {
            mesh,
            address,
            slot,
        } => {
            let Some(mark) = mark else {
                return Err(cx.fail("a mesh buffer's write without its header's mark"));
            };
            let slot = cx.operand(fb, *slot)?;
            let (at, holds) = mesh::slot(fb, mark, (slot, *mesh))?;
            valid = fb.binary(BinOp::LogicalAnd, valid, holds)?;
            let at = wide(fb, at)?;
            let to = fb.binary(BinOp::IAdd, command, at)?;
            let word = nil(cx)?;
            stores.push((to, buffer_word(cx, fb, address, word)?, 8));
        }
        Write::Mesh { draw, threads } => {
            let Some(mark) = extra else {
                return Err(cx.fail("a mesh draw without its header's mark"));
            };
            let places = (command, token, mark);
            let holds = mesh::put_draw(cx, fb, places, (*draw, *threads), &mut stores)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, holds)?;
        }
        Write::Indexed {
            primitive,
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
            let unit = fb.u32_value(unit)?;
            let bytes = fb.binary(BinOp::IMul, count, unit)?;
            let ty = fb.u32_value(ty)?;
            let zero = fb.u32_value(0)?;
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
                put(fb, &mut stores, at, (x, 4))?;
            }
            let strips = strips_at(fb, records, index, (capacity, stride))?;
            put_types(cx, fb, &mut stores, (token, strips), *primitive)?;
        }
        Write::Plain {
            primitive,
            start,
            count,
            instances,
            base_instance,
        } => {
            let draw = [*count, *instances, *start, *base_instance];
            for (word, x) in draw.into_iter().enumerate() {
                let x = cx.operand(fb, x)?;
                put(fb, &mut stores, PLAIN_AT + 4 * word as u32, (x, 4))?;
            }
            // The index token of a reset, and the indexed draw's index count: 0.
            let Some(reset) = extra else {
                return Err(cx.fail("a plain draw without its header's reset index address"));
            };
            stores.push((token, reset, 8));
            let ty = fb.u32_value(Records::INDEX_UINT32)?;
            let zero = fb.u32_value(0)?;
            for (at, x) in [(8, zero), (12, ty), (DRAW_AT, zero)] {
                put(fb, &mut stores, at, (x, 4))?;
            }
            let strips = strips_at(fb, records, index, (capacity, stride))?;
            put_types(cx, fb, &mut stores, (token, strips), *primitive)?;
        }
        Write::Patches {
            start,
            count,
            points,
            patch_indices,
            control_points,
            instances,
            base_instance,
            factors,
            scale,
        } => {
            let nil = nil(cx)?;
            let factors = emit_address(cx, fb, factors)?;
            let factors = or_nil(fb, factors, nil)?;
            stores.push((token, factors, 8));
            let patch_indices = emit_address(cx, fb, patch_indices)?;
            put(fb, &mut stores, PATCH_INDICES_AT, (patch_indices, 8))?;
            if let Some(control_points) = control_points {
                let control_points = emit_address(cx, fb, control_points)?;
                let control_points = or_nil(fb, control_points, nil)?;
                put(fb, &mut stores, CONTROL_POINTS_AT, (control_points, 8))?;
            }
            let instances = cx.operand(fb, *instances)?;
            let (scale, instances) = match *scale {
                FactorScale::Constant(Some(scale)) => (fb.u32_value(scale)?, instances),
                FactorScale::Constant(None) => (fb.u32_value(1f32.to_bits())?, fb.u32_value(0)?),
                FactorScale::Value(scale) => {
                    let scale = cx.operand(fb, scale)?;
                    scaled_instances(fb, scale, instances)?
                }
            };
            // `Records::patch_word`.
            let mask = fb.u32_value(Records::PATCH_POINTS)?;
            let points = cx.operand(fb, *points)?;
            let points = fb.binary(BinOp::BitwiseAnd, points, mask)?;
            let word = fb.binary(BinOp::BitwiseOr, scale, points)?;
            put(fb, &mut stores, Records::FACTOR_SCALE_PAST_SLOTS, (word, 4))?;
            let draw = [
                cx.operand(fb, *count)?,
                instances,
                cx.operand(fb, *start)?,
                cx.operand(fb, *base_instance)?,
            ];
            for (word, x) in draw.into_iter().enumerate() {
                put(fb, &mut stores, DRAW_AT + 4 * word as u32, (x, 4))?;
            }
            // The plain draw's vertex count: 0.
            let zero = fb.u32_value(0)?;
            put(fb, &mut stores, PLAIN_AT, (zero, 4))?;
        }
        Write::Reset => {
            let Some(reset) = extra else {
                return Err(cx.fail("a reset without its header's reset index address"));
            };
            stores.push((token, reset, 8));
            let ty = fb.u32_value(Records::INDEX_UINT32)?;
            let zero = fb.u32_value(0)?;
            let words = [(8, zero), (12, ty)]
                .into_iter()
                .chain((0..5u32).map(|word| (DRAW_AT + 4 * word, zero)))
                .chain((0..4u32).map(|word| (PLAIN_AT + 4 * word, zero)));
            for (at, x) in words {
                put(fb, &mut stores, at, (x, 4))?;
            }
        }
    }
    let write: ArmFn<'_, ()> = Box::new(move |fb, _| {
        for (to, x, bytes) in stores {
            let ty = fb.uint_ty(8 * bytes)?;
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
        if let Some(lengths) = zeroed {
            dispatch::reset_lengths(fb, token, lengths)?;
        }
        if let Some((holds, to, x)) = held {
            let write: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let u32_ = fb.uint_ty(32)?;
                let place = fb.device_place(to, u32_)?;
                let word = MemAccess {
                    aligned: Some(4),
                    ..MemAccess::default()
                };
                fb.store(place, x, word)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            fb.if_(&mut (), holds, write, None)?;
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), valid, write, None)?;
    Ok(())
}
