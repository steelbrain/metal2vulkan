//! The synthesized stages of a tessellation pipeline.
//!
//! Metal has no tessellation control stage: a compute pass writes each patch's tessellation
//! factors to a buffer the render encoder binds (`setTessellationFactorBuffer:offset:
//! instanceStride:`), and the fixed-function tessellator reads them before the post-tessellation
//! vertex function runs once per generated vertex. Vulkan's tessellator takes its levels from a
//! tessellation control shader, so a tessellation pipeline has four stages:
//!
//! - the **vertex stage** ([`vertex_module`]) runs once per patch, each patch being the one
//!   control point of a `PATCH_LIST` patch: it writes `VertexIndex` (the patch's position, the
//!   draw's `patchStart` plus its index in the draw) and `InstanceIndex` (Metal's instance index,
//!   the base instance included) to the fixed locations
//!   `TessellationStage::PATCH_INDEX_LOCATION` and `TessellationStage::INSTANCE_LOCATION`, and,
//!   on a profile with `shaderDrawParameters`, `BaseInstance` (the draw's base instance, Metal's
//!   `baseInstance`: the consumer draws with it as the first instance) to
//!   `TessellationStage::BASE_INSTANCE_LOCATION`;
//! - the **control stage** ([`control_module`]), one invocation per patch (`OutputVertices` 1),
//!   hands the evaluation stage Metal's patch index ([`patch_index`]), the instance index and the
//!   base instance as patch outputs at the same locations, the patch's position at
//!   `TessellationStage::PATCH_POSITION_LOCATION` (a fragment function's `[[primitive_id]]`
//!   behind the evaluation stage, whatever the patch index), and each of the patch's `N` control
//!   points' elements ([`elements`]) from `TessellationStage::CONTROL_POINT_LOCATION`, and writes
//!   the patch's tessellation levels from its factors ([`levels`]);
//! - the post-tessellation vertex function's evaluation stage, then the fragment stage.
//!
//! The control stage declares the pipeline's tessellation modes: the patch domain, the spacing
//! (Metal's `integer` and `pow2` partitions are `SpacingEqual`, `pow2` levels rounded up to a
//! power of two first; the fractional ones are Vulkan's fractional spacings), and the vertex
//! order. Under Vulkan's default upper-left domain origin, whose `TessCoord` is Metal's
//! `position_in_patch` lane for lane, Metal's clockwise output winding is `VertexOrderCcw` and its
//! counter-clockwise one `VertexOrderCw`: MoltenVK maps Vulkan's orders to Metal's windings
//! reversed (`mvkMTLWindingFromSpvExecutionMode`, with SPIRV-Cross passing `gl_TessCoord` through
//! unchanged for that origin). Measured: both windings, the clockwise default and the
//! counter-clockwise one, match Metal's bytes (recorded on an Apple M3 Max) on RADV (Radeon 780M,
//! RX 7900 XTX), NVIDIA Turing and MoltenVK; other drivers are not measured.
//!
//! **The patch index**. Metal's patch index (`[[patch_id]]`, the element of the patch's control
//! points and per-patch attributes) is the patch's position, or, for a draw with a patch index
//! buffer, the `uint` at the position in that buffer (`patchIndexBuffer[patchStart + i]`), while
//! the factors stay at the position (Metal probes on an M4). The control stage reads that word at
//! the pushed `PatchIndexAddress` (the patch index buffer's address plus the draw's offset) plus
//! `4 · position`, unchecked, where that address is not 0 (a draw without a patch index buffer,
//! whose patch index is the position). Metal's validation stops a direct draw whose word lies past
//! the buffer; without it, Metal drew patch 0 there (probes 14b, 14d).
//!
//! **Control points**. Control point `k` of the patch whose index is `p` is element `p · N + k` of
//! its `PerPatchControlPoint` vertex buffers (wrapping `u32`), or, for a pipeline with a
//! control-point index type (`tessellationControlPointIndexType` `UInt16` or `UInt32`), the index
//! at that position in the draw's control-point index buffer: the `ushort` or `uint` at the pushed
//! `ControlPointIndexAddress` plus `(p · N + k) · size`, unchecked, a `ushort` from the word that
//! holds it (Metal probes on an M4, with and without a patch index buffer, direct and indirect).
//! The control stage hands each element to the evaluation stage, which fetches the control point's
//! attributes there (`lower::tessellation`). Of a function that states no count, `N` is the draw's
//! `numberOfPatchControlPoints` (an Apple M3 Max draws patches of 4 and of 5 through one state), at
//! the pushed `PatchControlPoints`, or, in a state made for indirect command buffers, the
//! command's, in the word of its scale (`IndirectDrawLayout::patch_word`): the stage hands the elements of the most control points a patch
//! has, 32, those past `N` the last one's, so it reads no index past the patch's, and hands `N` too. Metal's validation stops a
//! direct draw whose `(patchStart + patchCount) · N` indices pass the buffer; a patch index
//! buffer's patch indices are not checked against it, and an indirect draw is not checked (probe
//! 14e).
//!
//! **Factors.** A patch's `MTLTriangleTessellationFactorsHalf` (three edge factors and an inside
//! one, 8 bytes) or `MTLQuadTessellationFactorsHalf` (four and two, 12 bytes) sits at byte
//! `offset + position · size` (per-patch step functions) `+ instance · instanceStride`
//! (per-instance ones) of the factor buffer (`MTLTessellationFactorStepFunction`). The stage reads
//! them through the pushed `PushField::TessellationFactorAddress` (the factor buffer's address plus
//! the encoder's offset, a `u64`). Metal's validation requires the offset and the instance stride
//! to be multiples of 4, but plain Metal reads an offset of 2 at that byte (Metal probe case
//! `factor_offset_2` on an M4), so the stage reads the `half`s from an even byte: the words from
//! the one that holds it to the one that holds the last factor's byte, each holding two `half`s,
//! low half first, the first `half` that word's high one where the address is 2 past a multiple of
//! 4. The consumer refuses an odd offset or stride. Nothing contains the read: as Metal's own, a
//! read past the buffer reads whatever memory is there. Edge `k` is Vulkan's outer
//! level `k` and inside factor `k` its inner level `k` (Metal's edge 0 is the edge `u = 0`, 1
//! `v = 0`, 2 `u = 1` or `w = 0`, 3 `v = 1`, as Vulkan's outer levels; SPIRV-Cross maps them lane
//! for lane too). Then, as Metal states:
//!
//! 1. an edge factor that is negative, zero, or NaN culls the patch: every outer level is written
//!    0, and Vulkan discards a patch with an outer level at or below zero;
//! 2. with `tessellationFactorScaleEnabled`, every factor is multiplied by the encoder's scale, and
//!    in a state made for indirect command buffers by the command's own (a direct draw's is 1),
//!    which Metal converts to `half` first (the consumer pushes it so rounded, an infinite one as
//!    2^32, which takes every positive factor past the maximum level as infinity does, and draws
//!    nothing under one that is not a positive `half`, as Metal does:
//!    `bind::tessellation_factor_scale`); the product of two `half`s is exact in `float`;
//! 3. every factor is clamped to its partition's range: `[1, max]` for `pow2` and `integer`,
//!    `[1, max - 1]` for `fractionalOdd`, `[2, max]` for `fractionalEven`, `max` the descriptor's
//!    `maxTessellationFactor` (at most the device's `maxTessellationGenerationLevel`, which link
//!    checks, so Vulkan's own clamp to that level changes nothing); a NaN inside factor takes the
//!    range's lower end and an infinite one its upper end;
//! 4. `pow2` rounds a level up to the next power of two, and the stage rounds a scaled `integer`
//!    level up to an integer itself; Vulkan rounds the others as Metal does (up to an integer,
//!    an odd, or an even integer).
//!
//! **Levels at `half` precision**. A driver that hands the levels to Metal's tessellator (MoltenVK:
//! SPIRV-Cross writes them to an `MTLTriangleTessellationFactorsHalf` or
//! `MTLQuadTessellationFactorsHalf` buffer, the only factor format Metal's tessellator reads)
//! rounds each to `half` before Metal rounds it up. Every level is a `half` but a scaled one:
//! the product of two `half`s is exact in `float`, not in `half`. So the stage rounds a scaled
//! `integer` level up itself, which is exact in `half` (at most 64) and which Vulkan's own
//! rounding leaves as it is: `0x47F3` by `0x3007`, 1.000445, is level 2 on every device, where
//! MoltenVK drew one segment from the unrounded product (its `half` is 1.0). A `pow2` level is a
//! power of two already. A scaled fractional level stays the product, which such a driver rounds to
//! `half` (noted with the scale, `PrecisionNote::TessellationFactorScale`).
//!
//! **No float operation sees a NaN or an infinity.** Without `SignedZeroInfNanPreserve` a Vulkan
//! implementation may assume that no operand or result of a float operation is a NaN or an
//! infinity, so neither the cull nor the clamp may rest on how a float comparison treats one.
//! Each factor is classified on its `half` bits with integer operations (a culling edge factor
//! is outside `[0x0001, 0x7c00]`; a finite positive one is in `[0x0001, 0x7bff]`; `+∞` is
//! `0x7c00`); only a finite positive factor becomes a `float` (its significand converted,
//! scaled by `Ldexp` and a power of two, exact whether it is normal or subnormal: every `half`
//! is a normal `float`), and the level of any other factor is a constant, its range's lower end
//! (NaN, zero, negative) or upper end (`+∞`). The pushed scale is a positive `half` or 2^32, so
//! the scaled product lies in `[2^-48, 2^48)`: every float the stage computes is finite.
//!
//! **Push fields** ([`address_fields`]): the factors' address, the patch indices' address and,
//! where read, the instance stride and the scale, within [`PUSH_BYTES`]. A control-point index
//! type's address takes the place of the last two, which then lie past the rest: a scale alone, or
//! a stride alone, within [`COMMAND_PUSH_BYTES`]. A function that states no count of control
//! points has the draw's pushed past all of them, but where the state is made for indirect command
//! buffers: the word of a command's scale holds its count. A stage whose fields are too long for the bytes
//! ahead of its functions' window (`lower::push::base`) has its range behind the functions'
//! ([`super::push_offset`]).
//! The pipeline's interface places them as its vertex stage's (`PipelineInterface::push`), and the
//! stage binds nothing.
//!
//! **A command's record**. Where the evaluation stage reads its command's record
//! (`LoweringInputs::indirect_records`, `lower::stage_io::record`), the vertex stage hands the
//! control stage `DrawIndex`, the control stage hands the command (that index past the multi-draw's
//! first, `PushField::IndirectBase`) on at `TessellationStage::COMMAND_LOCATION`
//! and reads the factors' and both indices' addresses from the command's record in place of its
//! push fields, and the word of the command's scale and count: it is pushed the records' address and their layout
//! (`PushField::IndirectRecords`, `PushField::IndirectLayout`), and the instance stride and the
//! encoder's scale as without records. A direct draw's record holds its own addresses and count,
//! and a scale of 1.
//!
//! Noted on the pipeline's evaluation stage ([`Control::notes`]): the output winding's vertex
//! order, measured on four drivers (above) and not on the rest; and, read from Metal's
//! documentation but not observed: whether the fractional partitions'
//! levels take the scaled factor in `float` (Metal's `integer` levels take it unrounded, and a
//! product below `half`'s least subnormal does not cull); a subnormal edge factor and a NaN inside
//! factor under the fractional partitions (under `integer`, Metal's answer is this stage's); and
//! whether the per-instance step's instance index includes the base instance (taken to, as
//! `[[instance_id]]` does). These are A-track readings.

use crate::lower::stage_io::record;
use crate::lower::tessellation::factors;
use crate::lower::tessellation::{element_array, handed_control_points};
use crate::metal::{
    TessellationControlPointIndexType as IndexType, TessellationFactorStepFunction as Step,
    TessellationPartitionMode as Partition, Winding,
};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::graphics::TessellationState;
use crate::pipeline::interface::{
    PatchDomain, PlacedField, PushLoc, PushPlacement, TessellationStage,
};
use crate::pipeline::sym::{PushField, Stage};
use crate::pipeline::IndirectDrawLayout;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConvOp, ExecMode, ExecModel, GlslOp, IoDir, MemAccess, Type, TypedModule,
};

/// Bytes of the control stage's push range.
pub const PUSH_BYTES: u32 = 24;

/// The bytes of the push range of a control stage with one word past the three addresses: the
/// word of the command's scale and count of a state made for indirect command buffers which reads no record, or the
/// draw's count of a function that states no count of control points.
pub const COMMAND_PUSH_BYTES: u32 = 28;

/// The stage's push fields (the module docs), for step function `step`, a scale enabled
/// or not and control-point index type `index_type`: each with its byte offset from the stage's
/// push offset. The factors' address (`u64`) at 0; then, without an index type, where the stage
/// reads them, the instance stride (`u32`, a per-instance step) at 8 and the scale (`float`) at
/// 12, and with one the control-point indices' address (`u64`) at 8 and, of the scale and the
/// stride, those it reads from [`PUSH_BYTES`] on in that order; and the patch indices' address
/// (`u64`) at 16. Of a stage that reads its command's record (`records`), the records'
/// address (`u64`) at 0, their layout (`u32`) at 8, the stride at 12, the scale at 16 and the
/// multi-draw's first command (`u32`) at 20.
pub fn address_fields(
    step: Step,
    scale_enabled: bool,
    index_type: IndexType,
    records: bool,
) -> Vec<(PushField, u32)> {
    if records {
        let mut fields = vec![
            (PushField::IndirectRecords, 0),
            (PushField::IndirectLayout, 8),
        ];
        if per_instance(step) {
            fields.push((PushField::TessellationFactorInstanceStride, 12));
        }
        if scale_enabled {
            fields.push((PushField::TessellationFactorScale, 16));
        }
        fields.push((PushField::IndirectBase, 20));
        return fields;
    }
    let stride = per_instance(step).then_some(PushField::TessellationFactorInstanceStride);
    let scale = scale_enabled.then_some(PushField::TessellationFactorScale);
    let mut fields = vec![(PushField::TessellationFactorAddress, 0)];
    if index_type == IndexType::None {
        fields.extend(stride.map(|stride| (stride, 8)));
        fields.extend(scale.map(|scale| (scale, 12)));
        fields.push((PushField::PatchIndexAddress, 16));
        return fields;
    }
    fields.push((PushField::ControlPointIndexAddress, 8));
    fields.push((PushField::PatchIndexAddress, 16));
    fields.extend((scale.into_iter().chain(stride)).zip((PUSH_BYTES..).step_by(4)));
    fields
}

/// The byte `fields`, each with its byte offset, end at.
fn end(fields: &[(PushField, u32)]) -> u32 {
    (fields.iter())
        .map(|&(field, at)| at + crate::lower::push::shape(field).size())
        .max()
        .unwrap_or(0)
}

/// Whether step function `step` addresses a patch's factors by its instance.
fn per_instance(step: Step) -> bool {
    matches!(step, Step::PerInstance | Step::PerPatchAndPerInstance)
}

/// The size of the vertex stage's `VertexIndex`-carrying output array the control stage reads:
/// `gl_MaxPatchVertices`, the smallest `maxTessellationPatchSize` Vulkan allows.
const INPUT_ARRAY: u32 = 32;

/// What the control stage computes: the patch domain, the descriptor's tessellation state, and
/// where its push fields are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    pub domain: PatchDomain,
    pub partition: Partition,
    pub winding: Winding,
    /// `maxTessellationFactor`.
    pub max_factor: u32,
    pub step: Step,
    /// `tessellationFactorScaleEnabled`: the encoder's scale.
    pub scale_enabled: bool,
    /// Whether the state is made for indirect command buffers, whose patch draws each state a
    /// scale of their own.
    pub commands: bool,
    /// The byte offset of the first push field: 0 until link places the range
    /// ([`super::push_offset`]).
    pub push_offset: u32,
    /// The `N` of the function's `[[patch(_, N)]]` (0 when unstated: the draw's).
    pub control_points: u32,
    /// `tessellationControlPointIndexType`.
    pub index_type: IndexType,
    /// Whether the vertex stage reads `BaseInstance` and the stage hands it on (a profile with
    /// `shaderDrawParameters`).
    pub base_instance: bool,
    /// Whether the stage reads its addresses from its command's record, and hands the command on
    /// (the module docs): the evaluation stage pushes the records' address
    /// (`LoweringInputs::indirect_records`).
    pub records: bool,
}

impl Control {
    /// Edge and inside factors per patch.
    fn counts(&self) -> (usize, usize) {
        match self.domain {
            PatchDomain::Triangle => (3, 1),
            PatchDomain::Quad => (4, 2),
        }
    }

    /// The stage's push fields ([`address_fields`]): the word of a command's scale and count among
    /// them unless the command's record holds it, and the draw's count of control points past the
    /// rest where the function states none and the state is made for no command.
    pub fn fields(&self) -> Vec<(PushField, u32)> {
        let scale = self.scale_enabled || (self.commands && !self.records);
        let mut fields = address_fields(self.step, scale, self.index_type, self.records);
        if self.control_points == 0 && !self.commands {
            fields.push((PushField::PatchControlPoints, end(&fields)));
        }
        fields
    }

    /// Bytes and alignment of the stage's push range: its [`fields`](Self::fields), 8-aligned for
    /// the addresses.
    pub fn push_bytes(&self) -> (u32, u32) {
        (end(&self.fields()), 8)
    }

    /// The stage's push fields as the pipeline interface's placement of a vertex-stage range (the
    /// control stage belongs to Metal's vertex stage).
    pub fn placement(&self) -> PushPlacement {
        PushPlacement {
            stage: Stage::Vertex,
            fields: (self.fields().into_iter())
                .map(|(field, at)| PlacedField {
                    field,
                    loc: PushLoc::Push {
                        offset: self.push_offset + at,
                    },
                    size: crate::lower::push::shape(field).size(),
                })
                .collect(),
            push_range: Some((self.push_offset, self.push_bytes().0)),
            argument_table_size: 0,
            tail_word: None,
        }
    }

    /// The pipeline's `TessellationState`.
    pub fn state(&self) -> TessellationState {
        TessellationState {
            patch_control_points: 1,
            domain: self.domain,
            control_points: self.control_points,
            factor_step_function: self.step,
            push_offset: self.push_offset,
            control_point_index_type: self.index_type,
        }
    }

    /// Bytes of one patch's factors (`tessellationFactorStride`).
    pub fn factor_bytes(domain: PatchDomain) -> u32 {
        factors::factor_bytes(domain)
    }

    /// The readings this control stage takes without a Metal observation on every driver, as
    /// precision notes (the module docs): the winding (measured on four drivers) and the edge
    /// cases always, the scale when it is enabled or a command's, the instance addressing under a per-instance
    /// step function, and a fractional partition's vertex places, the device tessellator's. Link
    /// notes them on the pipeline's evaluation stage ([`super::note_evaluation_stage`]).
    pub fn notes(&self) -> Vec<PrecisionNote> {
        let mut notes = vec![
            PrecisionNote::TessellationWinding,
            PrecisionNote::TessellationFactorEdgeCases,
        ];
        if self.scale_enabled || self.commands {
            notes.push(PrecisionNote::TessellationFactorScale);
        }
        if per_instance(self.step) {
            notes.push(PrecisionNote::TessellationFactorInstance);
        }
        if matches!(
            self.partition,
            Partition::FractionalOdd | Partition::FractionalEven
        ) {
            notes.push(PrecisionNote::TessellationFractionalSpacing);
        }
        notes
    }

    /// The level of a factor `x` within the clamp range: `x`, rounded up to a power of two for
    /// `pow2` (whose range ends are powers of two, so each end is its own level).
    fn level(&self, x: f32) -> f32 {
        match self.partition {
            Partition::Pow2 => (x.ceil() as u32).next_power_of_two() as f32,
            _ => x,
        }
    }

    /// The clamp range of the partition (the module docs, item 3).
    fn range(&self) -> (f32, f32) {
        let max = self.max_factor as f32;
        match self.partition {
            Partition::FractionalOdd => (1.0, max - 1.0),
            Partition::FractionalEven => (2.0, max),
            _ => (1.0, max),
        }
    }
}

/// Where the control stage reads what a draw pushes: the push block, with the member of each of
/// [`address_fields`] at its field's place in `members` (the factors' address at 0, the instance
/// stride at 1, the scale at 2, the patch indices' address at 3, the records' layout at 4 and the
/// control-point indices' at 5, the draw's count of control points at 6; the records' address at 0 in place of the factors', and the
/// multi-draw's first command at 3 in place of the patch indices'); and, once the stage has found it, its command's record with the layout.
#[derive(Clone, Copy, Debug)]
pub struct Sources {
    pub push: GlobalId,
    pub members: [u32; 7],
    pub record: Option<(Value, Value)>,
}

/// The address the stage reads its factors, its patch indices or its control-point indices at:
/// push member `member`, or, of a command's record, the `u64` `past` bytes past its slot words.
fn source_address(
    fb: &mut FunctionBuilder<'_>,
    src: &Sources,
    member: usize,
    past: u32,
) -> BResult<Value> {
    let Some((record, layout)) = src.record else {
        return push_word(fb, src.push, src.members[member]);
    };
    let u32_ = uint(fb)?;
    let pair = fb.module().ty(Type::Vector { elem: u32_, len: 2 })?;
    let words = record::load_past_slots(fb, record, layout, past, pair)?;
    let u64_ = fb.uint_ty(64)?;
    fb.convert(ConvOp::Bitcast, words, u64_)
}

/// Declare the push fields of [`address_fields`] at `c.push_offset`, and the push block.
pub fn declare_sources(mb: &mut ModuleBuilder, c: &Control) -> BResult<Sources> {
    let u32_ = mb.uint_ty(32)?;
    let f32_ = mb.f32_ty()?;
    let u64_ = mb.uint_ty(64)?;
    let mut members = [0; 7];
    for (field, at) in c.fields() {
        let (k, ty) = match field {
            PushField::TessellationFactorInstanceStride => (1, u32_),
            PushField::TessellationFactorScale => (2, f32_),
            PushField::PatchIndexAddress => (3, u64_),
            PushField::ControlPointIndexAddress => (5, u64_),
            PushField::PatchControlPoints => (6, u32_),
            PushField::IndirectLayout => (4, u32_),
            PushField::IndirectBase => (3, u32_),
            _ => (0, u64_),
        };
        members[k] = mb.push_member(field, ty, c.push_offset + at)?.index;
    }
    let push = mb.push_global()?;
    Ok(Sources {
        push,
        members,
        record: None,
    })
}

fn uint(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.uint_ty(32)
}

fn float(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.f32_ty()
}

/// Push member `member` of the block `push`, loaded.
fn push_word(fb: &mut FunctionBuilder<'_>, push: GlobalId, member: u32) -> BResult<Value> {
    let base = fb.module().global_value(push)?;
    let index = fb.u32_value(member)?;
    let ptr = fb.access_chain(base, &[index])?;
    fb.load(ptr, MemAccess::default())
}

/// The word of the command's factor scale and count of control points
/// (`IndirectDrawLayout::patch_word`), a `uint`, of a state made for indirect command buffers: its
/// record's, or the one pushed in the scale's place.
fn patch_word(fb: &mut FunctionBuilder<'_>, src: &Sources) -> BResult<Value> {
    let u32_ = uint(fb)?;
    match src.record {
        Some((record, layout)) => {
            let at = IndirectDrawLayout::FACTOR_SCALE_PAST_SLOTS;
            record::load_past_slots(fb, record, layout, at, u32_)
        }
        None => {
            let word = push_word(fb, src.push, src.members[2])?;
            fb.convert(ConvOp::Bitcast, word, u32_)
        }
    }
}

/// The draw's count of control points, which the function does not state.
fn drawn_points(fb: &mut FunctionBuilder<'_>, c: &Control, src: &Sources) -> BResult<Value> {
    if !c.commands {
        return push_word(fb, src.push, src.members[6]);
    }
    let word = patch_word(fb, src)?;
    let points = fb.u32_value(IndirectDrawLayout::PATCH_POINTS)?;
    fb.binary(BinOp::BitwiseAnd, word, points)
}

/// The device address `base + size · index` (`base` a `u64`, `index` a `uint`), in `u64`.
fn scaled_address(
    fb: &mut FunctionBuilder<'_>,
    base: Value,
    index: Value,
    size: u64,
) -> BResult<Value> {
    let u64_ = fb.uint_ty(64)?;
    let wide = fb.convert(ConvOp::UConvert, index, u64_)?;
    let size = fb.u64_value(size)?;
    let offset = fb.binary(BinOp::IMul, wide, size)?;
    fb.binary(BinOp::IAdd, base, offset)
}

/// The word at device address `at` (a `u64`, a multiple of 4), loaded through a read-only
/// `PhysicalStorageBuffer` pointer, unchecked, as the factors are.
fn address_word(fb: &mut FunctionBuilder<'_>, at: Value) -> BResult<Value> {
    let u32_ = uint(fb)?;
    let ptr = fb.device_place_read_only(at, u32_)?;
    fb.load(
        ptr,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

/// The `float` value of a finite positive `half` `h` (bits in `[0x0001, 0x7bff]`, a `uint`),
/// exactly: its significand (the implicit bit set for a normal one) converted and scaled by
/// `2^(max(e, 1) - 25)` as `Ldexp` by `max(e, 1)` and a multiply by `2^-25`, both exact since the
/// value is a normal `float`. Any `h` below `0x8000` decodes to a finite `float` (at most
/// `2047 · 2^6`), so no operation here can produce a NaN or an infinity.
fn half_value(fb: &mut FunctionBuilder<'_>, h: Value) -> BResult<Value> {
    let f32_ = float(fb)?;
    let ten = fb.u32_value(10)?;
    let exp = fb.binary(BinOp::ShiftRightLogical, h, ten)?;
    let mask = fb.u32_value(0x3ff)?;
    let mant = fb.binary(BinOp::BitwiseAnd, h, mask)?;
    let zero = fb.u32_value(0)?;
    let subnormal = fb.binary(BinOp::IEqual, exp, zero)?;
    let implicit = fb.u32_value(0x400)?;
    let normal = fb.binary(BinOp::BitwiseOr, mant, implicit)?;
    let significand = fb.select(subnormal, mant, normal)?;
    let one = fb.u32_value(1)?;
    let exp = fb.select(subnormal, one, exp)?;
    let m = fb.convert(ConvOp::ConvertUToF, significand, f32_)?;
    let scaled = fb.glsl(GlslOp::Ldexp, &[m, exp])?;
    let ulp = fb.f32_value(f32::from_bits(0x3300_0000))?; // 2^-25
    fb.binary(BinOp::FMul, scaled, ulp)
}

/// `x` (finite) clamped to `[lo, hi]`: each bound by an ordered comparison and a select.
fn clamp(fb: &mut FunctionBuilder<'_>, x: Value, lo: f32, hi: f32) -> BResult<Value> {
    let lo = fb.f32_value(lo)?;
    let above = fb.binary(BinOp::FOrdGreaterThanEqual, x, lo)?;
    let x = fb.select(above, x, lo)?;
    let hi = fb.f32_value(hi)?;
    let below = fb.binary(BinOp::FOrdLessThanEqual, x, hi)?;
    fb.select(below, x, hi)
}

/// Whether the `half` bits `h` (a `uint` below `2^16`) are in `[first, last]`, decided on the
/// bits: `h - first <= last - first` without sign.
fn bits_in(fb: &mut FunctionBuilder<'_>, h: Value, first: u32, last: u32) -> BResult<Value> {
    let first_ = fb.u32_value(first)?;
    let from = fb.binary(BinOp::ISub, h, first_)?;
    let span = fb.u32_value(last - first)?;
    fb.binary(BinOp::ULessThanEqual, from, span)
}

/// `x` (in `[1, 64]`) rounded up to the next power of two: `1 << (msb(⌈x⌉ - 1) + 1)`, where the
/// most significant bit of 0 is -1 (`FindUMsb`), so 1 stays 1.
fn pow2(fb: &mut FunctionBuilder<'_>, x: Value) -> BResult<Value> {
    let u32_ = uint(fb)?;
    let f32_ = float(fb)?;
    let up = fb.glsl(GlslOp::Ceil, &[x])?;
    let n = fb.convert(ConvOp::ConvertFToU, up, u32_)?;
    let one = fb.u32_value(1)?;
    let below = fb.binary(BinOp::ISub, n, one)?;
    let msb = fb.glsl(GlslOp::FindUMsb, &[below])?;
    let shift = fb.binary(BinOp::IAdd, msb, one)?;
    let p = fb.binary(BinOp::ShiftLeftLogical, one, shift)?;
    fb.convert(ConvOp::ConvertUToF, p, f32_)
}

/// Metal's patch index of the patch at `position` (a `uint`, the draw's `patchStart` plus the
/// patch's index in the draw): the word at the pushed `PatchIndexAddress` plus `4 · position`,
/// read only where that address is not 0, and `position` where it is (the module docs).
pub fn patch_index(fb: &mut FunctionBuilder<'_>, src: &Sources, position: Value) -> BResult<Value> {
    let base = source_address(fb, src, 3, 8)?;
    let zero = fb.u64_value(0)?;
    let bound = fb.binary(BinOp::INotEqual, base, zero)?;
    let read: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let at = scaled_address(fb, base, position, 4)?;
        Ok(ArmEnd::FallThrough(vec![address_word(fb, at)?]))
    });
    let keep: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![position])));
    let merged = fb.if_(&mut (), bound, read, Some(keep))?;
    Ok(merged.0[0])
}

/// The elements of the control points of the patch whose index is `patch`
/// (the module docs): control point `k`'s is `patch · N + k` (wrapping `u32`), or, with a
/// control-point index type, the index at the pushed `ControlPointIndexAddress` plus `e · size`,
/// unchecked: a `ushort` from the word that holds it. `N` is `c.control_points`, or the draw's count
/// `drawn` where the function states none: then 32 elements, those past `N` its last one's.
pub fn elements(
    fb: &mut FunctionBuilder<'_>,
    c: &Control,
    src: &Sources,
    patch: Value,
    drawn: Option<Value>,
) -> BResult<Vec<Value>> {
    let n = match drawn {
        Some(n) => n,
        None => fb.u32_value(c.control_points)?,
    };
    let first = fb.binary(BinOp::IMul, patch, n)?;
    let last = match drawn {
        Some(n) => {
            let one = fb.u32_value(1)?;
            Some(fb.binary(BinOp::ISub, n, one)?)
        }
        None => None,
    };
    let count = handed_control_points(c.control_points);
    let element = |fb: &mut FunctionBuilder<'_>, k: u32| {
        let k = fb.u32_value(k)?;
        let k = match last {
            Some(last) => fb.glsl(GlslOp::UMin, &[k, last])?,
            None => k,
        };
        fb.binary(BinOp::IAdd, first, k)
    };
    if c.index_type != IndexType::None {
        let base = source_address(fb, src, 5, 16)?;
        let size = match c.index_type {
            IndexType::UInt16 => 2,
            _ => 4,
        };
        let mut out = Vec::with_capacity(count as usize);
        for k in 0..count {
            let e = element(fb, k)?;
            let at = scaled_address(fb, base, e, size)?;
            if size == 4 {
                out.push(address_word(fb, at)?);
                continue;
            }
            // The `ushort` in the word's low half at a multiple of 4, its high half otherwise.
            let aligned = fb.u64_value(!3)?;
            let word_at = fb.binary(BinOp::BitwiseAnd, at, aligned)?;
            let w = address_word(fb, word_at)?;
            let u32_ = uint(fb)?;
            let low = fb.convert(ConvOp::UConvert, at, u32_)?;
            let two = fb.u32_value(2)?;
            let half = fb.binary(BinOp::BitwiseAnd, low, two)?;
            let three = fb.u32_value(3)?;
            let shift = fb.binary(BinOp::ShiftLeftLogical, half, three)?;
            let w = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
            let mask = fb.u32_value(0xffff)?;
            out.push(fb.binary(BinOp::BitwiseAnd, w, mask)?);
        }
        return Ok(out);
    }
    (0..count).map(|k| element(fb, k)).collect()
}

/// The tessellation levels of the patch at `position` (the draw's `patchStart` plus the patch's
/// index in the draw, `uint`) of instance `instance` (Metal's index): the outer levels (edge
/// factors) and inner levels (inside factors) of `c.domain`, computed from the factors at `src`
/// as the module docs state.
pub fn levels(
    fb: &mut FunctionBuilder<'_>,
    c: &Control,
    src: &Sources,
    position: Value,
    instance: Value,
) -> BResult<(Vec<Value>, Vec<Value>)> {
    let (edges, insides) = c.counts();
    let address = factor_address(fb, c, src, position, instance)?;
    let halves = address_halves(fb, address, edges + insides)?;
    // Each factor is classified on its bits (the module docs).
    // 1. An edge factor that is not above zero (negative, zero, or NaN: bits outside
    //    `[0x0001, 0x7c00]`) culls the patch.
    let mut culled = None;
    for &h in halves.iter().take(edges) {
        let one = fb.u32_value(1)?;
        let from = fb.binary(BinOp::ISub, h, one)?;
        let span = fb.u32_value(0x7c00 - 1)?;
        let not_above = fb.binary(BinOp::UGreaterThan, from, span)?;
        culled = Some(match culled {
            None => not_above,
            Some(c) => fb.binary(BinOp::LogicalOr, c, not_above)?,
        });
    }
    let scale = match (c.commands, c.scale_enabled) {
        (true, _) => {
            let word = patch_word(fb, src)?;
            let bits = fb.u32_value(!IndirectDrawLayout::PATCH_POINTS)?;
            let bits = fb.binary(BinOp::BitwiseAnd, word, bits)?;
            let ty = float(fb)?;
            Some(fb.convert(ConvOp::Bitcast, bits, ty)?)
        }
        (false, true) => Some(push_word(fb, src.push, src.members[2])?),
        (false, false) => None,
    };
    let (lo, hi) = c.range();
    let low = fb.f32_value(c.level(lo))?;
    let high = fb.f32_value(c.level(hi))?;
    let one_bits = fb.u32_value(0x3c00)?;
    let infinity = fb.u32_value(0x7c00)?;
    let mut out = Vec::with_capacity(edges + insides);
    for h in halves.into_iter().take(edges + insides) {
        let finite = bits_in(fb, h, 0x0001, 0x7bff)?;
        let infinite = fb.binary(BinOp::IEqual, h, infinity)?;
        // Only a finite positive factor becomes a `float`; any other decodes as 1.0, unused.
        let h = fb.select(finite, h, one_bits)?;
        let f = half_value(fb, h)?;
        // 2. The scale (a `half`, so the product is exact in `float`).
        let f = match scale {
            Some(s) => fb.binary(BinOp::FMul, f, s)?,
            None => f,
        };
        // 3. The partition's range; 4. `pow2`'s rounding, and a scaled `integer` level's.
        let f = clamp(fb, f, lo, hi)?;
        let f = match c.partition {
            Partition::Pow2 => pow2(fb, f)?,
            Partition::Integer if scale.is_some() => fb.glsl(GlslOp::Ceil, &[f])?,
            _ => f,
        };
        // A NaN, zero, or negative factor takes the range's lower end, `+∞` its upper end.
        let other = fb.select(infinite, high, low)?;
        out.push(fb.select(finite, f, other)?);
    }
    let inner = out.split_off(edges);
    let zero = fb.f32_value(0.0)?;
    let outer = match culled {
        Some(culled) => {
            let mut outer = Vec::with_capacity(edges);
            for f in out {
                outer.push(fb.select(culled, zero, f)?);
            }
            outer
        }
        None => out,
    };
    Ok((outer, inner))
}

/// The address of the factors of the patch at `position` of instance `instance`:
/// the pushed address plus `position · size` (per-patch steps) and `instance · instanceStride`
/// (per-instance ones), the two terms summed as Metal's offset is, in `u32`.
fn factor_address(
    fb: &mut FunctionBuilder<'_>,
    c: &Control,
    src: &Sources,
    position: Value,
    instance: Value,
) -> BResult<Value> {
    let base = source_address(fb, src, 0, 0)?;
    let mut offset = None;
    if matches!(c.step, Step::PerPatch | Step::PerPatchAndPerInstance) {
        let size = fb.u32_value(Control::factor_bytes(c.domain))?;
        offset = Some(fb.binary(BinOp::IMul, position, size)?);
    }
    if per_instance(c.step) {
        let stride = push_word(fb, src.push, src.members[1])?;
        let at = fb.binary(BinOp::IMul, instance, stride)?;
        offset = Some(match offset {
            Some(o) => fb.binary(BinOp::IAdd, o, at)?,
            None => at,
        });
    }
    let Some(offset) = offset else {
        return Ok(base);
    };
    let u64_ = fb.uint_ty(64)?;
    let wide = fb.convert(ConvOp::UConvert, offset, u64_)?;
    fb.binary(BinOp::IAdd, base, wide)
}

/// The `count` factors' `half` bits (each a `uint`) at the even device address `address` (a
/// `u64`): the words from the one that holds
/// the address to the one that holds the last factor's byte, each loaded through a read-only
/// `PhysicalStorageBuffer` pointer, unpacked low half first, from that word's high half where the
/// address is 2 past a multiple of 4.
fn address_halves(
    fb: &mut FunctionBuilder<'_>,
    address: Value,
    count: usize,
) -> BResult<Vec<Value>> {
    let u32_ = uint(fb)?;
    let aligned = fb.u64_value(!3)?;
    let first = fb.binary(BinOp::BitwiseAnd, address, aligned)?;
    let low = fb.convert(ConvOp::UConvert, address, u32_)?;
    let two = fb.u32_value(2)?;
    let high = fb.binary(BinOp::BitwiseAnd, low, two)?;
    let zero = fb.u32_value(0)?;
    let shifted = fb.binary(BinOp::INotEqual, high, zero)?;
    let mask = fb.u32_value(0xffff)?;
    let sixteen = fb.u32_value(16)?;
    let words = (count + 1).div_ceil(2);
    let mut unpacked = Vec::with_capacity(count + 2);
    for k in 0..words {
        let at = match k {
            0 => first,
            _ => {
                let offset = fb.u64_value(4 * k as u64)?;
                let at = fb.binary(BinOp::IAdd, first, offset)?;
                // The word past the factors' last is read only where they start 2 past a
                // multiple of 4; elsewhere the first word is read again, so every word read
                // holds a factor's byte.
                match count % 2 == 0 && k == words - 1 {
                    true => fb.select(shifted, at, first)?,
                    false => at,
                }
            }
        };
        let ptr = fb.device_place_read_only(at, u32_)?;
        let w = fb.load(
            ptr,
            MemAccess {
                aligned: Some(4),
                ..MemAccess::default()
            },
        )?;
        unpacked.push(fb.binary(BinOp::BitwiseAnd, w, mask)?);
        unpacked.push(fb.binary(BinOp::ShiftRightLogical, w, sixteen)?);
    }
    let mut halves = Vec::with_capacity(count);
    for (&low, &high) in unpacked.iter().zip(unpacked.iter().skip(1)).take(count) {
        halves.push(fb.select(shifted, high, low)?);
    }
    Ok(halves)
}

/// The execution modes of the control stage: domain, spacing, vertex order, one output vertex.
fn modes(c: &Control) -> Vec<ExecMode> {
    vec![
        match c.domain {
            PatchDomain::Triangle => ExecMode::Triangles,
            PatchDomain::Quad => ExecMode::Quads,
        },
        match c.partition {
            Partition::FractionalOdd => ExecMode::SpacingFractionalOdd,
            Partition::FractionalEven => ExecMode::SpacingFractionalEven,
            _ => ExecMode::SpacingEqual,
        },
        match c.winding {
            Winding::CounterClockwise => ExecMode::VertexOrderCw,
            _ => ExecMode::VertexOrderCcw,
        },
        ExecMode::OutputVertices { n: 1 },
    ]
}

/// A `float[n]` array type.
fn float_array(mb: &mut ModuleBuilder, n: u32) -> BResult<TypeId> {
    let f32_ = mb.f32_ty()?;
    let u32_ = mb.uint_ty(32)?;
    let len = mb.scalar_const(u32_, u64::from(n))?;
    mb.ty(Type::Array {
        elem: f32_,
        len,
        stride: None,
    })
}

/// The synthesized vertex stage of `c`: `VertexIndex` (the patch's position), `InstanceIndex`
/// and, where `c` carries them, `BaseInstance` and `DrawIndex` to the fixed locations the control stage reads (the
/// module docs).
pub fn vertex_module(c: &Control) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let u32_ = mb.uint_ty(32)?;
    let void = mb.ty(Type::Void)?;
    let pairs = [
        (
            crate::spv::BuiltIn::VertexIndex,
            TessellationStage::PATCH_INDEX_LOCATION,
        ),
        (
            crate::spv::BuiltIn::InstanceIndex,
            TessellationStage::INSTANCE_LOCATION,
        ),
        (
            crate::spv::BuiltIn::BaseInstance,
            TessellationStage::BASE_INSTANCE_LOCATION,
        ),
        (
            crate::spv::BuiltIn::DrawIndex,
            TessellationStage::COMMAND_LOCATION,
        ),
    ];
    let carried = [true, true, c.base_instance, c.records];
    let mut io = Vec::with_capacity(pairs.len());
    for ((builtin, location), _) in (pairs.into_iter().zip(carried)).filter(|&(_, carried)| carried)
    {
        let from = mb.builtin(builtin, IoDir::Input, u32_)?;
        let to = mb.fixed_io(location, IoDir::Output, u32_, false)?;
        io.push((from, to));
    }
    let mut fb = mb.function(void)?;
    for (from, to) in io {
        let src = fb.module().global_value(from)?;
        let v = fb.load(src, MemAccess::default())?;
        let dst = fb.module().global_value(to)?;
        fb.store(dst, v, MemAccess::default())?;
    }
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Vertex, f, Vec::new())?;
    mb.finalize()
}

/// The synthesized tessellation control stage of `c` (the module docs).
pub fn control_module(c: &Control) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let mut src = declare_sources(&mut mb, c)?;
    let u32_ = mb.uint_ty(32)?;
    let void = mb.ty(Type::Void)?;
    let len = mb.scalar_const(u32_, u64::from(INPUT_ARRAY))?;
    let per_vertex = mb.ty(Type::Array {
        elem: u32_,
        len,
        stride: None,
    })?;
    let mut io = |location: u32| -> BResult<(GlobalId, GlobalId)> {
        let from = mb.fixed_io(location, IoDir::Input, per_vertex, false)?;
        let to = mb.fixed_io(location, IoDir::Output, u32_, true)?;
        Ok((from, to))
    };
    let patch_io = io(TessellationStage::PATCH_INDEX_LOCATION)?;
    let instance_io = io(TessellationStage::INSTANCE_LOCATION)?;
    let base_io = match c.base_instance {
        true => Some(io(TessellationStage::BASE_INSTANCE_LOCATION)?),
        false => None,
    };
    let command_io = match c.records {
        true => Some(io(TessellationStage::COMMAND_LOCATION)?),
        false => None,
    };
    let position_out = mb.fixed_io(
        TessellationStage::PATCH_POSITION_LOCATION,
        IoDir::Output,
        u32_,
        true,
    )?;
    let ty = element_array(&mut mb, c.control_points)?;
    let at = TessellationStage::CONTROL_POINT_LOCATION;
    let elements_out = mb.fixed_io(at, IoDir::Output, ty, true)?;
    let count_out = match c.control_points {
        0 => {
            let at = TessellationStage::CONTROL_POINT_COUNT_LOCATION;
            Some(mb.fixed_io(at, IoDir::Output, u32_, true)?)
        }
        _ => None,
    };
    let outer_ty = float_array(&mut mb, 4)?;
    let inner_ty = float_array(&mut mb, 2)?;
    let outer = mb.builtin(crate::spv::BuiltIn::TessLevelOuter, IoDir::Output, outer_ty)?;
    let inner = mb.builtin(crate::spv::BuiltIn::TessLevelInner, IoDir::Output, inner_ty)?;
    let mut fb = mb.function(void)?;
    // Control point 0 of the patch's input is the patch: its position, instance index and base
    // instance.
    let mut read = |from: GlobalId| -> BResult<Value> {
        let base = fb.module().global_value(from)?;
        let zero = fb.u32_value(0)?;
        let ptr = fb.access_chain(base, &[zero])?;
        fb.load(ptr, MemAccess::default())
    };
    let position = read(patch_io.0)?;
    let instance = read(instance_io.0)?;
    let base = match base_io {
        Some((from, to)) => Some((to, read(from)?)),
        None => None,
    };
    let command = match command_io {
        Some((from, to)) => Some((to, read(from)?)),
        None => None,
    };
    let command = match command {
        Some((to, draw)) => {
            let first = push_word(&mut fb, src.push, src.members[3])?;
            Some((to, fb.binary(BinOp::IAdd, draw, first)?))
        }
        None => None,
    };
    if let Some((_, command)) = command {
        let records = push_word(&mut fb, src.push, src.members[0])?;
        let layout = push_word(&mut fb, src.push, src.members[4])?;
        let record = record::record_address(&mut fb, records, layout, command)?;
        src.record = Some((record, layout));
    }
    let patch = patch_index(&mut fb, &src, position)?;
    let count = match count_out {
        Some(to) => Some((to, drawn_points(&mut fb, c, &src)?)),
        None => None,
    };
    let carried = [
        (patch_io.1, patch),
        (instance_io.1, instance),
        (position_out, position),
    ];
    for (to, v) in carried.into_iter().chain(base).chain(command).chain(count) {
        let dst = fb.module().global_value(to)?;
        fb.store(dst, v, MemAccess::default())?;
    }
    // Control point `k`'s element in component `k % 4` of element `k / 4`.
    let base = fb.module().global_value(elements_out)?;
    let drawn = count.map(|(_, n)| n);
    for (k, v) in (elements(&mut fb, c, &src, patch, drawn)?.into_iter()).enumerate() {
        let quad = fb.u32_value(k as u32 / 4)?;
        let lane = fb.u32_value(k as u32 % 4)?;
        let ptr = fb.access_chain(base, &[quad, lane])?;
        fb.store(ptr, v, MemAccess::default())?;
    }
    let (outer_levels, inner_levels) = levels(&mut fb, c, &src, position, instance)?;
    for (array, values) in [(outer, outer_levels), (inner, inner_levels)] {
        let base = fb.module().global_value(array)?;
        for (k, v) in values.into_iter().enumerate() {
            let index = fb.u32_value(k as u32)?;
            let ptr = fb.access_chain(base, &[index])?;
            fb.store(ptr, v, MemAccess::default())?;
        }
    }
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::TessellationControl, f, modes(c))?;
    mb.finalize()
}

#[cfg(test)]
mod tests;
