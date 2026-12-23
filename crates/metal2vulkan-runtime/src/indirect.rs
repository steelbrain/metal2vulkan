//! Metal's indirect command buffers of plain, indexed, patch or indexed patch draws
//! (`MTLIndirectCommandBuffer`), on `VK_EXT_device_generated_commands` ([`crate::dgc`]) where the
//! device offers it, and as multi-draws over the same records where it does not ([`Form`]).
//!
//! A buffer is its records, in a Private block the runtime takes or one the consumer names
//! ([`Device::new_indirect_command_buffer_in`]), laid out as `metal2vulkan`'s
//! [`IndirectDrawLayout`] names: a header, then one command a stride. A kernel's encoding writes
//! them through the buffer's `gpuResourceID`, the header's device address, which the consumer's
//! argument encoder writes into the `command_buffer` member; an execution
//! ([`RenderCommandEncoder::execute_commands_in_buffer`](crate::RenderCommandEncoder::execute_commands_in_buffer))
//! reads them, one `VkIndirectCommandsLayoutEXT` sequence a command, through a layout of the kind
//! of draw it runs ([`CommandDraw`]). Every kind takes the same records, each draw's arguments at
//! its kind's place, so a buffer may hold several kinds ([`CommandDraws`]): an execution with a
//! post-tessellation state runs the state's patch kind, one execution a part; one with any other
//! state runs plain and indexed draws, and where the buffer holds both, each command through each
//! kind's layout in command order, two executions a command, of which only the command's own kind
//! draws.
//!
//! On a device without the extension each part of an execution is one `vkCmdDrawIndirect`, or
//! `vkCmdDrawIndirectCount` over a range the GPU reads, of the commands' draws where they lie in
//! the records, of any kind at its own place, a part the most commands the device's
//! `maxDrawIndirectCount` takes ([`RecordDraws`]). A multi-draw changes no push constant and no
//! index buffer between its draws, so the state's functions, lowered under
//! `VariantKey::indirect_records`, read their command's buffers from its record, and an indexed
//! command's indices from the buffer its record names. A direct draw with such a state reads a
//! record of zeros, or for patches one that holds its own addresses ([`direct_record`]).
//!
//! A new buffer's commands, and the commands a reset names
//! ([`BlitCommandEncoder::reset_commands_in_buffer`](crate::BlitCommandEncoder::reset_commands_in_buffer)),
//! are copied from the device's template of reset commands of the buffer's layout: up to
//! [`TEMPLATE_BYTES`] of commands each drawing nothing, copied in regions over the range, Metal's
//! own write of it. The device keeps at most [`TEMPLATES`] templates, the least recently used
//! forgotten first; a command buffer or upload that copies from one keeps it until it retires.
//!
//! A slot no encoding bound, a nil buffer's and the index token of a command that reads no index
//! name one Private block of 64 KiB of zeros a device ([`Indirect::zeros`]), made with its first
//! template. It is a block of the pool, so a later device can take it again at its address
//! ([`Device::replay_indirect_command_zeros`]), as it can the block a buffer's records lie in:
//! the bytes of the records, which hold device addresses alone, are then the same buffer's.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use metal2vulkan::metal::{IndexType, TessellationControlPointIndexType};
use metal2vulkan::pipeline::{ExecutionCounts, IndirectDrawLayout};

use crate::blit::{buffer_to_buffer, BufferChunks, Span};
use crate::buffer::heap_buffer_size_and_align;
use crate::command::Building;
use crate::command_states::CommandStates;
use crate::counters::{Gauge, Metric, Site};
use crate::device::{lock, Core};
use crate::dgc::{self, Dgc};
use crate::encoded::Encoded;
use crate::error::{Error, Gap, IndirectCommandsKind, Refusal, ZerosRefused};
use crate::fault::RangeKind;
use crate::floor::IndirectCommandLimits;
use crate::kernel_map::Lru;
use crate::memory::{self, Block, BlockCaptureInfo, BlockId};
use crate::pipeline::{address_word, FieldValue, PUSH_STAGES};
use crate::record::{self, Reach};
use crate::render::{DrawPlace, Draws, RenderCompiled, VERTEX};
use crate::ring::Placed;
use crate::submit::Held;
use crate::{Device, MemoryClass, SizeAndAlign};

/// Where the count kernel (`metal2vulkan::pipeline::OwnKernel::ExecutionCounts`) wrote the counts
/// of an execution's parts: in parameter blocks one after another in the command buffer's ring,
/// each of [`block`](Self::block) parts but the last, each with a dispatch of its own.
#[derive(Clone, Copy)]
pub(crate) struct PartCounts {
    /// The first block.
    blocks: Placed,
    /// The parts of a block.
    each: u32,
    /// The part these counts begin at.
    first: u32,
}

impl PartCounts {
    /// The counts that the kernel writes from `blocks` on, of `each` parts a block.
    pub(crate) fn new(blocks: Placed, each: u32) -> PartCounts {
        PartCounts {
            blocks,
            each,
            first: 0,
        }
    }

    /// The most parts of a block on a device whose `maxComputeWorkGroupCount` is `groups`, a
    /// workgroup a part: an odd number, so that the next block starts at a multiple of 8, as the
    /// kernel reads it.
    pub(crate) const fn block(groups: u32) -> u32 {
        const _: () = assert!(ExecutionCounts::COUNTS_AT % 8 == 4);
        (groups - 1) | 1
    }

    /// The device address of the block that holds part `part`.
    pub(crate) fn block_of(&self, part: u32) -> u64 {
        let bytes = u64::from(ExecutionCounts::COUNTS_AT) + 4 * u64::from(self.each);
        self.blocks.address + u64::from((self.first + part) / self.each) * bytes
    }

    /// Where part `part`'s count lies.
    pub(crate) fn of(&self, part: u32) -> Placed {
        let at = self.block_of(part) - self.blocks.address;
        let within = 4 * u64::from((self.first + part) % self.each);
        (self.blocks).past(at + u64::from(ExecutionCounts::COUNTS_AT) + within)
    }

    /// The counts from part `part` on.
    pub(crate) fn past(&self, part: u32) -> PartCounts {
        PartCounts {
            first: self.first + part,
            ..*self
        }
    }
}

/// The most templates of reset commands a device keeps, one per record layout.
pub(crate) const TEMPLATES: usize = 16;
/// The most bytes of one template: `vkCmdUpdateBuffer`'s most.
pub(crate) const TEMPLATE_BYTES: u32 = 65536;
/// The bytes of the device's zeros ([`Indirect::zeros`]): what a read through a nil buffer's
/// address reads as zero (`IndirectDrawLayout::NIL_AT`).
pub(crate) const ZEROS: u64 = 64 << 10;
/// The most command layouts (`VkIndirectCommandsLayoutEXT`) a device keeps, one per shape of
/// tokens ([`Tokens`]).
pub(crate) const LAYOUTS: usize = 64;
/// The most execution shapes (a content's pipeline, a record layout and a command count)
/// whose layout and preprocess requirements a device keeps ([`Shape`]).
pub(crate) const SHAPES: usize = 256;
/// The most preprocess bytes one `vkCmdExecuteGeneratedCommandsEXT` takes, as
/// `vkGetGeneratedCommandsMemoryRequirementsEXT` answers for its commands: an execution of more is
/// one of each part of the most commands that stay at or under it ([`Shape::part`]), in order, the
/// last the rest, each its own preprocess in the execution's region, its sequences counted from the
/// part's first command (`PushField::IndirectBase`). Half of about 4 MiB, past which a driver was
/// measured to draw nothing of an execution or to lose the device (README). One rule on every
/// device; the bytes a command are the device's own answer.
pub(crate) const PART_BYTES: u64 = 2 << 20;
/// The most bytes of preprocess regions no execution holds that a device keeps for the next ones:
/// the regions of one frame of Apple's published rendering sample's 45,024 commands, which a
/// completed frame gives back for a later one to take (in a steady run only one frame's regions
/// are idle; those of the frames in flight are in use): its 11 executions' parts hold the commands'
/// own preprocess bytes (about 27 MB at the 592 bytes a command of 17 tokens measured on one
/// device) and at most one part of [`PART_BYTES`] more an execution (22 MB), with room for the
/// regions' rounding. A region made within a second of one freed past it is counted
/// ([`Metrics::preprocess_regions_remade`](crate::Metrics::preprocess_regions_remade)), and every
/// idle region goes once the runtime's idle age and idle events have passed since it became idle
/// ([`memory::idle_due`]), or once the device is quiet ([`memory::QUIET_NANOS`]): at rest the pool
/// holds nothing.
pub(crate) const IDLE_BYTES: u64 = 64 << 20;
/// The granule a preprocess region's bytes are rounded up to.
const REGION_GRANULE: u64 = 64 << 10;
/// The bounds of a buffer slot a command holds, which an execution pushes for it: its offset
/// before the address (2^31 - 1) and its length (`u32::MAX`), the widest a checked access passes,
/// and not the all-ones pair of a slot bound to nothing. An access through the slot reads and
/// writes at the address the command holds plus its offset, unchecked, as one through a pointer
/// loaded from memory does.
pub(crate) const UNCHECKED_BOUNDS: [u8; 8] = {
    let (before, len) = (0x7fff_ffff_u32.to_le_bytes(), u32::MAX.to_le_bytes());
    [
        before[0], before[1], before[2], before[3], len[0], len[1], len[2], len[3],
    ]
};

/// `MTLIndirectCommandType`: the kinds of command a buffer holds, Metal's bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IndirectCommandType(u64);

impl IndirectCommandType {
    /// `MTLIndirectCommandTypeDraw`.
    pub const DRAW: IndirectCommandType = IndirectCommandType(1 << 0);
    /// `MTLIndirectCommandTypeDrawIndexed`.
    pub const DRAW_INDEXED: IndirectCommandType = IndirectCommandType(1 << 1);
    /// `MTLIndirectCommandTypeDrawPatches`.
    pub const DRAW_PATCHES: IndirectCommandType = IndirectCommandType(1 << 2);
    /// `MTLIndirectCommandTypeDrawIndexedPatches`.
    pub const DRAW_INDEXED_PATCHES: IndirectCommandType = IndirectCommandType(1 << 3);
    /// `MTLIndirectCommandTypeConcurrentDispatch`.
    pub const CONCURRENT_DISPATCH: IndirectCommandType = IndirectCommandType(1 << 5);
    /// `MTLIndirectCommandTypeConcurrentDispatchThreads`.
    pub const CONCURRENT_DISPATCH_THREADS: IndirectCommandType = IndirectCommandType(1 << 6);
    /// `MTLIndirectCommandTypeDrawMeshThreadgroups`.
    pub const DRAW_MESH_THREADGROUPS: IndirectCommandType = IndirectCommandType(1 << 7);
    /// `MTLIndirectCommandTypeDrawMeshThreads`.
    pub const DRAW_MESH_THREADS: IndirectCommandType = IndirectCommandType(1 << 8);

    /// The type of Metal's bits `bits`.
    pub const fn from_bits(bits: u64) -> IndirectCommandType {
        IndirectCommandType(bits)
    }

    /// Metal's bits.
    pub const fn bits(self) -> u64 {
        self.0
    }
}

impl std::ops::BitOr for IndirectCommandType {
    type Output = IndirectCommandType;

    fn bitor(self, other: IndirectCommandType) -> IndirectCommandType {
        IndirectCommandType(self.0 | other.0)
    }
}

/// `MTLIndirectCommandBufferDescriptor`, of the properties the runtime reads. Built: commands of
/// any of [`IndirectCommandType::DRAW`], [`IndirectCommandType::DRAW_INDEXED`],
/// [`IndirectCommandType::DRAW_PATCHES`] and [`IndirectCommandType::DRAW_INDEXED_PATCHES`], one or
/// several, that inherit the executing encoder's pipeline state or set their own, and its buffers
/// or bind their own; every other answer is [`Gap::IndirectCommandBuffers`] at
/// [`Device::new_indirect_command_buffer`]. The other render states the commands draw with are the
/// executing encoder's, whatever Metal's `inherit*` properties say, as an M4's commands draw with
/// them.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndirectCommandBufferDescriptor {
    /// `commandTypes`.
    pub command_types: IndirectCommandType,
    /// `inheritPipelineState`: commands draw with the executing encoder's pipeline state, where
    /// true, else each with the one the CPU set on it
    /// ([`IndirectRenderCommand::set_render_pipeline_state`](crate::IndirectRenderCommand::set_render_pipeline_state)).
    /// Metal's default is false.
    pub inherit_pipeline_state: bool,
    /// `inheritBuffers`: commands draw with the executing encoder's buffers, and not with those an
    /// encoding bound, which the commands still hold as the bind counts say.
    pub inherit_buffers: bool,
    /// `maxVertexBufferBindCount`: the vertex buffer slots below which a command binds buffers,
    /// at most 31.
    pub max_vertex_buffer_bind_count: u32,
    /// `maxFragmentBufferBindCount`, as `max_vertex_buffer_bind_count`.
    pub max_fragment_buffer_bind_count: u32,
    /// `maxKernelBufferBindCount`: read by no render command.
    pub max_kernel_buffer_bind_count: u32,
    /// `supportDynamicAttributeStride`: whether a command may bind a vertex buffer with a stride
    /// ([`IndirectRenderCommand::set_vertex_buffer_with_attribute_stride`](crate::IndirectRenderCommand::set_vertex_buffer_with_attribute_stride)).
    pub support_dynamic_attribute_stride: bool,
}

impl IndirectCommandBufferDescriptor {
    /// A descriptor with Metal's defaults.
    pub fn new() -> IndirectCommandBufferDescriptor {
        IndirectCommandBufferDescriptor::default()
    }
}

/// `MTLIndirectCommandBuffer`: a buffer of plain, indexed, patch or indexed patch draw commands,
/// the handle of its records. Clones are the same buffer. Its records live while a handle, or a command buffer that
/// uses it, holds them.
#[derive(Clone)]
pub struct IndirectCommandBuffer {
    inner: Arc<IcbInner>,
}

struct IcbInner {
    core: Arc<Core>,
    records: Arc<Block>,
    /// The records' first byte in `records`.
    offset: u64,
    /// The device's zeros, which a nil buffer's address names.
    nil: u64,
    commands: Commands,
    draws: CommandDraws,
    capacity: u32,
    /// What the CPU set of the commands that their records do not hold (`crate::command_states`).
    states: CommandStates,
    /// `supportDynamicAttributeStride`.
    strides: bool,
}

/// How an execution reads a buffer's commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Commands {
    /// Their records' layout.
    pub(crate) layout: IndirectDrawLayout,
    /// `inheritBuffers`: they draw with the encoder's buffers, whatever their records hold.
    pub(crate) inherits_buffers: bool,
}

impl Commands {
    /// The slots of the function of `table` a command binds itself, from slot 0 up.
    pub(crate) fn own_slots(self, table: usize) -> u32 {
        match (self.inherits_buffers, table) {
            (true, _) => 0,
            (false, VERTEX) => self.layout.vertex_slots(),
            (false, _) => self.layout.fragment_slots(),
        }
    }
}

/// The kind of draw a buffer's commands make, which picks its command layout's draw token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CommandDraw {
    /// `MTLIndirectCommandTypeDraw`: `VkDrawIndirectCommand`, with no index buffer token.
    Plain,
    /// `MTLIndirectCommandTypeDrawIndexed`: the index buffer token, then
    /// `VkDrawIndexedIndirectCommand`.
    Indexed,
    /// `MTLIndirectCommandTypeDrawPatches`: the factors' and the patch indices' addresses pushed,
    /// then `VkDrawIndirectCommand` of patches, with no index buffer token.
    Patches,
    /// `MTLIndirectCommandTypeDrawIndexedPatches`: as [`CommandDraw::Patches`], the control-point
    /// indices' address pushed too.
    IndexedPatches,
}

impl CommandDraw {
    /// The stages an execution of the kind runs, its command layout's
    /// ([`dgc::STAGES`] or, for patches, [`dgc::PATCH_STAGES`]).
    pub(crate) fn stages(self) -> vk::ShaderStageFlags {
        match self.patches() {
            false => dgc::STAGES,
            true => dgc::PATCH_STAGES,
        }
    }

    /// Whether the kind draws patches: a post-tessellation state's alone.
    pub(crate) fn patches(self) -> bool {
        matches!(self, CommandDraw::Patches | CommandDraw::IndexedPatches)
    }

    /// Where a command's draw of the kind lies in its record: a plain draw's arguments at a place
    /// of their own, every other kind's at the indexed draw's.
    pub(crate) fn place(self, records: IndirectDrawLayout) -> u32 {
        match self {
            CommandDraw::Plain => records.plain_draw(),
            CommandDraw::Indexed | CommandDraw::Patches | CommandDraw::IndexedPatches => {
                records.draw()
            }
        }
    }
}

/// The kinds of draw a buffer's commands may make: its descriptor's draw types, one or several,
/// bit `k` for the kind whose discriminant is `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CommandDraws(u8);

// `CommandDraws::of` sets the bit of each kind at its place in `KINDS`, which `holds` reads at the
// kind's discriminant.
const _: () = {
    let mut at = 0;
    while at < CommandDraws::KINDS.len() {
        assert!(CommandDraws::KINDS[at].1 as usize == at);
        at += 1;
    }
};

impl CommandDraws {
    /// Metal's draw types, in the order of their bits.
    const KINDS: [(IndirectCommandType, CommandDraw); 4] = [
        (IndirectCommandType::DRAW, CommandDraw::Plain),
        (IndirectCommandType::DRAW_INDEXED, CommandDraw::Indexed),
        (IndirectCommandType::DRAW_PATCHES, CommandDraw::Patches),
        (
            IndirectCommandType::DRAW_INDEXED_PATCHES,
            CommandDraw::IndexedPatches,
        ),
    ];

    /// The kinds `types` names; `None` for no type, or for any type but the four draws'.
    pub(crate) fn of(types: IndirectCommandType) -> Option<CommandDraws> {
        let mut bits = 0;
        let mut left = types.bits();
        for (at, (kind, _)) in Self::KINDS.iter().enumerate() {
            if left & kind.bits() != 0 {
                bits |= 1 << at;
                left &= !kind.bits();
            }
        }
        (bits != 0 && left == 0).then_some(CommandDraws(bits))
    }

    /// Whether the buffer may hold draws of `draw`.
    pub(crate) fn holds(self, draw: CommandDraw) -> bool {
        self.0 & (1 << draw as u8) != 0
    }

    /// Whether every kind it may hold draws patches.
    pub(crate) fn patches_alone(self) -> bool {
        !self.holds(CommandDraw::Plain) && !self.holds(CommandDraw::Indexed)
    }

    /// The kinds an execution with a state of `patches` (a post-tessellation vertex function) and
    /// control-point index type `points` runs over each command, in order: the state's patch kind
    /// (patch draws for an index type of none, else indexed patch draws), or the plain and the
    /// indexed draws the buffer holds, both where it holds both. Each of those two kinds reads its
    /// own arguments' place, where a draw of the other holds a count of 0 (`IndirectDrawLayout`),
    /// so such a command draws once, by its own kind. A command the state cannot draw (a patch draw
    /// with a state that is not post-tessellation, or a plain or indexed draw with one that is),
    /// which Metal's draws of the same kinds do not define, is not checked: its execution reads its
    /// arguments as the executed kind's.
    ///
    /// Err: [`Refusal::PatchDraw`] for a state that draws no kind the buffer holds;
    /// [`Refusal::PatchDrawWithIndexType`] and [`Refusal::IndexedPatchDrawWithoutIndexType`] for a
    /// post-tessellation state of the other patch kind's index type than the buffer's;
    /// [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::TessellationStages`] for patch
    /// draws on a device whose executions do not run the tessellation stages.
    pub(crate) fn executed(
        self,
        (patches, points): (bool, TessellationControlPointIndexType),
        tessellation_stages: bool,
    ) -> Result<&'static [CommandDraw], Error> {
        use crate::Refusal;
        if !patches {
            return match (
                self.holds(CommandDraw::Plain),
                self.holds(CommandDraw::Indexed),
            ) {
                (true, true) => Ok(&[CommandDraw::Plain, CommandDraw::Indexed]),
                (true, false) => Ok(&[CommandDraw::Plain]),
                (false, true) => Ok(&[CommandDraw::Indexed]),
                (false, false) => Err(Error::Refused(Refusal::PatchDraw)),
            };
        }
        let indexed = points != TessellationControlPointIndexType::None;
        let (own, other): (&'static [CommandDraw], _) = match indexed {
            false => (&[CommandDraw::Patches], CommandDraw::IndexedPatches),
            true => (&[CommandDraw::IndexedPatches], CommandDraw::Patches),
        };
        if !self.holds(own[0]) {
            return Err(Error::Refused(match (self.holds(other), indexed) {
                (false, _) => Refusal::PatchDraw,
                (true, false) => Refusal::IndexedPatchDrawWithoutIndexType,
                (true, true) => Refusal::PatchDrawWithIndexType { index_type: points },
            }));
        }
        if !tessellation_stages {
            let kind = IndirectCommandsKind::TessellationStages;
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind }));
        }
        Ok(own)
    }
}

/// A buffer as [`Encoded`] names one whose commands the CPU set: it keeps nothing.
pub(crate) struct WeakCommands(Weak<IcbInner>);

impl WeakCommands {
    /// The buffer, while a handle, or a command buffer that uses it and has not committed, keeps it.
    pub(crate) fn upgrade(&self) -> Option<IndirectCommandBuffer> {
        let inner = self.0.upgrade()?;
        Some(IndirectCommandBuffer { inner })
    }
}

impl Drop for IcbInner {
    fn drop(&mut self) {
        self.core.counters.fall(Gauge::IndirectCommandBuffers);
        if let (true, Some(indirect)) = (self.states.kept(), &self.core.indirect) {
            indirect.kept_states.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl IndirectCommandBuffer {
    /// `size`: the commands it holds, its `maxCommandCount`.
    pub fn size(&self) -> u32 {
        self.inner.capacity
    }

    /// `gpuResourceID`: the device address of its records' header, which a kernel's encoding
    /// reaches the records through (Metal states no value). The consumer writes it into an
    /// argument buffer's `command_buffer` member.
    pub fn gpu_resource_id(&self) -> u64 {
        self.inner.records.memory.address + self.inner.offset
    }

    /// No Metal counterpart: the bytes the records of `commands` of its commands take in a buffer
    /// ([`BlitCommandEncoder::copy_indirect_commands_to_buffer`](crate::BlitCommandEncoder::copy_indirect_commands_to_buffer)).
    pub fn records_length(&self, commands: u32) -> u64 {
        u64::from(commands) * u64::from(self.layout().stride())
    }

    /// Whether `core` is the device it was made on.
    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.inner.core, core)
    }

    /// The device it was made on.
    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.inner.core
    }

    /// Whether `other` is the same buffer.
    pub(crate) fn is(&self, other: &IndirectCommandBuffer) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The buffer, kept by nothing.
    pub(crate) fn downgrade(&self) -> WeakCommands {
        WeakCommands(Arc::downgrade(&self.inner))
    }

    /// What the CPU set of the device's buffers' commands since the last commit.
    pub(crate) fn encoded(&self) -> &Encoded {
        let indirect = (self.inner.core.indirect.as_ref())
            .expect("a device that made an indirect command buffer has a form of them");
        &indirect.encoded
    }

    /// What the CPU set of its commands that their records do not hold.
    pub(crate) fn states(&self) -> &CommandStates {
        &self.inner.states
    }

    /// Whether its commands bind vertex buffers with a stride (`supportDynamicAttributeStride`).
    pub(crate) fn takes_strides(&self) -> bool {
        self.inner.strides
    }

    /// The buffer keeps its first state, type or stride of a command where `first` says so: no
    /// function copies commands while it lives ([`Indirect::no_command_copies`]).
    pub(crate) fn keeps(&self, first: bool) {
        if let (true, Some(indirect)) = (first, &self.inner.core.indirect) {
            indirect.kept_states.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether the device runs its commands as multi-draws over their records.
    pub(crate) fn draws_over_records(&self) -> bool {
        (self.inner.core.indirect.as_ref()).is_some_and(Indirect::reads_records)
    }

    /// The nil buffer's address (`IndirectDrawLayout::NIL_AT`).
    pub(crate) fn nil(&self) -> u64 {
        self.inner.nil
    }

    /// The records' first byte in their block.
    pub(crate) fn offset(&self) -> u64 {
        self.inner.offset
    }

    /// The block its records lie in, which what uses them keeps.
    pub(crate) fn block(&self) -> &Arc<Block> {
        &self.inner.records
    }

    /// The `VkBuffer` its records lie in, and their first byte there.
    pub(crate) fn records(&self) -> (vk::Buffer, u64) {
        self.inner.records.memory.range(self.inner.offset)
    }

    /// Its records' layout.
    pub(crate) fn layout(&self) -> IndirectDrawLayout {
        self.inner.commands.layout
    }

    /// How an execution reads its commands.
    pub(crate) fn commands(&self) -> Commands {
        self.inner.commands
    }

    /// The kinds of draw its commands may make.
    pub(crate) fn draws(&self) -> CommandDraws {
        self.inner.draws
    }
}

/// What tells execution shapes apart: the content's id, the pipeline the execution binds (one
/// per class and raster state, and the words twin's apart from the plain one's), how the
/// commands are read, the draw the layout's tokens make and the command count. A content's
/// pipelines live as long as it does, and its id is never another's.
type ShapeKey = (u64, vk::Pipeline, Commands, CommandDraw, u32);

/// How the device runs an execution's commands (`floor::IndirectCommandForm`).
pub(crate) enum Form {
    /// By `vkCmdExecuteGeneratedCommandsEXT`.
    Generated(Dgc),
    /// As multi-draws of at most `most` commands over their records.
    Draws { most: u32 },
}

/// The device's state for indirect command buffers, where its queries offer a form of them
/// (`floor::Capabilities::indirect_commands`). The layouts, shapes and regions are the generated
/// form's: the other makes none.
pub(crate) struct Indirect {
    pub(crate) form: Form,
    pub(crate) limits: IndirectCommandLimits,
    /// The device's zeros, once made ([`Indirect::zeros`]).
    zeros: Mutex<Option<Arc<Block>>>,
    templates: Mutex<Lru<IndirectDrawLayout, Arc<Template>>>,
    layouts: Mutex<Lru<Tokens, Arc<CommandsLayout>>>,
    shapes: Mutex<Lru<ShapeKey, Shape>>,
    /// What the CPU set of buffers' commands since the last commit (`crate::encoded`).
    pub(crate) encoded: Encoded,
    /// The live buffers that keep something the CPU set of their commands apart from the records
    /// (`CommandStates::kept`, [`no_command_copies`](Self::no_command_copies)).
    kept_states: AtomicU32,
    /// The idle regions, the oldest first.
    regions: Mutex<Vec<Region>>,
    /// When the last region freed past [`IDLE_BYTES`] went, in nanoseconds of
    /// [`host_time`](crate::host_time); 0 before the first.
    evicted_at: AtomicU64,
}

/// The tokens of an execution of a content's commands of one record layout and kind of draw: each
/// slot word the content pushes, and for patch draws the factors' and patch indices' addresses
/// (and an indexed patch draw's control-point indices'), a token of its own (its offset in a command and its push
/// offset), then, for indexed draws, the index buffer, then the sequence index at its push offset,
/// and the draw at the layout's offsets; and the push offset of the part's first command, which an
/// execution pushes before each part.
///
/// A token of one 8-byte word each, never one token for a run of words: on NVIDIA's driver
/// (620.70.06, an RTX 2080) a 24-byte push constant token of an execution of more than 64
/// sequences carried an earlier sequence's bytes, where three 8-byte tokens of the same bytes
/// carried each sequence's own.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tokens {
    pub(crate) layout: IndirectDrawLayout,
    pub(crate) draw: CommandDraw,
    pub(crate) pushes: Vec<(u32, u32)>,
    pub(crate) sequence: u32,
    pub(crate) base: u32,
}

impl Tokens {
    /// The tokens a command takes.
    pub(crate) fn count(&self) -> u32 {
        let index = match self.draw {
            CommandDraw::Plain | CommandDraw::Patches | CommandDraw::IndexedPatches => 0,
            CommandDraw::Indexed => 1,
        };
        self.pushes.len() as u32 + index + 2
    }
}

/// A `VkIndirectCommandsLayoutEXT`, destroyed once neither the device's cache nor a command
/// buffer that executed through it holds it.
pub(crate) struct CommandsLayout {
    handle: u64,
    device: vk::Device,
    destroy: dgc::DestroyLayout,
}

impl CommandsLayout {
    /// Its `VkIndirectCommandsLayoutEXT`.
    pub(crate) fn handle(&self) -> u64 {
        self.handle
    }
}

impl Drop for CommandsLayout {
    fn drop(&mut self) {
        // SAFETY: the layout is the device's, which is live while a cache or a command buffer
        // holds it, and no submitted command that executes through it is pending: every command
        // buffer that did holds it until it retires.
        unsafe { (self.destroy)(self.device, self.handle, std::ptr::null()) };
    }
}

/// An execution shape's layout, its part and a part's preprocess requirements, with the inherited
/// pipeline.
#[derive(Clone)]
pub(crate) struct Shape {
    pub(crate) layout: Arc<CommandsLayout>,
    /// The push offset of the part's first command ([`Tokens::base`]).
    pub(crate) base: u32,
    /// The commands of a part: the most whose preprocess bytes stay at or under [`PART_BYTES`].
    pub(crate) part: u32,
    preprocess: vk::MemoryRequirements,
}

impl Shape {
    /// The preprocess bytes a part of the shape takes.
    pub(crate) fn preprocess_size(&self) -> u64 {
        self.preprocess.size
    }
}

/// An execution's shapes, one for each kind of draw it runs over each command
/// ([`CommandDraws::executed`]), in that order, and the preprocess bytes of one of its parts:
/// each shape's at the alignment of every shape's, one after another. An execution of one kind
/// runs its parts as its shape says; one of two runs each command as a part of its own, through
/// both shapes, which are made for one command.
pub(crate) struct Shapes {
    /// Each kind's shape, with where its preprocess lies in a part, in the order the execution
    /// runs them; the second only for an execution of two kinds.
    shapes: [Option<(CommandDraw, Shape, u64)>; 2],
    /// The commands of a part: every kind's shape's (they are made alike).
    pub(crate) part: u32,
    /// The push offset of the part's first command, the content's, every kind's alike.
    pub(crate) base: u32,
    /// A part's preprocess requirements: every kind's bytes, each at the alignment of every
    /// kind's, one after another.
    preprocess: vk::MemoryRequirements,
}

impl Shapes {
    /// Each kind the execution runs over each command, in order, with its shape and where its
    /// preprocess lies in a part.
    pub(crate) fn each(&self) -> impl Iterator<Item = &(CommandDraw, Shape, u64)> {
        self.shapes.iter().flatten()
    }

    /// The bytes from one part's preprocess to the next in an execution's region.
    pub(crate) fn part_stride(&self) -> u64 {
        self.preprocess.size
    }
}

/// The place in `idle`, oldest first, of the region an execution that needs `need` takes, where
/// one made for it would have `made` bytes: the last to go idle of that size that holds it, at
/// which the search ends, so executions of one shape again and again each look at one region
/// however many are idle, and those idle longest come to their idle age; else the smallest that
/// holds it, at most twice over.
fn idle_region<'a>(
    idle: impl DoubleEndedIterator<Item = &'a Region> + ExactSizeIterator,
    need: &vk::MemoryRequirements,
    made: u64,
) -> Option<usize> {
    let most = need.size.saturating_mul(2).max(REGION_GRANULE);
    let mut best: Option<(usize, u64)> = None;
    for (at, region) in idle.enumerate().rev() {
        if !region.holds(need) {
            continue;
        }
        if region.size == made {
            return Some(at);
        }
        if region.size <= most && best.is_none_or(|(_, size)| region.size <= size) {
            best = Some((at, region.size));
        }
    }
    best.map(|(at, _)| at)
}

/// A preprocess region: a buffer of its own, with
/// `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`, on its own allocation.
pub(crate) struct Region {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_type: u32,
    address: u64,
    size: u64,
    /// When it last became idle ([`memory::Pool::stamp`]).
    idle_since: memory::Stamp,
}

impl Region {
    /// It, for the block-maker thread to free ([`memory::Loose`]).
    pub(crate) fn into_loose(self) -> memory::Loose {
        memory::Loose::Preprocess {
            buffer: self.buffer,
            memory: self.memory,
            bytes: self.size,
        }
    }

    /// Whether the region holds `need`, from its first byte at `need`'s alignment.
    fn holds(&self, need: &vk::MemoryRequirements) -> bool {
        let start = self.address.next_multiple_of(need.alignment.max(1)) - self.address;
        need.memory_type_bits & (1 << self.memory_type) != 0
            && start.saturating_add(need.size) <= self.size
    }

    /// Frees it.
    ///
    /// # Safety
    ///
    /// No pending work uses it.
    unsafe fn destroy(self, core: &Core) {
        (core.spans).freed(self.buffer, core.pool.in_flight(), None);
        // SAFETY: by the caller.
        unsafe {
            core.device.destroy_buffer(self.buffer, None);
            memory::free(&core.device, self.memory);
        }
        core.counters.fall(Gauge::Blocks);
    }
}

/// What a command buffer that executed commands holds until it retires: the execution's layouts
/// and its preprocess region, which goes back to the device's pool then.
pub(crate) struct Executed {
    core: Arc<Core>,
    _layouts: [Option<Arc<CommandsLayout>>; 2],
    region: Option<Region>,
}

impl Drop for Executed {
    fn drop(&mut self) {
        if let (Some(indirect), Some(region)) = (&self.core.indirect, self.region.take()) {
            indirect.give_back(&self.core, region);
        }
    }
}

/// A template of reset commands of one layout ([`Indirect::template`]): `commands` of them, from
/// the block's first byte.
pub(crate) struct Template {
    block: Arc<Block>,
    commands: u32,
}

impl Indirect {
    pub(crate) fn new(form: Form, limits: IndirectCommandLimits) -> Indirect {
        Indirect {
            form,
            limits,
            zeros: Mutex::new(None),
            templates: Mutex::new(Lru::new(TEMPLATES)),
            layouts: Mutex::new(Lru::new(LAYOUTS)),
            shapes: Mutex::new(Lru::new(SHAPES)),
            encoded: Encoded::default(),
            kept_states: AtomicU32::new(0),
            regions: Mutex::new(Vec::new()),
            evicted_at: AtomicU64::new(0),
        }
    }

    /// Whether a function that copies render commands may run: a command's own state, a primitive
    /// type other than triangles and a stride are the CPU's (`crate::command_states`), and the
    /// command the function copies is the GPU's to choose.
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::CommandCopies`] while a
    /// buffer of such commands lives.
    pub(crate) fn no_command_copies(&self) -> Result<(), Error> {
        match self.kept_states.load(Ordering::Relaxed) {
            0 => Ok(()),
            _ => Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::CommandCopies,
            })),
        }
    }

    /// Whether the functions of a state made for indirect command buffers read what a command
    /// states in its record (`VariantKey::indirect_records`).
    pub(crate) fn reads_records(&self) -> bool {
        matches!(self.form, Form::Draws { .. })
    }

    /// The generated form's entry points, which an execution's shape alone reaches.
    fn dgc(&self) -> &Dgc {
        match &self.form {
            Form::Generated(dgc) => dgc,
            Form::Draws { .. } => unreachable!("a multi-draw over the records has no shape"),
        }
    }

    /// How an execution of `buffer`'s commands, at most `most` of them a part, that runs `kinds`
    /// over each with `compiled`'s `pipeline` draws them: the generated form's shapes
    /// ([`shapes`](Self::shapes)), or the multi-draws over the records ([`record_draws`]).
    ///
    /// Err: as [`shapes`](Self::shapes); [`Gap::IndirectCommandBuffers`] of what [`record_draws`]
    /// answers.
    pub(crate) fn drawn(
        &self,
        core: &Core,
        (compiled, pipeline): (&RenderCompiled, vk::Pipeline),
        (buffer, most): (&IndirectCommandBuffer, u32),
        kinds: &'static [CommandDraw],
    ) -> Result<Drawn, Error> {
        let commands = buffer.commands();
        match self.form {
            Form::Generated(_) => {
                let of = (compiled, pipeline);
                (self.shapes(core, of, commands, kinds, most)).map(Drawn::Generated)
            }
            Form::Draws { most: device } => {
                (record_draws(&compiled.draws, kinds, device.min(most)))
                    .map(Drawn::Records)
                    .map_err(|kind| Error::Unsupported(Gap::IndirectCommandBuffers { kind }))
            }
        }
    }

    /// Records the execution of part `part` of `shapes`' `kind` layout: `count` commands of the
    /// `size` bytes at `stream`, or as many as the word at `counted` says where it is not 0, with
    /// the preprocess region's bytes at `region`.
    ///
    /// # Safety
    ///
    /// As `vkCmdExecuteGeneratedCommandsEXT`, on a device of the generated form.
    pub(crate) unsafe fn execute(
        &self,
        command: vk::CommandBuffer,
        info: &dgc::PipelineInfo,
        (kind, shape): (CommandDraw, &Shape),
        (stream, size): (u64, u64),
        region: u64,
        (count, counted): (u32, u64),
    ) {
        let generated = dgc::CommandsInfo::new(
            info,
            (shape.layout.handle(), kind.stages()),
            (stream, size),
            (region, shape.preprocess_size()),
            (count, counted),
        );
        // SAFETY: by the caller.
        unsafe { (self.dgc().execute)(command, vk::FALSE, &generated) };
    }

    /// The shape of an execution of at most `capacity` commands of `commands` drawing `draw` with
    /// `compiled`'s `pipeline`: the device's, or one made now, its layout the device's for its
    /// tokens ([`tokens`]) or one made now, and its part and a part's preprocess requirements
    /// queried with the pipeline ([`part`](Self::part)), which an execution with another of the
    /// content's pipelines (another raster state's, or the words twin's) does not reuse
    /// (`VUID-VkGeneratedCommandsInfoEXT-preprocessSize-11071`).
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] where [`tokens`] answers a kind, and of
    /// [`IndirectCommandsKind::Tokens`] for more tokens than the device takes; [`Error::Vulkan`]
    /// where the layout cannot be made.
    pub(crate) fn shape(
        &self,
        core: &Core,
        (compiled, pipeline): (&RenderCompiled, vk::Pipeline),
        (commands, draw): (Commands, CommandDraw),
        capacity: u32,
    ) -> Result<Shape, Error> {
        let key = (compiled.id, pipeline, commands, draw, capacity);
        if let Some(shape) = lock(&self.shapes).get(&key, ()) {
            return Ok(shape);
        }
        let refuse = |kind| Error::Unsupported(Gap::IndirectCommandBuffers { kind });
        let tokens = tokens(&compiled.draws, commands, draw).map_err(refuse)?;
        if tokens.count() > self.limits.tokens {
            return Err(refuse(IndirectCommandsKind::Tokens));
        }
        let layout = self.layout(core, &tokens)?;
        let (part, preprocess) = self.part(core, &layout, pipeline, capacity);
        let shape = Shape {
            layout,
            base: tokens.base,
            part,
            preprocess,
        };
        let (kept, gone) = lock(&self.shapes).keep(key, shape, ());
        drop(gone);
        Ok(kept)
    }

    /// The shapes of an execution of a buffer of at most `capacity` commands of `commands` that
    /// runs `kinds` over each command with `compiled`'s `pipeline` ([`Shapes`]): the one kind's shape
    /// ([`shape`](Self::shape)), or each of two kinds' shape of one command.
    ///
    /// Err: as [`shape`](Self::shape).
    pub(crate) fn shapes(
        &self,
        core: &Core,
        (compiled, pipeline): (&RenderCompiled, vk::Pipeline),
        commands: Commands,
        kinds: &'static [CommandDraw],
        capacity: u32,
    ) -> Result<Shapes, Error> {
        let capacity = match kinds.len() {
            1 => capacity,
            _ => 1,
        };
        let shape = |kind| self.shape(core, (compiled, pipeline), (commands, kind), capacity);
        let first = shape(kinds[0])?;
        let second = kinds.get(1).map(|&kind| shape(kind)).transpose()?;
        let mut preprocess = first.preprocess;
        preprocess.alignment = preprocess.alignment.max(1);
        if let Some(second) = &second {
            preprocess.alignment = preprocess.alignment.max(second.preprocess.alignment);
            preprocess.memory_type_bits &= second.preprocess.memory_type_bits;
        }
        let first_stride = first.preprocess.size.next_multiple_of(preprocess.alignment);
        let second_stride = (second.as_ref()).map_or(0, |second| {
            second
                .preprocess
                .size
                .next_multiple_of(preprocess.alignment)
        });
        preprocess.size = first_stride + second_stride;
        let (part, base) = (first.part, first.base);
        let second = (second.zip(kinds.get(1))).map(|(shape, &kind)| (kind, shape, first_stride));
        Ok(Shapes {
            shapes: [Some((kinds[0], first, 0)), second],
            part,
            base,
            preprocess,
        })
    }

    /// The commands of a part of an execution of at most `capacity` commands of `commands` with
    /// `pipeline`, and a part's preprocess requirements: every command where the device's
    /// preprocess bytes for them (`vkGetGeneratedCommandsMemoryRequirementsEXT`) stay at or under
    /// [`PART_BYTES`], else about the most that do. The device is asked from one command up,
    /// doubling while the answer stays at or under the bound, so no answer for far more commands
    /// than a part takes is trusted (one driver's answer grows with the square of the count and
    /// wraps at 32 bits); past the last count that stayed under it, the device is asked again at
    /// fewer, in proportion to the last answer's bytes, until the answer is at or under it.
    pub(crate) fn part(
        &self,
        core: &Core,
        commands: &CommandsLayout,
        pipeline: vk::Pipeline,
        capacity: u32,
    ) -> (u32, vk::MemoryRequirements) {
        let info = dgc::PipelineInfo::new(pipeline);
        let ask = |sequences: u32| {
            let asked = dgc::MemoryInfo::new(&info, commands.handle, sequences);
            let mut requirements: vk::MemoryRequirements2<'static> =
                vk::MemoryRequirements2::default();
            // SAFETY: the layout and the pipeline are the device's, and the structures are valid
            // for the call.
            unsafe {
                (self.dgc().memory_requirements)(core.device.handle(), &asked, &mut requirements)
            };
            requirements.memory_requirements
        };
        let (mut part, mut need) = (1, ask(1));
        while part < capacity {
            let next = part.saturating_mul(2).min(capacity);
            let more = ask(next);
            if more.size <= PART_BYTES {
                (part, need) = (next, more);
                continue;
            }
            let (mut over, mut bytes) = (next, more.size);
            loop {
                let fewer = u128::from(PART_BYTES) * u128::from(over) / u128::from(bytes);
                let count = u32::try_from(fewer).map_or(over - 1, |fewer| fewer.min(over - 1));
                if count <= part {
                    break;
                }
                let asked = ask(count);
                if asked.size <= PART_BYTES {
                    (part, need) = (count, asked);
                    break;
                }
                (over, bytes) = (count, asked.size);
            }
            break;
        }
        (part, need)
    }

    /// The command layout of `tokens`: the device's, or one made now, through the device's
    /// pipeline layout, for the stages its kind of draw runs ([`CommandDraw::stages`]), its push
    /// tokens' ranges of [`PUSH_STAGES`], the layout's one push range's stages.
    pub(crate) fn layout(
        &self,
        core: &Core,
        tokens: &Tokens,
    ) -> Result<Arc<CommandsLayout>, Error> {
        if let Some(layout) = lock(&self.layouts).get(tokens, ()) {
            return Ok(layout);
        }
        let range = |offset, size| dgc::PushConstantToken {
            update_range: vk::PushConstantRange {
                stage_flags: PUSH_STAGES,
                offset,
                size,
            },
        };
        let pushes: Vec<dgc::PushConstantToken> = (tokens.pushes.iter())
            .map(|&(_, push)| range(push, IndirectDrawLayout::SLOT_BYTES))
            .collect();
        let sequence = range(tokens.sequence, 4);
        let index = dgc::IndexBufferToken {
            mode: dgc::INPUT_MODE_VULKAN,
        };
        let records = tokens.layout;
        let mut list: Vec<dgc::LayoutToken> = (tokens.pushes.iter().zip(&pushes))
            .map(|(&(at, ..), push)| {
                dgc::LayoutToken::new(
                    dgc::TOKEN_PUSH_CONSTANT,
                    std::ptr::from_ref(push).cast(),
                    at,
                )
            })
            .collect();
        // A layout whose draw is not indexed holds no index buffer token
        // (`VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11095`).
        let draw = match tokens.draw {
            CommandDraw::Plain | CommandDraw::Patches | CommandDraw::IndexedPatches => {
                dgc::TOKEN_DRAW
            }
            CommandDraw::Indexed => {
                list.push(dgc::LayoutToken::new(
                    dgc::TOKEN_INDEX_BUFFER,
                    std::ptr::from_ref(&index).cast(),
                    records.index(),
                ));
                dgc::TOKEN_DRAW_INDEXED
            }
        };
        list.push(dgc::LayoutToken::new(
            dgc::TOKEN_SEQUENCE_INDEX,
            std::ptr::from_ref(&sequence).cast(),
            records.sequence(),
        ));
        let at = tokens.draw.place(records);
        list.push(dgc::LayoutToken::new(draw, std::ptr::null(), at));
        let stages = tokens.draw.stages();
        let info = dgc::LayoutCreateInfo::new(records.stride(), core.layout, &list, stages);
        let mut handle = 0;
        let device = core.device.handle();
        // SAFETY: the structures, and every token's data, live for the call; the pipeline layout
        // is the device's.
        let result =
            unsafe { (self.dgc().create_layout)(device, &info, std::ptr::null(), &mut handle) };
        if result != vk::Result::SUCCESS {
            return Err(Error::Vulkan {
                call: "vkCreateIndirectCommandsLayoutEXT",
                result,
            });
        }
        let made = Arc::new(CommandsLayout {
            handle,
            device,
            destroy: self.dgc().destroy_layout,
        });
        let (kept, gone) = lock(&self.layouts).keep(tokens.clone(), made, ());
        drop(gone);
        Ok(kept)
    }

    /// A preprocess region for `parts` parts of `shapes`, one after another
    /// ([`Shapes::part_stride`]), held by what the call answers until the command buffer it
    /// records into retires: an idle one that holds it at most twice over (the last to go idle of
    /// the size one made now would have, else the smallest), or one made now of its bytes rounded
    /// up to 64 KiB, in a memory type its requirements and the buffer's allow, a
    /// device-local one first. None where the shape needs no bytes. Nothing waits and no legal
    /// execution is refused for the pool's sake: only the device's memory bounds what is in use.
    ///
    /// Err: [`Error::Vulkan`] where the buffer or its memory cannot be made;
    /// [`Limit::MemoryAllocations`](crate::Limit::MemoryAllocations).
    pub(crate) fn executed(
        &self,
        core: &Arc<Core>,
        shapes: &Shapes,
        parts: u32,
    ) -> Result<(Executed, u64), Error> {
        let need = vk::MemoryRequirements {
            size: shapes.part_stride() * u64::from(parts),
            ..shapes.preprocess
        };
        let region = match need.size {
            0 => None,
            _ => Some(self.take(core, &need)?),
        };
        let address = (region.as_ref()).map_or(0, |region| {
            region.address.next_multiple_of(need.alignment.max(1))
        });
        let layout = |shape: &Option<(CommandDraw, Shape, u64)>| {
            (shape.as_ref()).map(|(_, shape, _)| Arc::clone(&shape.layout))
        };
        let executed = Executed {
            core: Arc::clone(core),
            _layouts: [layout(&shapes.shapes[0]), layout(&shapes.shapes[1])],
            region,
        };
        Ok((executed, address))
    }

    /// [`executed`](Self::executed)'s region.
    fn take(&self, core: &Core, need: &vk::MemoryRequirements) -> Result<Region, Error> {
        let made = (need.size + need.alignment).next_multiple_of(REGION_GRANULE);
        let found = {
            let mut idle = lock(&self.regions);
            idle_region(idle.iter(), need, made).map(|at| idle.remove(at))
        };
        let region = match found {
            Some(region) => {
                core.counters
                    .fall_by(Gauge::PreprocessIdleBytes, region.size);
                region
            }
            None => {
                let evicted = self.evicted_at.load(Ordering::Relaxed);
                if evicted != 0 && memory::remade(evicted, core.pool.clock()) {
                    core.counters.count(Metric::PreprocessRegionsRemade);
                }
                // SAFETY: the device is live.
                unsafe { make_region(core, made, need.memory_type_bits) }?
            }
        };
        core.counters
            .rise_by(Gauge::PreprocessUsedBytes, region.size);
        Ok(region)
    }

    /// Takes back `region` from a retired command buffer: idle from now, the oldest idle regions
    /// given to the block-maker thread to free while the idle bytes pass [`IDLE_BYTES`], and the
    /// block-maker thread woken to free each one once it is due ([`due`](Self::due)). No driver
    /// free runs here, on the completion thread.
    fn give_back(&self, core: &Core, mut region: Region) {
        core.counters
            .fall_by(Gauge::PreprocessUsedBytes, region.size);
        core.counters
            .rise_by(Gauge::PreprocessIdleBytes, region.size);
        region.idle_since = core.pool.stamp();
        let mut freed = Vec::new();
        {
            let mut idle = lock(&self.regions);
            idle.push(region);
            let mut bytes: u64 = idle.iter().map(|region| region.size).sum();
            while bytes > IDLE_BYTES && !idle.is_empty() {
                let oldest = idle.remove(0);
                bytes -= oldest.size;
                freed.push(oldest);
            }
        }
        if !freed.is_empty() {
            (self.evicted_at).store(crate::host_time(), Ordering::Relaxed);
        }
        for region in freed {
            // SAFETY: an idle region is in no pending work.
            unsafe { core.pool.give_back_loose(region.into_loose()) };
        }
        core.pool.nudge();
    }

    /// On the idle rule's pass `pass`: the oldest idle region, taken out, where the pass finds it
    /// due ([`memory::idle_due`]), as it finds every idle region for a call short of memory and
    /// once the device is quiet; else when it will be (`Err`). `None` where no region is idle.
    pub(crate) fn due(&self, pass: memory::Pass) -> Option<Result<Region, memory::Wake>> {
        let mut idle = lock(&self.regions);
        let since = idle.first()?.idle_since;
        let due = match pass {
            memory::Pass::At(now) => memory::idle_due(since, now),
            memory::Pass::Short | memory::Pass::Quiet => memory::Due::Now,
        };
        Some(match due {
            memory::Due::Now => Ok(idle.remove(0)),
            due => Err(memory::Wake::of(due)),
        })
    }

    /// The device's zeros: a Private block of [`ZEROS`] zero bytes that every buffer's header
    /// names for a nil buffer and for an index token of no bytes, taken at the first ask, zeroed in
    /// the next commit's upload and kept for the device's life. No command writes it but through a
    /// nil buffer, which Metal does not define.
    ///
    /// Err: what taking the block or the upload returns.
    fn zeros(&self, core: &Arc<Core>) -> Result<Arc<Block>, Error> {
        if let Some(zeros) = &*lock(&self.zeros) {
            return Ok(Arc::clone(zeros));
        }
        let memory = core.take_memory(MemoryClass::Private, ZEROS, Site::PrivateTake)?;
        let zeros = self.zeroed(core, memory)?;
        // Another thread's, made first, is the one kept; this one goes once its upload retires.
        Ok(Arc::clone(lock(&self.zeros).get_or_insert(zeros)))
    }

    /// `memory` as the device's zeros: its block, zeroed in the next commit's upload.
    fn zeroed(&self, core: &Arc<Core>, memory: memory::Memory) -> Result<Arc<Block>, Error> {
        let block = Arc::new(Block::new(memory, Arc::clone(core)));
        core.work.zero(core, &block, 0, ZEROS)?;
        Ok(block)
    }

    /// The template of reset commands of `layout`: the device's, or one made now, written in the
    /// next commit's upload, as many commands of the layout as [`TEMPLATE_BYTES`] holds (one at
    /// least). Each command's slot words are the zeros' ([`zeros`](Self::zeros)), and its index
    /// token binds them with no bytes.
    ///
    /// Err: what taking its block, the zeros or the upload return.
    pub(crate) fn template(
        &self,
        core: &Arc<Core>,
        layout: IndirectDrawLayout,
    ) -> Result<Arc<Template>, Error> {
        if let Some(template) = lock(&self.templates).get(&layout, ()) {
            return Ok(template);
        }
        let stride = layout.stride();
        let commands = (TEMPLATE_BYTES / stride).max(1);
        let memory = core.take_memory(
            MemoryClass::Private,
            u64::from(commands * stride),
            Site::PrivateTake,
        )?;
        let block = Arc::new(Block::new(memory, Arc::clone(core)));
        let zeros = self.zeros(core)?.memory.address;
        let command = layout.reset_command(address_word(zeros), zeros);
        let bytes = command.repeat(commands as usize);
        let (buffer, base) = block.memory.range(0);
        let held = [Held::Block(Arc::clone(&block))];
        core.work.upload(core, None, held, |device, upload| {
            // SAFETY: the upload is recording; the block holds the bytes, at most 65,536 of
            // them, a multiple of 8 at a multiple of 4.
            unsafe { device.cmd_update_buffer(upload, buffer, base, &bytes) };
        })?;
        let template = Arc::new(Template { block, commands });
        // A template another thread kept first is the one kept; this one goes once its upload
        // retires.
        let (kept, gone) = lock(&self.templates).keep(layout, template, ());
        drop(gone);
        Ok(kept)
    }

    /// Forgets every template, shape and layout and the zeros, and frees every idle region, at the
    /// device's end, once no command buffer holds any.
    pub(crate) fn clear(&self, core: &Core) {
        let templates = lock(&self.templates).clear();
        let shapes = lock(&self.shapes).clear();
        let layouts = lock(&self.layouts).clear();
        let zeros = lock(&self.zeros).take();
        drop((templates, shapes, layouts, zeros));
        let idle: Vec<Region> = lock(&self.regions).drain(..).collect();
        for region in idle {
            core.counters
                .fall_by(Gauge::PreprocessIdleBytes, region.size);
            // SAFETY: the device's threads are joined and its command buffers retired.
            unsafe { region.destroy(core) };
        }
    }

    /// For the tests: the zeros' address, once made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn zeros_address(&self) -> Option<u64> {
        (lock(&self.zeros).as_ref()).map(|zeros| zeros.memory.address)
    }

    /// For the tests: the templates, shapes and layouts held.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn held(&self) -> (usize, usize, usize) {
        (
            lock(&self.templates).len(),
            lock(&self.shapes).len(),
            lock(&self.layouts).len(),
        )
    }
}

/// The tokens of an execution of `draws`' content's commands of `commands` drawing `draw`
/// ([`Tokens`]): a push constant token for each slot word the content pushes of a slot the
/// command binds itself, and for each of a patch draw's addresses the content pushes (its factors',
/// its patch indices' and an indexed patch draw's control-point indices'), then, for indexed draws, the index buffer, then the sequence index at the
/// content's `IndirectSequence` field and the draw; the part's first command goes at its
/// `IndirectBase` field.
///
/// Err: [`IndirectCommandsKind::UnflaggedState`] for a content whose vertex function reads no
/// execution range; [`IndirectCommandsKind::DrawInput`] for one that reads a slot the command
/// binds, a patch draw's address or its command outside its push constants, a fixed-function
/// vertex binding, or that must draw at base instance 0.
pub(crate) fn tokens(
    draws: &Draws,
    commands: Commands,
    draw: CommandDraw,
) -> Result<Tokens, IndirectCommandsKind> {
    let layout = commands.layout;
    let mut words = Vec::new();
    let (mut sequence, mut base, mut range) = (None, None, false);
    for &(place, table, value) in &draws.fields {
        match value {
            FieldValue::BufferAddress { slot, .. } => {
                if slot >= commands.own_slots(table) {
                    continue;
                }
                let at = match table {
                    VERTEX => layout.vertex_slot(slot),
                    _ => layout.fragment_slot(slot),
                };
                match place {
                    DrawPlace::Push(push) => words.push((at, push)),
                    DrawPlace::Block(..) => return Err(IndirectCommandsKind::DrawInput),
                }
            }
            // A patch draw's addresses, which only a patch draw's content reads.
            FieldValue::TessellationFactors
            | FieldValue::PatchIndices
            | FieldValue::ControlPointIndices => {
                let at = match value {
                    FieldValue::TessellationFactors => layout.factors(),
                    FieldValue::PatchIndices => layout.patch_indices(),
                    _ => layout.control_point_indices(),
                };
                match place {
                    DrawPlace::Push(push) => words.push((at, push)),
                    DrawPlace::Block(..) => return Err(IndirectCommandsKind::DrawInput),
                }
            }
            FieldValue::IndirectSequence => match place {
                DrawPlace::Push(push) => sequence = Some(push),
                DrawPlace::Block(..) => return Err(IndirectCommandsKind::DrawInput),
            },
            FieldValue::IndirectBase => match place {
                DrawPlace::Push(push) => base = Some(push),
                DrawPlace::Block(..) => return Err(IndirectCommandsKind::DrawInput),
            },
            FieldValue::IndirectRange => range = true,
            // A bind's stride among them: the encoder's buffers keep theirs, and a run's commands
            // share one.
            _ => {}
        }
    }
    let (Some(sequence), Some(base), true) = (sequence, base, range) else {
        return Err(IndirectCommandsKind::UnflaggedState);
    };
    if !draws.bindings.is_empty() || draws.first_instance_zero {
        return Err(IndirectCommandsKind::DrawInput);
    }
    words.sort_unstable();
    Ok(Tokens {
        layout,
        draw,
        pushes: words,
        sequence,
        base,
    })
}

/// An execution of a content's commands as multi-draws over their records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RecordDraws {
    /// The kinds of draw it runs over each command, in order.
    pub(crate) kinds: &'static [CommandDraw],
    /// The commands of a multi-draw: as many as the device takes, or for an execution of two kinds,
    /// which runs each command through each kind in command order, one.
    pub(crate) part: u32,
    /// The push offset of a multi-draw's first command (`PushField::IndirectBase`).
    pub(crate) base: usize,
    /// For an execution of plain and indexed draws, the push offset of the records' layout the
    /// vertex function reads (`PushField::IndirectLayout`), which says which of the two a
    /// multi-draw's draws are.
    pub(crate) layout: Option<usize>,
}

/// The multi-draws of an execution of `draws`' content's commands that runs `kinds`
/// over each, at most `most` commands each: the device's most, or the buffer's commands.
///
/// Err: [`IndirectCommandsKind::UnflaggedState`] for a content whose functions do not read a
/// command's record; [`IndirectCommandsKind::DrawInput`] for one that reads its command outside
/// its push constants, a fixed-function vertex binding, or that must draw at base instance 0.
pub(crate) fn record_draws(
    draws: &Draws,
    kinds: &'static [CommandDraw],
    most: u32,
) -> Result<RecordDraws, IndirectCommandsKind> {
    let (mut base, mut layout, mut range) = (None, None, false);
    for &(place, table, value) in &draws.fields {
        let field = match value {
            FieldValue::IndirectBase => &mut base,
            // An execution of one kind, or of patches, states the layout once.
            FieldValue::IndirectLayout if table == VERTEX && kinds.len() > 1 && !draws.patches => {
                &mut layout
            }
            FieldValue::IndirectRange => {
                range = true;
                continue;
            }
            _ => continue,
        };
        match place {
            DrawPlace::Push(push) => *field = Some(push as usize),
            DrawPlace::Block(..) => return Err(IndirectCommandsKind::DrawInput),
        }
    }
    let (Some(base), true, true) = (base, draws.records, range) else {
        return Err(IndirectCommandsKind::UnflaggedState);
    };
    if !draws.bindings.is_empty() || draws.first_instance_zero {
        return Err(IndirectCommandsKind::DrawInput);
    }
    let part = match kinds.len() {
        1 => most.max(1),
        _ => 1,
    };
    Ok(RecordDraws {
        kinds,
        part,
        base,
        layout,
    })
}

/// Where the record a direct draw of no patches reads in place of a command's lies past the whole
/// execution range ([`Ring::whole`](crate::ring::Ring::whole)): zeros, as the rest of that chunk.
pub(crate) const DIRECT_RECORD: u64 = 64;

/// The record a direct draw of patches reads in place of a command's
/// (`IndirectDrawLayout::new(0, 0)`): its factors', patch indices' and control-point indices'
/// addresses, and zeros.
pub(crate) fn direct_record([factors, patches, points]: [u64; 3]) -> [u8; 64] {
    let layout = IndirectDrawLayout::new(0, 0).expect("no slots are within the most");
    let mut record = [0; 64];
    for (at, address) in [
        (layout.factors(), factors),
        (layout.patch_indices(), patches),
        (layout.control_point_indices(), points),
    ] {
        record[at as usize..][..8].copy_from_slice(&address.to_le_bytes());
    }
    record
}

/// How an execution of commands draws them ([`Indirect::drawn`]).
pub(crate) enum Drawn {
    /// By `vkCmdExecuteGeneratedCommandsEXT`.
    Generated(Shapes),
    /// As multi-draws over the commands' records.
    Records(RecordDraws),
}

impl Drawn {
    /// The commands of one of its parts, the last one's fewer.
    pub(crate) fn part(&self) -> u32 {
        match self {
            Drawn::Generated(shapes) => shapes.part,
            Drawn::Records(draws) => draws.part,
        }
    }
}

/// How an execution of commands is recorded.
pub(crate) enum Execution {
    /// By `vkCmdExecuteGeneratedCommandsEXT`: its shapes, what it holds until the command buffer
    /// retires, and its preprocess region's address.
    Generated(Shapes, Executed, u64),
    /// As multi-draws over the commands' records.
    Draws(RecordDraws),
}

impl Execution {
    /// The execution of `sequences` of `buffer`'s commands on `core`, at most `most` of them a
    /// part, that runs `kinds` over each, with `compiled`'s `pipeline`: a generated one takes its
    /// preprocess region.
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::Extension`] on a device with
    /// neither form; what [`Indirect::drawn`] and [`Indirect::executed`] return.
    #[inline(never)]
    pub(crate) fn of(
        core: &Arc<Core>,
        of: (&RenderCompiled, vk::Pipeline),
        (buffer, sequences, most): (&IndirectCommandBuffer, u32, u32),
        kinds: &'static [CommandDraw],
    ) -> Result<Box<Execution>, Error> {
        let indirect = indirect(core)?;
        Ok(Box::new(
            match indirect.drawn(core, of, (buffer, most), kinds)? {
                Drawn::Generated(shapes) => {
                    let parts = sequences.div_ceil(shapes.part);
                    let (executed, preprocess) = indirect.executed(core, &shapes, parts)?;
                    Execution::Generated(shapes, executed, preprocess)
                }
                Drawn::Records(draws) => Execution::Draws(draws),
            },
        ))
    }

    /// `building`'s command buffer, which recorded the execution, holds what it does until it
    /// retires.
    #[inline(never)]
    pub(crate) fn kept(self: Box<Self>, building: &mut Building) {
        if let Execution::Generated(_, executed, _) = *self {
            building.keep_executed(executed);
        }
    }

    /// Records the execution of `buffer`'s commands `commands`, its parts from part `at` on, with
    /// `pipeline`, whose push bytes `push` the draw recorded for the first of them, each part
    /// running as many as its count in `counts` says, that of the `p`th of them part `p`'s, or,
    /// with none, all of them. Where commands draw indexed strips, `restarts` is their indices'
    /// type ([`Primitives::restarts`](crate::command_states::Primitives::restarts)).
    ///
    /// # Safety
    ///
    /// `command` records inside a rendering, with `pipeline` and the state its draws take bound,
    /// and keeps `buffer`'s block and what the execution holds until it retires.
    #[inline(never)]
    pub(crate) unsafe fn record(
        &self,
        (building, core, command): (&mut Building, &Core, vk::CommandBuffer),
        (pipeline, restarts): (vk::Pipeline, Option<IndexType>),
        push: &mut [u8],
        (buffer, commands, counts): (&IndirectCommandBuffer, Range<u32>, Option<PartCounts>),
        at: u32,
    ) {
        let layout = buffer.layout();
        let sequences = commands.end - commands.start;
        let device = &core.device;
        // The first part's push is the draw's own.
        let mut own = true;
        let mut pushed = |words: &[(usize, u32)]| {
            if !own {
                for &(at, word) in words {
                    push[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
                // SAFETY: the caller's contract; the bytes lie in the layout's one push range.
                unsafe { device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, push) };
            }
            own = false;
        };
        match self {
            // One execution of each part and kind, in order, each part's first command pushed at
            // the base field before every execution but the first (an execution leaves the push
            // bytes undefined). An execution of two kinds runs each command as a part, through
            // each kind's layout, of which only the command's own kind draws. A strip restarts at the
            // index its token's type names, but on RADV at the one the last
            // `vkCmdBindIndexBuffer`'s does (`Primitives::restarts`), so a buffer is bound with
            // the commands' type before each execution (which leaves the binding undefined too):
            // the records', which lives as long as the command buffer and of which no index is
            // read, as each command's token names its own buffer. Nothing keeps a command's own buffer.
            Execution::Generated(shapes, _, preprocess) => {
                let indirect =
                    (core.indirect.as_ref()).expect("a generated execution has its form");
                let info = crate::dgc::PipelineInfo::new(pipeline);
                let restarts = restarts.map(|ty| {
                    let ty = metal2vulkan::metal::state::index_type(ty);
                    (buffer.records(), vk::IndexType::from_raw(ty.as_raw()))
                });
                for (part, from) in (0..sequences).step_by(shapes.part as usize).enumerate() {
                    let count = (sequences - from).min(shapes.part);
                    let counted = counts.map_or(0, |counts| counts.of(part as u32).address);
                    let first = commands.start + from;
                    let stream = buffer.gpu_resource_id() + layout.command(first);
                    let size = u64::from(count) * u64::from(layout.stride());
                    let region = *preprocess + shapes.part_stride() * (u64::from(at) + part as u64);
                    for (kind, shape, offset) in shapes.each() {
                        pushed(&[(shapes.base as usize, first)]);
                        if let Some(((records, at), ty)) = restarts {
                            // SAFETY: the caller's contract: the records' buffer lives until the
                            // command buffer retires, of every usage (`floor::BUFFER_USAGE`), and
                            // they start at a multiple of 256 of it.
                            unsafe { device.cmd_bind_index_buffer(command, records, at, ty) };
                        }
                        // SAFETY: the caller's contract.
                        unsafe {
                            indirect.execute(
                                command,
                                &info,
                                (*kind, shape),
                                (stream, size),
                                region + offset,
                                (count, counted),
                            )
                        };
                    }
                }
            }
            // One multi-draw of each part and kind over the draws in the commands' records, in
            // order, each part's first command pushed at the base field, and of plain and indexed
            // draws the kind in the layout's word, before every one but the first.
            Execution::Draws(draws) => {
                let (records, base) = buffer.records();
                let inherits = buffer.commands().inherits_buffers;
                for (part, from) in (0..sequences).step_by(draws.part as usize).enumerate() {
                    let count = (sequences - from).min(draws.part);
                    let first = commands.start + from;
                    let record = base + layout.command(first);
                    for &kind in draws.kinds {
                        let word = layout.push_word(inherits, kind == CommandDraw::Indexed);
                        let words = [
                            (draws.base, first),
                            (draws.layout.unwrap_or(draws.base), word),
                        ];
                        pushed(&words[..1 + usize::from(draws.layout.is_some())]);
                        let place = record + u64::from(kind.place(layout));
                        let stride = layout.stride();
                        // SAFETY: the caller's contract.
                        unsafe {
                            match counts {
                                None => {
                                    device.cmd_draw_indirect(command, records, place, count, stride)
                                }
                                Some(counts) => {
                                    let counted = counts.of(part as u32);
                                    device.cmd_draw_indirect_count(
                                        command,
                                        records,
                                        place,
                                        counted.buffer,
                                        counted.offset,
                                        count,
                                        stride,
                                    )
                                }
                            }
                        }
                        building.count(Metric::IndirectRecordDraws);
                    }
                }
            }
        }
    }
}

/// Whether an execution draws with a state of `draws`: its vertex function tests its command
/// against the execution's range, as one made with `supportIndirectCommandBuffers` does.
pub(crate) fn executes_commands(draws: &Draws) -> bool {
    (draws.fields.iter()).any(|(.., value)| matches!(value, FieldValue::IndirectRange))
}

/// The copies of `template`'s commands over commands `range` of `buffer`: one region for each run
/// of as many commands as the template holds.
pub(crate) fn reset_regions(
    template: &Template,
    buffer: &IndirectCommandBuffer,
    range: Range<u32>,
) -> (vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>) {
    let layout = buffer.layout();
    let (source, source_base) = template.block.memory.range(0);
    let (destination, base) = buffer.records();
    let stride = u64::from(layout.stride());
    let regions = (range.clone())
        .step_by(template.commands as usize)
        .map(|first| {
            let commands = (range.end - first).min(template.commands);
            vk::BufferCopy {
                src_offset: source_base,
                dst_offset: base + layout.command(first),
                size: u64::from(commands) * stride,
            }
        })
        .collect();
    (source, destination, regions)
}

/// The copy of `source`'s commands `range` over `destination`'s from command `to`
/// ([`BlitCommandEncoder::copy_indirect_command_buffer`](crate::BlitCommandEncoder::copy_indirect_command_buffer)),
/// or `None` for an empty range and one onto itself: their records, which both buffers hold in one
/// layout, as memmove copies them ([`buffer_to_buffer`]).
///
/// Err: [`Refusal::CommandRange`], [`Refusal::CommandSlots`] and [`Refusal::CommandStates`].
pub(crate) fn command_copy(
    source: &IndirectCommandBuffer,
    range: Range<u32>,
    destination: &IndirectCommandBuffer,
    to: u32,
) -> Result<Option<BufferChunks>, Error> {
    let count =
        (range.end.checked_sub(range.start)).ok_or(Error::Refused(Refusal::CommandRange))?;
    let end = to
        .checked_add(count)
        .ok_or(Error::Refused(Refusal::CommandRange))?;
    if range.end > source.size() || end > destination.size() {
        return Err(Error::Refused(Refusal::CommandRange));
    }
    let layout = source.layout();
    if layout != destination.layout() {
        let slots = |layout: IndirectDrawLayout| [layout.vertex_slots(), layout.fragment_slots()];
        return Err(Error::Refused(Refusal::CommandSlots {
            source: slots(layout),
            destination: slots(destination.layout()),
        }));
    }
    if source.states().inherits() != destination.states().inherits() {
        return Err(Error::Refused(Refusal::CommandStates));
    }
    let span = |commands: &IndirectCommandBuffer| {
        let (buffer, base) = commands.records();
        Span {
            buffer,
            base,
            len: layout.bytes(commands.size()),
        }
    };
    buffer_to_buffer(
        span(source),
        layout.command(range.start),
        span(destination),
        layout.command(to),
        u64::from(count) * u64::from(layout.stride()),
        false,
    )
}

impl Template {
    /// Its block, which a copy from it keeps.
    pub(crate) fn block(&self) -> &Arc<Block> {
        &self.block
    }
}

/// A preprocess region of `size` bytes in a memory type of `bits` and the buffer's own, its
/// allocation made again after a free of the pool's idle memory where it fails for want of some
/// ([`memory::allocate_retried`]).
///
/// # Safety
///
/// The device is live, and the caller holds none of the locks that free takes.
unsafe fn make_region(core: &Core, size: u64, bits: u32) -> Result<Region, Error> {
    let device = &core.device;
    let mut usage = vk::BufferUsageFlags2CreateInfoKHR::default()
        .usage(dgc::PREPROCESS_USAGE | vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut usage);
    // SAFETY: the device is live, and the create info valid.
    let buffer =
        unsafe { device.create_buffer(&info, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
    // SAFETY: the buffer is the device's.
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let allowed = bits & requirements.memory_type_bits;
    let types = (0..u32::BITS).filter(|&index| allowed & (1 << index) != 0);
    let Some(memory_type) = types.min_by_key(|&index| core.device_local & (1 << index) == 0) else {
        // SAFETY: the buffer is unused.
        unsafe { device.destroy_buffer(buffer, None) };
        return Err(Error::Vulkan {
            call: "vkGetGeneratedCommandsMemoryRequirementsEXT",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        });
    };
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(size))
        .memory_type_index(memory_type)
        .push_next(&mut flags);
    // One call of the region's allocation, made again after a free where it fails for want of
    // memory, as an allocation of the pool is.
    let call = || {
        // The device tests' full device fails the call before the driver is called.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(error) = core.fails_first(MemoryClass::Private) {
            return Err(error);
        }
        let max = core.max_allocations;
        // SAFETY: the memory type is one the buffer allows, and `bufferDeviceAddress` is enabled.
        unsafe { memory::allocate(device, &core.counters, max, &allocate, None) }
    };
    let memory = match memory::allocate_retried(core, MemoryClass::Private, call) {
        Ok(memory) => memory,
        Err(error) => {
            // SAFETY: the buffer is unused.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(error);
        }
    };
    let region = Region {
        buffer,
        memory,
        memory_type,
        address: 0,
        size,
        idle_since: memory::Stamp::default(),
    };
    // SAFETY: the memory is the buffer's type and size, and unbound.
    if let Err(result) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: nothing uses it.
        unsafe { region.destroy(core) };
        return Err(Error::Vulkan {
            call: "vkBindBufferMemory",
            result,
        });
    }
    let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the buffer is bound and of `SHADER_DEVICE_ADDRESS` usage.
    let address = unsafe { device.get_buffer_device_address(&address_info) };
    (core.spans).made(buffer, address, size, RangeKind::Preprocess);
    Ok(Region { address, ..region })
}

impl Device {
    /// `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`: a buffer of
    /// `max_command_count` plain, indexed, patch or indexed patch draw commands, of the kinds the
    /// descriptor's types name, one or several, its
    /// records in a Private block the runtime takes (the options' storage mode is not read: what
    /// the CPU encodes goes through an upload, [`IndirectRenderCommand`](crate::IndirectRenderCommand)). Its commands are
    /// reset, each drawing nothing, by copies from the device's template of its layout in the
    /// upload of the next commit, ahead of every command buffer committed after the call; its
    /// header is written there too.
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::Extension`] on a device
    /// with neither form of them, [`IndirectCommandsKind::CommandTypes`] for no type or a type past
    /// the four draws' (mesh draws, dispatches),
    /// [`IndirectCommandsKind::TessellationStages`] for patch draws alone on a device whose
    /// executions do not run the tessellation stages (a buffer of other draws too is refused at an
    /// execution of patches), [`IndirectCommandsKind::BindCount`] for more than 31 vertex or fragment
    /// buffers, [`IndirectCommandsKind::Capacity`] for a count of 0 or, on a device that runs
    /// generated commands, past its `maxIndirectSequenceCount`; [`Refusal::InScheduledHandler`];
    /// [`Error::Quiesced`]; what taking the records' block returns; [`Error::Vulkan`] where the
    /// upload's command buffer cannot be made.
    pub fn new_indirect_command_buffer(
        &self,
        descriptor: &IndirectCommandBufferDescriptor,
        max_command_count: u32,
    ) -> Result<IndirectCommandBuffer, Error> {
        indirect_command_buffer(self.core(), descriptor, max_command_count, None)
    }

    /// `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:` with the records at
    /// `offset` of `block`, a Private block the consumer took
    /// ([`Device::take_block`](Device::take_block),
    /// [`Device::take_block_replayed`](Device::take_block_replayed)): the buffer
    /// [`new_indirect_command_buffer`](Self::new_indirect_command_buffer) makes, at a place of the
    /// consumer's own, as [`Device::new_buffer`] places a buffer. Metal places no indirect command
    /// buffer. The records are
    /// [`indirect_command_buffer_size_and_align`](Self::indirect_command_buffer_size_and_align)'s
    /// bytes, and a buffer over them reads and writes them.
    ///
    /// A consumer that keeps a buffer across the end of its process keeps those bytes, once the
    /// work that wrote them completed. On the later device it takes the zeros
    /// ([`replay_indirect_command_zeros`](Self::replay_indirect_command_zeros)) and the block again
    /// at their addresses, makes the buffer with the same descriptor and count at the same offset,
    /// and copies the bytes back in a command buffer committed after the call, whose upload resets
    /// the commands. The commands then draw as they did, with a render pipeline state made again,
    /// where every buffer they name is at its address again: a command holds device addresses, and
    /// nothing else of the device that encoded it. The bytes mean the same to the same build alone
    /// ([`Device::replay_identity`]).
    ///
    /// Err: as [`new_indirect_command_buffer`](Self::new_indirect_command_buffer), but what taking
    /// a block returns; [`Error::NoSuchBlock`]; [`Refusal::PlacedBlock`] for a block that is not a
    /// Private block of the pool (a Shared, imported or exported one);
    /// [`Refusal::PlacedAlignment`] for an offset that is not a multiple of the alignment;
    /// [`Refusal::BufferPastBlock`] for records that leave the block.
    pub fn new_indirect_command_buffer_in(
        &self,
        descriptor: &IndirectCommandBufferDescriptor,
        max_command_count: u32,
        block: BlockId,
        offset: u64,
    ) -> Result<IndirectCommandBuffer, Error> {
        let place = Some((block, offset));
        indirect_command_buffer(self.core(), descriptor, max_command_count, place)
    }

    /// Nearest Metal counterpart: the `allocatedSize` of a buffer of
    /// `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`, before it is made. The
    /// bytes the records of `max_command_count` commands of `descriptor` take in a block
    /// ([`new_indirect_command_buffer_in`](Self::new_indirect_command_buffer_in)), on every device
    /// the same, and the alignment of their offset, 256. A block of that size holds them at offset
    /// 0. Nothing is made.
    ///
    /// Err: the [`Gap::IndirectCommandBuffers`] that
    /// [`new_indirect_command_buffer`](Self::new_indirect_command_buffer) answers for them.
    pub fn indirect_command_buffer_size_and_align(
        &self,
        descriptor: &IndirectCommandBufferDescriptor,
        max_command_count: u32,
    ) -> Result<SizeAndAlign, Error> {
        let (_, commands) = commands_of(self.core(), descriptor, max_command_count)?;
        let length = commands.layout.bytes(max_command_count);
        Ok(heap_buffer_size_and_align(length))
    }

    /// No Metal counterpart: what
    /// [`replay_indirect_command_zeros`](Self::replay_indirect_command_zeros) on a later device
    /// needs to take the device's zeros again at their address. Every indirect command buffer of
    /// the device names one Private block of 64 KiB of zeros for a slot no encoding bound, a nil
    /// buffer and a command that reads no index, so the bytes of its commands hold that address.
    /// `None` for a device that has no such zeros, as it made no indirect command buffer: nothing
    /// is made here, and there is nothing to take again.
    ///
    /// Err: [`Limit::NoCaptureReplay`](crate::Limit::NoCaptureReplay) on a device whose
    /// [`Device::buffer_device_address_capture_replay`] is false; [`Error::Quiesced`] once the
    /// device is torn down.
    pub fn indirect_command_zeros(&self) -> Result<Option<BlockCaptureInfo>, Error> {
        let core = self.core();
        crate::replay::enabled(core)?;
        let zeros = (core.indirect.as_ref()).and_then(|indirect| lock(&indirect.zeros).clone());
        zeros
            .map(|zeros| core.pool.capture_info(&zeros.memory))
            .transpose()
    }

    /// No Metal counterpart: takes the zeros `capture` describes, the
    /// [`indirect_command_zeros`](Self::indirect_command_zeros) of another device whose
    /// [`Device::replay_identity`] is `identity`, again at their address, for this device's
    /// indirect command buffers to name: made as [`Device::take_block_replayed`] makes a block
    /// again, with the consumer's other captured blocks and before anything else of the device,
    /// and zeroed in the upload of the next commit, ahead of every command buffer committed after
    /// the call.
    ///
    /// Err: [`Refusal::IndirectCommandZeros`] of [`ZerosRefused::Made`] where the device has its
    /// zeros already (its first indirect command buffer's, or an earlier call's), and of
    /// [`ZerosRefused::Capture`] for the capture of another block;
    /// [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::Extension`] on a device with
    /// neither form of them; [`Refusal::InScheduledHandler`]; what [`Device::take_block_replayed`]
    /// returns; [`Error::Vulkan`] where the upload's command buffer cannot be made.
    pub fn replay_indirect_command_zeros(
        &self,
        capture: BlockCaptureInfo,
        identity: &[u8],
    ) -> Result<(), Error> {
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        crate::command::not_in_scheduled_handler()?;
        crate::replay::check(core, &capture, false, identity)?;
        let indirect = indirect(core)?;
        let refuse = |cause| Err(Error::Refused(Refusal::IndirectCommandZeros { cause }));
        if (capture.class, capture.len) != (MemoryClass::Private, core.pool.block_len(ZEROS)) {
            return refuse(ZerosRefused::Capture);
        }
        if lock(&indirect.zeros).is_some() {
            return refuse(ZerosRefused::Made);
        }
        let memory =
            (core.pool).take_replayed(core, capture, core.max_block_len, Site::PrivateTake)?;
        let zeros = indirect.zeroed(core, memory)?;
        // Held to one thread's: a buffer made meanwhile names the zeros its thread took.
        let mut kept = lock(&indirect.zeros);
        if kept.is_some() {
            return refuse(ZerosRefused::Made);
        }
        *kept = Some(zeros);
        Ok(())
    }
}

/// The device's state for indirect command buffers.
///
/// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::Extension`].
fn indirect(core: &Core) -> Result<&Indirect, Error> {
    (core.indirect.as_ref()).ok_or(Error::Unsupported(Gap::IndirectCommandBuffers {
        kind: IndirectCommandsKind::Extension,
    }))
}

/// The kinds of draw of a buffer of `count` commands of `descriptor`, and how an execution reads
/// them.
///
/// Err: the [`Gap::IndirectCommandBuffers`] of a buffer the runtime does not make
/// ([`Device::new_indirect_command_buffer`]).
fn commands_of(
    core: &Core,
    descriptor: &IndirectCommandBufferDescriptor,
    count: u32,
) -> Result<(CommandDraws, Commands), Error> {
    let refuse = |kind| Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind }));
    let limits = &indirect(core)?.limits;
    let types = descriptor.command_types;
    let Some(draws) = CommandDraws::of(types) else {
        return refuse(IndirectCommandsKind::CommandTypes { types });
    };
    // A buffer whose every kind draws patches: no execution on the device draws it. One that
    // holds plain or indexed draws too is refused at an execution of patches.
    if draws.patches_alone() && !limits.tessellation_stages {
        return refuse(IndirectCommandsKind::TessellationStages);
    }
    let Some(layout) = IndirectDrawLayout::new(
        descriptor.max_vertex_buffer_bind_count,
        descriptor.max_fragment_buffer_bind_count,
    ) else {
        return refuse(IndirectCommandsKind::BindCount);
    };
    if count == 0 || count > limits.sequences {
        return refuse(IndirectCommandsKind::Capacity);
    }
    let commands = Commands {
        layout,
        inherits_buffers: descriptor.inherit_buffers,
    };
    Ok((draws, commands))
}

/// An indirect command buffer of `descriptor` and `max_command_count` commands, its records in a
/// block of its own, or where `place` names a Private block, `place`'s bytes into it.
///
/// Err: as [`Device::new_indirect_command_buffer_in`], or, with no `place`,
/// [`Device::new_indirect_command_buffer`].
fn indirect_command_buffer(
    core: &Arc<Core>,
    descriptor: &IndirectCommandBufferDescriptor,
    max_command_count: u32,
    place: Option<(BlockId, u64)>,
) -> Result<IndirectCommandBuffer, Error> {
    if core.closed() {
        return Err(Error::Quiesced);
    }
    crate::command::not_in_scheduled_handler()?;
    let (draws, commands) = commands_of(core, descriptor, max_command_count)?;
    let length = commands.layout.bytes(max_command_count);
    let records = match place {
        None => {
            let memory = core.take_memory(MemoryClass::Private, length, Site::PrivateTake)?;
            (Arc::new(Block::new(memory, Arc::clone(core))), 0)
        }
        Some((block, offset)) => {
            let records = core.object_place(MemoryClass::Private, block, offset, length)?;
            (records, offset)
        }
    };
    let states = [
        descriptor.inherit_pipeline_state,
        descriptor.support_dynamic_attribute_stride,
    ];
    command_buffer(core, records, (draws, commands, states), max_command_count)
}

/// The buffer of `capacity` commands of `draws`, which inherit the encoder's pipeline state where
/// `inherits` says so and bind vertex buffers with a stride where `strides` does, whose records of
/// `commands` lie at `offset` of `records`, a Private block that
/// holds them there: its header and reset commands are written in the next commit's upload.
///
/// Err: what making the template returns ([`Indirect::template`]); [`Error::Vulkan`] where the
/// upload's command buffer cannot be made.
fn command_buffer(
    core: &Arc<Core>,
    (records, offset): (Arc<Block>, u64),
    (draws, commands, [inherits, strides]): (CommandDraws, Commands, [bool; 2]),
    capacity: u32,
) -> Result<IndirectCommandBuffer, Error> {
    let indirect = indirect(core)?;
    let layout = commands.layout;
    let template = indirect.template(core, layout)?;
    let zeros = indirect.zeros(core)?.memory.address;
    let header = layout.header(capacity, zeros, zeros);
    core.counters.rise(Gauge::IndirectCommandBuffers);
    if !inherits {
        indirect.kept_states.fetch_add(1, Ordering::Relaxed);
    }
    let buffer = IndirectCommandBuffer {
        inner: Arc::new(IcbInner {
            core: Arc::clone(core),
            records,
            offset,
            nil: zeros,
            commands,
            draws,
            capacity,
            states: CommandStates::new(capacity, layout.vertex_slots(), inherits),
            strides,
        }),
    };
    indirect.encoded.forget(buffer.gpu_resource_id());
    let (source, destination, regions) = reset_regions(&template, &buffer, 0..capacity);
    let (_, base) = buffer.records();
    let end = offset + layout.bytes(capacity);
    let held = [
        Held::Block(Arc::clone(buffer.block())),
        Held::Block(Arc::clone(template.block())),
    ];
    let written = (&**buffer.block(), offset, end);
    core.work.write(core, written, held, |device, upload| {
        // SAFETY: the upload is recording; the header and every region lie in their blocks,
        // which it keeps. The barrier orders the template's own write, in this upload or an
        // earlier one, before the copies read it.
        unsafe {
            device.cmd_update_buffer(upload, destination, base, &header);
            record::barrier(device, upload, Reach::Commands);
            core.counters.count(Metric::UploadBarriers);
            device.cmd_copy_buffer(upload, source, destination, &regions);
        }
    })?;
    Ok(buffer)
}
