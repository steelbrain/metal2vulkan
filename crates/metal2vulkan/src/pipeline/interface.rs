//! `PipelineInterface`: what the consumer binds a pipeline by, and a Metal-reflection-shaped view
//! of it.
//!
//! Per stage and slot it states the argument kind, how the shader accesses it (proven, never
//! guessed), the buffer form and view the function selected, and the proven window.

use std::collections::BTreeMap;

use crate::metal;
use crate::pipeline::sym::{PushField, ResourceSlot, SampledType, SlotRef, SpecKey, Stage};
use crate::vk;

/// The interface of a pipeline.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipelineInterface {
    /// Every statically used Metal argument slot.
    #[cfg_attr(feature = "serde", serde(with = "crate::pipeline::serde_pairs"))]
    pub slots: BTreeMap<SlotRef, SlotInterface>,
    /// Each stage's push placement, in stage order: the push bytes and `ArgumentTable` contents the
    /// consumer writes.
    pub push: Vec<PushPlacement>,
    /// Some stage's function may reach an indirect command buffer
    /// (`StageInterface::reaches_command_buffers`): only such a pipeline can encode, reset or
    /// copy indirect commands; `false` is proven.
    #[cfg_attr(feature = "serde", serde(default))]
    pub reaches_command_buffers: bool,
    /// The stages whose function may write a texture (`StageInterface::writes_textures`), in the
    /// pipeline's stage order: a stage not listed writes no texture, which is proven.
    #[cfg_attr(feature = "serde", serde(default))]
    pub texture_writing_stages: Vec<Stage>,
    /// Some stage's function may read a resource through something other than its bound slots
    /// (`StageInterface::reads_unbound_resources`); `false` is proven of every function of the
    /// pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub reads_unbound_resources: bool,
    /// The stages whose function may read so, in the pipeline's stage order: a stage not listed
    /// reads through its bound slots alone, which is proven.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unbound_reading_stages: Vec<Stage>,
    /// Some stage's function may write a resource through something other than its bound slots
    /// (`StageInterface::writes_unbound_resources`); `false` is proven of every function of the
    /// pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub writes_unbound_resources: bool,
    /// Some stage's function may reach a texture through its storage image through something
    /// other than its bound slots (`StageInterface::unbound_storage_textures`); `false` is proven
    /// of every function of the pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unbound_storage_textures: bool,
    /// Some stage's function may write a texture through something other than its bound slots
    /// (`StageInterface::writes_unbound_textures`); `false` is proven of every function of the
    /// pipeline. An interface that does not state it writes them.
    #[cfg_attr(
        feature = "serde",
        serde(default = "crate::pipeline::interface::unproven")
    )]
    pub writes_unbound_textures: bool,
    /// Some stage's function may reach a resource through something other than its bound slots,
    /// for any use (`StageInterface::reaches_unbound_handles`); `false` is proven of every
    /// function of the pipeline. An interface that does not state it reaches beyond them.
    #[cfg_attr(
        feature = "serde",
        serde(default = "crate::pipeline::interface::unproven")
    )]
    pub reaches_unbound_handles: bool,
    /// Some stage's function writes memory another invocation or a later command can read
    /// (`StageInterface::writes_memory`): a store to a buffer or through a device address, a
    /// texture write, or an atomic update, in the entry or any function it calls. `false` is proven
    /// of every function of the pipeline: a compute pipeline's kernel without it has no effect a
    /// program can observe, so a dispatch of it may run nothing.
    #[cfg_attr(feature = "serde", serde(default))]
    pub writes_memory: bool,
    /// The samplers a pipeline state numbers for each of its Metal functions
    /// (`StageInterface::numbered_samplers`, [`NumberedSampler`]), each function's in Metal's
    /// order, the functions in the pipeline's stage order: what the runtime gives sampler
    /// resource IDs as Metal's pipeline creation does.
    #[cfg_attr(feature = "serde", serde(default))]
    pub numbered_samplers: Vec<(Stage, Vec<NumberedSampler>)>,
    /// The kernel's `[[stage_in]]` fetches, each as its function was compiled under it
    /// (`StageInterface::io`'s `stage_in`), in attribute order.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stage_in: Vec<crate::pipeline::stage_io::StageInFetch>,
    /// Some stage's function may read, sample or gather a `float` colour image through a handle
    /// (`StageInterface::handle_float_images`); `false` is proven of every function of the
    /// pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_float_images: bool,
    /// Some stage's function may write a texture as `float` or `half` through a handle
    /// (`StageInterface::handle_float_writes`); `false` is proven of every function of the
    /// pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_float_writes: bool,
    /// Some stage's function may read a texture buffer through a handle and applies no swizzle to it
    /// (`StageInterface::handle_texel_reads`); `false` is proven of every function of the
    /// pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_texel_reads: bool,
    /// Some stage's function may sample a colour texture through a sampler it reaches through a
    /// handle (`StageInterface::handle_samplers`); `false` is proven of every function of the
    /// pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_samplers: bool,
}

/// The value of a reach fact an interface does not state: unproven, so it holds.
#[cfg(feature = "serde")]
fn unproven() -> bool {
    true
}

/// What one Metal argument slot is and how the shader uses it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SlotInterface {
    Buffer(BufferSlot),
    Texture(TextureSlot),
    Sampler(SamplerSlot),
}

/// A buffer argument.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BufferSlot {
    /// What the module does to the buffer through the slot: the function's loads and stores, an
    /// atomic as both, and a read where a store merges a partial word through the sub-word
    /// store's two atomics, which read the word they modify.
    pub access: AccessSet,
    /// The byte window the shader can touch, relative to the bind offset.
    pub window: Window,
    /// How the function reaches the buffer.
    pub form: BufferForm,
    /// What the slot holds: a buffer, or a function table the function reads as a buffer of
    /// words. Metal binds each with its own call, and its API validation stops a dispatch whose
    /// slot holds the other kind.
    pub kind: BufferKind,
}

/// What a buffer slot holds: the function's parameter at its index in the AIR ABI (`air.buffer`,
/// `air.visible_function_table`, `air.intersection_function_table`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BufferKind {
    /// A buffer (`setBuffer:offset:atIndex:`).
    Buffer,
    /// A visible-function table (`setVisibleFunctionTable:atBufferIndex:`), read as the words of
    /// `pipeline::table`.
    VisibleFunctionTable,
    /// An intersection function table (`setIntersectionFunctionTable:atBufferIndex:`), read as
    /// its words.
    IntersectionFunctionTable,
}

/// A texture argument.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureSlot {
    /// The texture type the shader declares.
    pub texture_type: metal::TextureType,
    /// The numeric type the shader reads or writes.
    pub sampled_type: SampledType,
    /// A depth texture sampled with comparison.
    pub depth_compare: bool,
    pub access: TextureAccess,
    /// The function declares the slot `access::write` or `access::read_write`, so it reaches the
    /// bound texture through a storage image (a storage texel buffer for a texture buffer), whose
    /// view Vulkan requires to map each channel to itself: a read there takes no component
    /// mapping. `false` for a `sample` or `read` slot, which reaches a sampled image.
    #[cfg_attr(feature = "serde", serde(default))]
    pub storage: bool,
    /// The slot's storage image is declared with a format: a slot a texture atomic updates
    /// (`R32ui` or `R32i`), or one declared in its bound texture's format. Its reads and
    /// writes then take neither `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT` nor
    /// `…_WRITE_WITHOUT_FORMAT_BIT` of the bound view's format, which Vulkan asks only of an access
    /// declared without one (`VUID-vkCmdDispatch-OpTypeImage-07027` to `-07030`). `false` for a
    /// slot declared without a format, and for a `sample` or `read` slot.
    #[cfg_attr(feature = "serde", serde(default))]
    pub declared_format: bool,
    /// The slot is rows-capable: the texture bound to it may be reached as rows of its buffer
    /// (`PushField::TextureRows`) rather than through its image. Decided from the function's
    /// structure and the device's queries alone: a plain 2D slot (not an array, multisampled or
    /// depth texture) of a `float`, `int` or `uint` texel class, whose accesses are reads, writes
    /// and size and level-count queries only, never a sample, gather, comparison, texture atomic,
    /// read through a sampler, or read or write at a level other than the constant 0, which keeps
    /// its texels' own form (no converting storage class, extended range, RGBX channel, 4:2:2
    /// decode or two planes), and, where it is a `write` or `read_write` slot, which the device
    /// reads and writes as a storage texel buffer without a format where it does so (`false`
    /// for every other slot). Under
    /// [`LoweringInputs::texture_rows`](crate::pipeline::LoweringInputs::texture_rows) such a
    /// slot's reads, writes and width and height queries take the rows where the slot's pushed
    /// pitch is not 0 (`SpecKey::TextureRows`); an unbound slot's is 0.
    #[cfg_attr(feature = "serde", serde(default))]
    pub rows: bool,
}

/// How a texture is used (Metal `access::` qualifiers plus sampling).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureAccess {
    pub sample: bool,
    pub read: bool,
    pub write: bool,
}

impl TextureAccess {
    /// An access set from its three bits.
    pub fn new(sample: bool, read: bool, write: bool) -> TextureAccess {
        TextureAccess {
            sample,
            read,
            write,
        }
    }
}

/// A sampler argument.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplerSlot {
    /// The shader samples with depth comparison.
    pub compare: bool,
}

/// A sampler a pipeline state numbers for one of its functions, as Metal's does: each takes a plain
/// sampler resource ID (`gpuResourceID` of the sampler states made after it start past it) unless
/// an equal one of the device holds one. Measured on an Apple M4 (macOS 27.0.1) and an M3 Max
/// (macOS 26.7).
///
/// [`CompiledFunction::numbered_samplers`](crate::library::CompiledFunction::numbered_samplers)
/// lists a function's in Metal's order, and [`PipelineInterface::numbered_samplers`] each of a
/// pipeline's functions': its constexpr samplers in the reverse of the module's
/// `!air.sampler_states` order, then [`Read`] where it reads a texture, then [`Write`] where it
/// writes one.
///
/// [`Read`]: NumberedSampler::Read
/// [`Write`]: NumberedSampler::Write
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NumberedSampler {
    /// A constexpr sampler the specialized function samples, gathers or queries a level of
    /// texture through, by its canonical AIR state words (as `SamplerRef::Constexpr` names it):
    /// two of equal state are one.
    Constexpr([u64; 2]),
    /// The sampler of a texture `read`: the specialized function reads a texel of a texture of
    /// any type (a texture buffer's, a depth texture's, a multisampled one's), through an
    /// argument, an argument buffer or any handle. A size query, an atomic, or a texture argument
    /// the function never reads takes none.
    Read,
    /// The sampler of a texture `write`: the specialized function writes a texel of a texture of
    /// any type (a texture buffer's too).
    Write,
}

/// Which memory operations the shader performs on a resource. `Unused` is both false.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AccessSet {
    pub read: bool,
    pub write: bool,
}

impl AccessSet {
    /// Neither read nor written.
    pub const UNUSED: AccessSet = AccessSet {
        read: false,
        write: false,
    };
    /// Read only.
    pub const READ: AccessSet = AccessSet {
        read: true,
        write: false,
    };
    /// Written only.
    pub const WRITE: AccessSet = AccessSet {
        read: false,
        write: true,
    };
    /// Read and written.
    pub const READ_WRITE: AccessSet = AccessSet {
        read: true,
        write: true,
    };
}

/// The proven byte window of a buffer slot, relative to its bind offset.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Window {
    /// `[start, start + len)`; `start` may be negative.
    Bounded { start: i64, len: u64 },
    /// Anywhere from the bind offset to the end of the allocation (always the case when the shader
    /// has a dynamic root).
    Whole,
}

/// How a function reaches a buffer slot.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BufferForm {
    /// Through its storage buffer descriptor.
    Descriptor,
    /// Through a buffer device address; the bound buffer needs a device address.
    Psb,
}

/// How a compiled function fetches one attribute it reads
/// ([`CompiledFunction::attribute_fetches`](crate::library::CompiledFunction::attribute_fetches)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AttributeFetch {
    /// Fixed-function vertex input: the pipeline's vertex input state fetches it.
    FixedFunction,
    /// In the shader, from the buffer at Metal index `buffer_index`.
    Pulled { buffer_index: u32 },
}

/// The interface of one compiled function: what link and the consumer need without the module's
/// words.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageInterface {
    pub stage: Stage,
    /// Every statically used Metal argument slot of the function.
    #[cfg_attr(feature = "serde", serde(with = "crate::pipeline::serde_pairs"))]
    pub slots: BTreeMap<SlotRef, SlotInterface>,
    /// Where each push field lives: the stage's push range and `ArgumentTable` layout.
    pub push: PushPlacement,
    /// Every descriptor binding symbol the module declares, synthetic ones included, with the
    /// descriptor it needs; sorted by symbol (the link contract).
    pub descriptors: Vec<StageDescriptor>,
    /// Every specialization constant the module declares, sorted by key.
    pub spec: Vec<StageSpec>,
    /// The stage-IO interface (vertex and fragment functions; empty for kernels): what every
    /// `Location` key of the module is, and every vertex attribute the function reads with the
    /// fetch it was compiled under. It is the one contract link numbers locations and derives
    /// vertex input from.
    pub io: crate::pipeline::stage_io::StageIo,
    /// A post-tessellation vertex function's evaluation stage: the module is a
    /// `TessellationEvaluation` entry, bound through the vertex argument table as Metal binds it.
    pub tessellation: Option<TessellationStage>,
    /// The function writes memory another invocation or a later command can read: it stores to
    /// a buffer or a texture, or updates one atomically (`spirv::requirements::writes_memory`).
    /// Metal runs a multisampled fragment function with such a side effect once per covered
    /// sample.
    #[cfg_attr(feature = "serde", serde(default))]
    pub writes_memory: bool,
    /// An object or mesh function's payload arena's bytes (`memory::arena::payload_bytes` of its
    /// `[[payload]]` parameter's `air.arg_type_size`, a mesh function's at least
    /// `LoweringInputs::object_payload`), which its accesses of the payload read and write; `None`
    /// for a function without a payload. Link holds a mesh function's to at least its pipeline's
    /// object function's (`NeedsInput(ObjectPayload)`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub payload: Option<u32>,
    /// A mesh function's declared vertices and primitives and what its built-in outputs take at
    /// each, which link holds its outputs' memory to the device's by; `None` for any other stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub mesh_outputs: Option<MeshOutputShape>,
    /// The function may reach an indirect command buffer, of the entry its function constants
    /// specialized (a constant that gates an argument or a path off leaves it out); `false` only
    /// where the function provably touches none. It is `true` where the function takes one
    /// (`air.command_buffer`), as an argument or as a member of a buffer it takes at any depth of
    /// the buffer's argument-buffer layouts, whatever the body does with it; and where the body
    /// calls an indirect-command operation on any pointer, a command buffer the metadata names or
    /// one the body casts from other bytes, loads from a member no layout describes, or makes
    /// from an integer (Metal gives a command buffer's records no address, so an operation is the
    /// only way to them), or makes a call it cannot see into (`Entry::may_encode_indirect_commands`
    /// of `metal2vulkan-air`). Only such a function can encode, reset or copy indirect commands.
    #[cfg_attr(feature = "serde", serde(default))]
    pub reaches_command_buffers: bool,
    /// The function may write a texture, of the entry its function constants specialized;
    /// `false` only where the function provably writes none. It is `true` where the function
    /// takes a texture declared `access::write` or `access::read_write`, as an argument or as a
    /// member of a buffer it takes at any depth of the buffer's argument-buffer layouts,
    /// whatever the body does with it; and where the body calls a texture operation that stores
    /// a texel (a `write`, an imageblock slice written to a texture, or an atomic other than a
    /// load) through any handle, an argument buffer's, a heap's or a resource ID included, or
    /// makes a call it cannot see into (`Entry::may_write_textures` of `metal2vulkan-air`).
    /// Color attachment outputs, imageblock and tile stores, and stores to the bytes of a
    /// buffer a texture views are not texture writes.
    #[cfg_attr(feature = "serde", serde(default))]
    pub writes_textures: bool,
    /// The function may read a resource through something other than its bound slots, of the
    /// entry its function constants specialized; `false` only where it provably reads none so.
    /// A bound slot is a buffer, texture or sampler argument, an element of a buffer-table
    /// argument, or the words of an argument buffer bound at a buffer index. A read is through
    /// something else where its pointer or texture may come from memory or an integer (an
    /// argument buffer's buffers and textures, an address stored in a buffer, a resource ID), or
    /// from an intrinsic call; an indirect command buffer's operations, ray tracing, and a call
    /// the entry cannot see into count too. Metal requires such resources to be declared with
    /// `useResource` or `useHeap`. Texture queries and null tests read no texel.
    #[cfg_attr(feature = "serde", serde(default))]
    pub reads_unbound_resources: bool,
    /// The function may write a resource through something other than its bound slots, as
    /// [`reads_unbound_resources`](Self::reads_unbound_resources) states for reads: a store, an
    /// atomic, a texture write or atomic, or a copy into one. `false` is proven.
    #[cfg_attr(feature = "serde", serde(default))]
    pub writes_unbound_resources: bool,
    /// The function may reach a texture through its storage image through something other than
    /// its bound slots, as [`reads_unbound_resources`](Self::reads_unbound_resources) states for
    /// reads (an argument buffer's texture, a resource ID): a texture write or atomic, or a read
    /// the operation does not declare `access::sample` or `access::read` (`access::write`,
    /// `access::read_write`, or none declared). An intersection and a call the entry cannot see
    /// into count too. `false` is proven.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unbound_storage_textures: bool,
    /// The function may write a texture through something other than its bound slots, as
    /// [`writes_unbound_resources`](Self::writes_unbound_resources) states for every resource: a
    /// texture write, an imageblock slice written to a texture, or a texture atomic other than a
    /// load. An intersection and a call the entry cannot see into count too. A read through a handle
    /// declared `access::read_write` is none, and neither is the declaration: narrower than
    /// [`writes_textures`](Self::writes_textures) and
    /// [`unbound_storage_textures`](Self::unbound_storage_textures). `false` is proven; an
    /// interface that does not state it writes them.
    #[cfg_attr(
        feature = "serde",
        serde(default = "crate::pipeline::interface::unproven")
    )]
    pub writes_unbound_textures: bool,
    /// The function may reach a resource through something other than its bound slots, for any
    /// use, of the entry its function constants specialized; `false` only where its IR proves
    /// that no operation takes a resource's handle (a texture, a sampler, an acceleration
    /// structure, a function table, an indirect command buffer or a state it holds) or a device or
    /// constant pointer that may come from memory, an integer or a call. Wider than
    /// [`reads_unbound_resources`](Self::reads_unbound_resources): a query, a null test, a fence
    /// and a level-of-detail calculation through such a handle count. The read sampler is the one
    /// call whose handle names none. An indirect command buffer's operations, ray tracing, a call
    /// the entry cannot see into and a value the analysis cannot follow count too. A runtime holds
    /// back each release made while a command buffer of a function with it is in flight until that
    /// command buffer retires; for a function without it, only the objects its encoder calls
    /// named. An interface that does not state it reaches beyond its slots.
    #[cfg_attr(
        feature = "serde",
        serde(default = "crate::pipeline::interface::unproven")
    )]
    pub reaches_unbound_handles: bool,
    /// The samplers a pipeline state of the function numbers for it, of the entry its function
    /// constants specialized, in Metal's order ([`NumberedSampler`]): the runtime gives each a
    /// sampler resource ID as Metal's pipeline creation does.
    #[cfg_attr(feature = "serde", serde(default))]
    pub numbered_samplers: Vec<NumberedSampler>,
    /// A fragment function's texture slots whose every texel read is at the fragment's own pixel,
    /// sorted: an `OpImageFetch` at level 0, with no offset, of a single-sampled, non-arrayed 2D
    /// image, at Metal's saturating `uint2` of `[[position]]`'s x and y (`read(uint2(p.xy))`),
    /// clamped into the image or not. On a framebuffer below `2^24` pixels a side, such a slot's
    /// reads lie inside the rectangle bounding the draw's scissors, a pixel wider each way for
    /// its helper invocations, clamped as the coordinate is. Empty for every other stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub own_pixel_textures: Vec<u32>,
    /// A fragment function's colour attachments whose `[[color(n)]]` reads take the input
    /// attachment of their colour where bit 31 of the pushed word is set
    /// (`LoweringInputs::input_attachments`), sorted. Empty for every other stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub in_place_colors: Vec<u32>,
    /// A fragment function's texture slots read only at the fragment's own pixel
    /// ([`own_pixel_textures`](Self::own_pixel_textures)) whose texel reads take the input
    /// attachment of the colour their resource ID's in-place word names
    /// (`LoweringInputs::input_attachments`, `docs/RESOURCE-ID.md`), sorted. Empty for every other
    /// stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub in_place_textures: Vec<u32>,
    /// The private memory a thread of the function keeps, in bytes: its `thread` variables and
    /// arrays a run-time index reaches, its call stacks, and the constants it holds per thread so
    /// (`ProfileFields::function_storage` holds it). What
    /// `PrecisionNote::FunctionStorageAssumed`'s announcement names.
    #[cfg_attr(feature = "serde", serde(default))]
    pub private_bytes: u64,
    /// The function may read, sample or gather a `float` colour image through a handle (an
    /// argument buffer's texture, a resource ID) without a comparison; `false` only where it
    /// provably does not. A texture of `GBGR422` or `BGRG422` reached so reads Metal's decoded
    /// texels only in the function lowered under
    /// [`LoweringInputs::chroma_handles`](crate::pipeline::LoweringInputs::chroma_handles), and a
    /// texture held as its planes reads its converted texels only in the function lowered under
    /// [`LoweringInputs::two_plane_handles`](crate::pipeline::LoweringInputs::two_plane_handles), and
    /// one of `BGR10_XR_sRGB` its decoded colours only in the function lowered under
    /// [`LoweringInputs::xr_srgb_handles`](crate::pipeline::LoweringInputs::xr_srgb_handles), and
    /// a linear `R10Unorm_X6` or `RG10Unorm_X12` one its codes' values only in the function lowered
    /// under [`LoweringInputs::padded_handles`](crate::pipeline::LoweringInputs::padded_handles).
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_float_images: bool,
    /// The function may write a texture (no texture buffer) as `float` or `half` through a handle;
    /// `false` only where it provably does not. A linear `R10Unorm_X6` or `RG10Unorm_X12` texture
    /// written so stores its codes only in the function lowered under
    /// [`LoweringInputs::padded_handles`](crate::pipeline::LoweringInputs::padded_handles), and one
    /// stored through a view of another format its texels only in the function lowered under
    /// [`LoweringInputs::alias_handles`](crate::pipeline::LoweringInputs::alias_handles).
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_float_writes: bool,
    /// The function may read a texture buffer through a handle and applies no swizzle to it;
    /// `false` where it provably does not, and under
    /// [`LoweringInputs::texel_swizzles`](crate::pipeline::LoweringInputs::texel_swizzles), which
    /// has every such read look its texture buffer's up.
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_texel_reads: bool,
    /// The function may sample or gather a `float` colour texture, no cube, through a sampler it
    /// reaches through a handle (an argument buffer's sampler, a resource ID); `false` only where
    /// it provably does not. Where such a sampler reads a border and the texture is of an
    /// extended-range format, the function reads that border as Metal does only lowered under
    /// [`LoweringInputs::extended_borders`](crate::pipeline::LoweringInputs::extended_borders).
    #[cfg_attr(feature = "serde", serde(default))]
    pub handle_samplers: bool,
}

/// What a tessellation evaluation module (a post-tessellation vertex function) needs of the
/// pipeline's control stage: its patch domain and Metal's control points per patch. It reads the
/// patch index and the instance as `uint` patch inputs at
/// [`TessellationStage::PATCH_INDEX_LOCATION`] and [`TessellationStage::INSTANCE_LOCATION`],
/// on a profile with `shaderDrawParameters` the base instance at
/// [`TessellationStage::BASE_INSTANCE_LOCATION`], and, where it writes the primitive ID's
/// varying, the patch's position at [`TessellationStage::PATCH_POSITION_LOCATION`], and under
/// `LoweringInputs::indirect_records` the patch's command at
/// [`TessellationStage::COMMAND_LOCATION`], and, where the function states no count of control
/// points and reads it, the draw's at [`TessellationStage::CONTROL_POINT_COUNT_LOCATION`], which the
/// control stage writes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TessellationStage {
    pub domain: PatchDomain,
    /// `[[patch(_, N)]]`: the control points of each patch the function reads (0 when the
    /// function does not state it: the draw's `numberOfPatchControlPoints`, which the control stage
    /// reads at `PushField::PatchControlPoints`).
    pub control_points: u32,
}

impl TessellationStage {
    /// The patch input holding Metal's patch index (`[[patch_id]]`).
    pub const PATCH_INDEX_LOCATION: u32 = 0;
    /// The patch input holding Metal's instance index (`[[instance_id]]`).
    pub const INSTANCE_LOCATION: u32 = 1;
    /// The patch input holding the draw's base instance (`[[base_instance]]`), on a profile with
    /// `shaderDrawParameters`.
    pub const BASE_INSTANCE_LOCATION: u32 = 2;
    /// The patch input holding the patch's position in its draw (`patchStart` plus its index in
    /// the draw), which a fragment function's `[[primitive_id]]` behind the function is: Metal's
    /// patch index there is the patch index buffer's word at the position, where the draw has
    /// one.
    pub const PATCH_POSITION_LOCATION: u32 = 3;
    /// The patch input holding the element of each of the patch's control points: a `uvec4` array
    /// of `ceil(N / 4)` elements, control point `k`'s element in component `k % 4` of element `k /
    /// 4`, from this location on. `N` is Metal's most, 32, where the function states no count: the
    /// elements past the draw's count are its last control point's.
    pub const CONTROL_POINT_LOCATION: u32 = 4;
    /// The patch input holding the indirect command the patch's draw is, its index in its buffer,
    /// under `LoweringInputs::indirect_records`: past the most control points'
    /// elements (Metal's 32).
    pub const COMMAND_LOCATION: u32 = 12;
    /// The patch input holding the draw's count of control points a patch, of a function that
    /// states none.
    pub const CONTROL_POINT_COUNT_LOCATION: u32 = 13;

    /// The evaluation stage of a `domain` patch of `control_points` control points.
    pub fn new(domain: PatchDomain, control_points: u32) -> TessellationStage {
        TessellationStage {
            domain,
            control_points,
        }
    }
}

/// The patch type of a post-tessellation vertex function (`[[patch(triangle|quad, N)]]`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PatchDomain {
    /// `[[patch(triangle, N)]]`.
    Triangle,
    /// `[[patch(quad, N)]]`.
    Quad,
}

impl StageInterface {
    /// The Vulkan stage of the module: the evaluation stage for a post-tessellation vertex
    /// function, else the Metal stage's.
    pub fn vk_stage(&self) -> vk::ShaderStage {
        match self.tessellation {
            Some(_) => vk::ShaderStage::TESSELLATION_EVALUATION,
            None => crate::device::derive::vk_stage(self.stage),
        }
    }

    /// Whether the module declares specialization constant `key`.
    #[cfg(test)]
    pub fn declares_spec(&self, key: SpecKey) -> bool {
        self.spec.iter().any(|s| s.key == key)
    }

    /// The function is a vertex function with a `[[point_size]]` output that the module writes
    /// (its `PointSize` builtin, not the 1.0 the module writes for a function without one). Metal
    /// refuses such a function in a render pipeline whose input primitive topology class is line or
    /// triangle (measured on an M3 Max and an M4). A post-tessellation vertex function's point size
    /// sizes nothing and is dropped, so it answers `false`.
    pub fn writes_point_size(&self) -> bool {
        self.io
            .builtins
            .contains(&crate::pipeline::stage_io::StageBuiltin::PointSize { default: false })
    }
}

/// What a mesh function's output memory is counted from, beside the locations link gives its user
/// outputs (`StageInterface::mesh_outputs`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeshOutputShape {
    /// The vertices the module declares, the mesh type's `NV`.
    pub vertices: u32,
    /// The primitives the module declares, the mesh type's `NP`.
    pub primitives: u32,
    /// The locations its built-in outputs take at each vertex (position, point size, clip
    /// distances).
    pub vertex_builtins: u32,
    /// The locations its built-in outputs take at each primitive (whether it is culled, its ID,
    /// its render target slice and viewport), its indices apart.
    pub primitive_builtins: u32,
}

/// One descriptor binding a function's module declares: link numbers it in set 0 and lists it in
/// the `PipelineLayout` with exactly this type and count.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageDescriptor {
    pub slot: ResourceSlot,
    pub ty: vk::DescriptorType,
    /// Descriptor array size (1 for a single descriptor; 0 for a set-1 heap array, whose size
    /// link sets).
    pub count: u32,
}

impl StageDescriptor {
    /// A descriptor of `ty` and `count` for `slot`.
    pub fn new(slot: ResourceSlot, ty: vk::DescriptorType, count: u32) -> StageDescriptor {
        StageDescriptor { slot, ty, count }
    }
}

/// One specialization constant a function's module declares.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageSpec {
    pub key: SpecKey,
    /// Size in bytes of the `VkSpecializationMapEntry` (4 for `bool` and 32-bit scalars).
    pub size: u32,
    /// The module's default value, as its low bytes.
    pub default: u64,
}

impl StageSpec {
    /// A constant `key` of `size` bytes with `default`.
    pub fn new(key: SpecKey, size: u32, default: u64) -> StageSpec {
        StageSpec { key, size, default }
    }
}

/// The push placement of one function: each field's location in the stage's push window or its
/// `ArgumentTable`, in the fixed kind order.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PushPlacement {
    pub stage: Stage,
    /// Every field, in placement order.
    pub fields: Vec<PlacedField>,
    /// `(offset, size)` of the stage's push-constant range, when any field is pushed. The offset
    /// is the stage window's start: a kernel's 0, a vertex function's 0 (24 for a
    /// post-tessellation function, past its pipeline's control stage's range), a fragment
    /// function's `LoweringInputs::push_base`.
    pub push_range: Option<(u32, u32)>,
    /// Byte size of the stage's `ArgumentTable` uniform buffer (a multiple of 16); 0 without one.
    /// Under the identity domains it is the size of the parameter block at
    /// `PushField::ArgumentTableAddress`, which no descriptor binds.
    pub argument_table_size: u32,
    /// On `Device::from_queries`' profile, where a stage whose pushed fields include no tail kind
    /// reads its tail word (`PushField::TailWord`, 4 bytes at this offset, 24 bytes or more above
    /// its fields, with which `push_range` ends): the consumer pushes it zero with the fields.
    /// `None` for any other stage, and on any other profile.
    #[cfg_attr(feature = "serde", serde(default))]
    pub tail_word: Option<u32>,
}

/// One placed push field.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlacedField {
    pub field: PushField,
    pub loc: PushLoc,
    /// Size in bytes.
    pub size: u32,
}

/// Where a push field lives.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PushLoc {
    /// At this byte offset of the push-constant block (absolute, inside the stage window).
    Push { offset: u32 },
    /// At this byte offset of the stage's `ArgumentTable` uniform buffer; under the identity
    /// domains, of the parameter block at `PushField::ArgumentTableAddress`.
    ArgumentTable { offset: u32 },
}
