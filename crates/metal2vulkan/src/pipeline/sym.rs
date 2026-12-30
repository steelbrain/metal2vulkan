//! Link symbols: resource slots, specialization keys, varyings, push fields.
//!
//! A `TypedModule` refers to every number that link assigns (descriptor set and binding,
//! `Location`/`Component`, `SpecId`) through these typed symbols. The serializer records one
//! relocation per [`Symbol`], and `relocate` writes only those literals. [`PushField`] is a
//! placement key chosen per function in `select`, not a link symbol.

use crate::vk;

/// A Metal shader stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Stage {
    Vertex,
    Fragment,
    Kernel,
    /// An object function, a mesh render pipeline's first stage (`TaskEXT`).
    Object,
    /// A mesh function, a mesh render pipeline's geometry stage (`MeshEXT`).
    Mesh,
}

impl Stage {
    /// Whether the stage's threads run in workgroups: a kernel's, an object function's or a mesh
    /// function's threadgroup, whose threads share its threadgroup memory and meet at its
    /// barriers (`Workgroup` scope). A render stage's threadgroup memory is its tile's.
    pub(crate) fn has_workgroup(self) -> bool {
        matches!(self, Stage::Kernel | Stage::Object | Stage::Mesh)
    }
}

/// A grid or threadgroup axis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Axis {
    X,
    Y,
    Z,
}

/// The Metal argument table a slot belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SlotClass {
    /// `[[buffer(n)]]`, n < 31; a kernel of OpenCL mode
    /// (`ComputePipelineDescriptor::open_cl_mode_enabled`) takes n < 1027.
    Buffer,
    /// `[[texture(n)]]`, n < 128.
    Texture,
    /// `[[sampler(n)]]`, n < 16.
    Sampler,
}

/// A Metal argument slot of one stage: the unit the consumer binds and runtime facts name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SlotRef {
    pub stage: Stage,
    pub class: SlotClass,
    pub index: u32,
}

/// Dimensionality of an image handle class.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
    Buffer,
}

/// Numeric type an image returns or accepts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SampledType {
    Float,
    Sint,
    Uint,
    /// Metal's `ulong` texel: one unsigned 64-bit integer per texel, its low word in R and its high
    /// word in G of an `RG32Uint` texture, the only format Metal binds to a `ulong` texture
    /// parameter.
    Uint64,
}

/// Whether an image is sampled or used as a storage image.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ImageAccess {
    Sampled,
    Storage,
}

/// The storage format class of an image handle class.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StorageFormatClass {
    /// A sampled image: no storage format.
    NotStorage,
    /// A storage image declared with format `Unknown` (formatless).
    Unknown,
    /// A storage image declared with this format.
    Format(vk::Format),
}

/// The image part of a [`HandleClass`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImageHandleClass {
    pub dim: ImageDim,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled_type: SampledType,
    pub depth_compare: bool,
    pub access: ImageAccess,
    pub format: StorageFormatClass,
}

/// One runtime array of the set-1 heap: a fixed enumeration of dimension × sampled type ×
/// sampled/storage × storage format class, plus samplers by their use: an argument buffer's sampler
/// made for a sample with comparison or without, of an integer texture or not, and sampling a cube
/// with explicit gradients in the isotropic form or not (for which the sampler is made isotropic),
/// as a combined binding's runtime sampler is made for its use (`CombinedSampler`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HandleClass {
    Image(ImageHandleClass),
    /// The second-plane array of an image class (set 2's binding 0,
    /// `pipeline::SECOND_PLANE_SET`): the second planes of the textures whose format Metal holds
    /// in two planes, each at its texture's index, where the device holds the array
    /// (`DeviceProfile::second_planes`).
    SecondPlane(ImageHandleClass),
    Sampler {
        compare: bool,
        integer: bool,
    },
    /// The samplers of another border colour
    /// ([`SamplerUse::with_other_border`](crate::metal::sampler::SamplerUse::with_other_border)),
    /// each at its plain sampler's index.
    BorderSampler,
    /// The visible-function tables an argument buffer names, whose resource IDs are their words'
    /// device addresses: the class of a pointer to one, which no array holds.
    FunctionTable,
}

impl HandleClass {
    /// The sampler heap class of use `use_`.
    pub fn sampler(use_: crate::metal::sampler::SamplerUse) -> HandleClass {
        match use_.other_border {
            true => HandleClass::BorderSampler,
            false => HandleClass::Sampler {
                compare: use_.compare,
                integer: use_.integer_texture,
            },
        }
    }

    /// The sampler use of a sampler class, `None` for an image class.
    pub fn sampler_use(self) -> Option<crate::metal::sampler::SamplerUse> {
        match self {
            HandleClass::Sampler { compare, integer } => {
                Some(crate::metal::sampler::SamplerUse::new(compare, integer))
            }
            HandleClass::BorderSampler => {
                Some(crate::metal::sampler::SamplerUse::with_other_border())
            }
            HandleClass::Image(_) | HandleClass::SecondPlane(_) | HandleClass::FunctionTable => {
                None
            }
        }
    }
}

/// What kind of resource a [`ResourceSlot`] names.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResourceKind {
    Buffer,
    Heap(HandleClass),
    /// The acceleration structure bound at the stage's `[[buffer(n)]]` slot
    /// `ResourceSlot::index`, which holds structures of this level.
    AccelerationStructure(AccelerationStructureLevel),
    /// A fragment function's input attachment of this colour index, the colour attachment its
    /// render pass object takes as the input attachment of the same index
    /// (`LoweringInputs::input_attachments`): binding `c` of `pipeline::INPUT_ATTACHMENT_SET`.
    InputAttachment(u32),
}

/// What a bound acceleration structure holds: the consumer binds a top-level structure, so a
/// primitive structure is bound through a one-instance top-level structure over it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AccelerationStructureLevel {
    /// `primitive_acceleration_structure`: geometry.
    Primitive,
    /// `instance_acceleration_structure`: instances of acceleration structures, primitive ones
    /// or, under a multi-level intersector, instance ones. A Vulkan top-level structure holds one
    /// level of instances, so the consumer builds instances of primitive structures only.
    Instance,
}

/// The sampler half of a combined image sampler.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerRef {
    /// The runtime sampler bound at `[[sampler(n)]]` of the same stage.
    Slot(u32),
    /// A constexpr sampler, by its canonical AIR state words (`air::abi::SamplerState`, bit 63 of
    /// the first word clear): link bakes it into the layout as an immutable sampler.
    Constexpr([u64; 2]),
}

/// How a combined image sampler samples: its sampler, and the use facts that change or check the
/// `VkSampler` (`metal::sampler::SamplerUse`): depth comparison, which is static in AIR, and
/// whether the texture is an integer one (integer border colors).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CombinedSampler {
    pub sampler: SamplerRef,
    /// The shader samples with depth comparison through this binding.
    pub compare: bool,
    /// The texture's sampled type is an integer type.
    pub integer: bool,
}

impl CombinedSampler {
    /// Sampler `sampler` used with `compare` on a texture that is `integer` or not, in normalized
    /// coordinates.
    pub fn new(sampler: SamplerRef, compare: bool, integer: bool) -> CombinedSampler {
        CombinedSampler {
            sampler,
            compare,
            integer,
        }
    }

    /// The use the consumer makes the `VkSampler` for.
    pub fn sampler_use(&self) -> crate::metal::sampler::SamplerUse {
        crate::metal::sampler::SamplerUse::new(self.compare, self.integer)
    }

    /// The device's sampler of a constexpr sampler in this use: the immutable sampler link bakes
    /// into the binding's layout, and under the identity domains the sampler the consumer makes
    /// for `PushField::ConstexprSampler`. Metal compiles a constexpr sampler into the function;
    /// this is the `MTLSamplerDescriptor` of the same state through `metal::sampler::vk_sampler`,
    /// with the sampler's own LOD bias as its `mipLodBias`. `None` for a runtime sampler's slot.
    /// It refuses only what translation for the same profile refused first.
    pub fn constexpr_sampler(
        &self,
        profile: &crate::device::DeviceProfile,
    ) -> Result<Option<vk::SamplerDesc>, crate::error::Error> {
        match self.sampler {
            SamplerRef::Constexpr(words) => {
                crate::lower::sampler::constexpr_desc(words, self.sampler_use(), profile).map(Some)
            }
            SamplerRef::Slot(_) => Ok(None),
        }
    }

    /// The device's sampler of another border colour a constexpr sampler in this use has beside
    /// its own, at the same index (`HandleClass::BorderSampler`): of a plain use alone, `None` for
    /// any other and for a runtime sampler's slot. Refusals are
    /// [`constexpr_sampler`](Self::constexpr_sampler)'s.
    pub fn constexpr_border_sampler(
        &self,
        profile: &crate::device::DeviceProfile,
    ) -> Result<Option<vk::SamplerDesc>, crate::error::Error> {
        match self.sampler {
            SamplerRef::Constexpr(words) if !self.compare && !self.integer => {
                let use_ = crate::metal::sampler::SamplerUse::with_other_border();
                crate::lower::sampler::constexpr_desc(words, use_, profile).map(Some)
            }
            SamplerRef::Constexpr(_) | SamplerRef::Slot(_) => Ok(None),
        }
    }
}

/// A descriptor binding symbol: link assigns its set and binding number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResourceSlot {
    pub stage: Stage,
    pub kind: ResourceKind,
    pub index: u32,
}

/// The AIR user key of a stage-interface element (`air.arg_name` / `user(...)` ABI metadata).
///
/// Metal links vertex outputs to fragment inputs by this key; it is ABI data, compared only for
/// equality and ordering, never interpreted.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AirUserKey(pub Box<[u8]>);

/// A varying symbol: link assigns its `Location` and `Component`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VaryingKey(pub AirUserKey);

/// A specialization-constant symbol: link assigns its `SpecId`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpecKey {
    /// Metal threads per threadgroup on one axis (`sx`, `sy`, `sz`).
    LocalSize(Axis),
    /// `sn = sx·sy·sz`, the flattened Vulkan workgroup width.
    FlatLocalSize,
    /// Boolean: the dispatch takes grid and region base from push fields.
    MultiRegion,
    /// Length of threadgroup-memory argument `i` (`setThreadgroupMemoryLength`).
    TgLength(u32),
    /// Rasterization sample count.
    SampleCount,
    /// The render encoder's vertex amplification count (`setVertexAmplificationCount:`, default
    /// 1): Metal's `[[amplification_count]]`. A Vulkan pipeline is created per view mask, so the
    /// count is fixed with it.
    AmplificationCount,
    /// The compute encoder's imageblock width (`setImageblockWidth:height:`, default 0).
    ImageblockWidth,
    /// The compute encoder's imageblock height (`setImageblockWidth:height:`, default 0).
    ImageblockHeight,
    /// An object function's threads per threadgroup on one axis (`threadsPerObjectThreadgroup`):
    /// its `LocalSize`, a key of its own so that a mesh render pipeline's object and mesh
    /// threadgroups take separate sizes.
    ObjectLocalSize(Axis),
    /// An object function's `FlatLocalSize`.
    ObjectFlatLocalSize,
    /// An object function's `MultiRegion`.
    ObjectMultiRegion,
    /// Boolean: the kernel's threadgroup runs as one row (default false). Its workgroup is then
    /// `(sx·sy·sz, 1, 1)` (its [`WorkgroupSize`](SpecKey::WorkgroupSize) constants), and its
    /// position in the threadgroup is its `LocalInvocationIndex`
    /// unflattened over `(sx, sy, sz)`, `x` fastest, which is Metal's order, so its linear index
    /// and every other builtin keep their values. Declared on `Device::from_queries`' profile by
    /// a kernel whose workgroup is its threadgroup (`LocalSizeForm::Spec`), so a threadgroup
    /// deeper than [`DEEP_THREADGROUP`](crate::pipeline::DEEP_THREADGROUP) runs within every
    /// device's `maxComputeWorkGroupSize`; where it is false the workgroup is `(sx, sy, sz)` and
    /// the pipeline is the one the kernel makes without it.
    DeepThreadgroup,
    /// A kernel's Vulkan workgroup size on one axis, where it declares
    /// [`DeepThreadgroup`](SpecKey::DeepThreadgroup) (default the axis's `LocalSize` default):
    /// the threadgroup's own size, or `(sx·sy·sz, 1, 1)` where `DeepThreadgroup` is true, as
    /// [`threadgroup_constants`](crate::pipeline::threadgroup_constants) answers for the
    /// threadgroup with its other keys. Each
    /// part of the module's `WorkgroupSize` is such a plain constant, never an
    /// `OpSpecConstantOp`: the size a driver reads from the composite's parts as declared is the
    /// one the body computes with.
    WorkgroupSize(Axis),
    /// Boolean: the stage's texture buffers may be held as words (default false). Declared, under
    /// the identity domains on a profile that holds some colour format's texture buffer as words
    /// (`metal::format::texel_buffer_form`), by a stage that reads, writes or queries the width
    /// of a texture buffer. Where it is false each such access is the texture's own view's alone,
    /// and every arm of the words (`lower::texture::words`), with the word bits a handle carries,
    /// is dead code at pipeline creation; where it is true each access tests its texture's word
    /// and takes the words' routine where the device holds the format as words. `handles`: the
    /// stage reaches a texture buffer through a handle (an argument buffer's texture), which no
    /// texture slot of it names. A consumer sets it true for a draw or dispatch that binds a
    /// texture buffer held as words at a texture buffer slot the stage declares, or, where
    /// `handles`, while a texture buffer held as words may be reached through a handle.
    TexelBufferWords { stage: Stage, handles: bool },
    /// Boolean: the stage reads and writes the 2D textures that are rows of their buffers (default
    /// false). Declared only by a stage compiled under `LoweringInputs::texture_rows` that reads,
    /// writes or queries the size of a rows-capable slot (`TextureSlot::rows`). Where it is
    /// false every such access is the texture's image's, as without the input, and every rows arm
    /// (`lower::texture::rows`) is dead code at pipeline creation; where it is true each such
    /// access tests the slot's [`PushField::TextureRows`] and reaches the texture as rows of its
    /// buffer where the pitch there is not 0: the element of set 1's uniform texel-buffer array (a
    /// read of a `sample` or `read` slot) or storage one (a `write` or `read_write` slot) at the
    /// texture's index, at texel `y * pitch + x`.
    TextureRows { stage: Stage },
    /// Boolean: the pipeline draws points (default false). Declared by a vertex function that
    /// writes both `[[position]]` and a `[[point_size]]` it does not state as a constant above 0.
    /// Where it is true a vertex whose size is not greater than 0 takes a position outside every
    /// viewport, so its point draws nothing, as Metal draws a point of size 0; where it is false
    /// the position is the function's own, which a line or a triangle of the same function needs
    /// whatever the size. A runtime sets it true for a pipeline of `VK_PRIMITIVE_TOPOLOGY_POINT_LIST`
    /// alone.
    PointClass,
    /// Boolean: the pipeline draws triangles (default false). Declared by a vertex function that
    /// writes a `[[point_size]]` it does not state as the constant 1. Where it is true the function
    /// stores a `PointSize` of 1, the size Metal draws a triangle's vertices at as points
    /// (`VK_POLYGON_MODE_POINT`) whatever the function writes; under any other polygon mode a
    /// triangle or a line reads no size. A runtime sets it true for a pipeline of a triangle
    /// topology that may take that polygon mode, and false for one of
    /// `VK_PRIMITIVE_TOPOLOGY_POINT_LIST`.
    PolygonPoints,
    /// Boolean: the pipeline runs dispatches whose threadgroups the GPU alone counts (default
    /// false). Declared by a kernel with a private arena past the floor
    /// (`RuntimeFact::PrivateArena`). Where it is true the kernel reads the counts at
    /// [`PushField::GroupCountsAddress`] and its workgroups run their threadgroups in rounds;
    /// where it is false each workgroup is one of Metal's threadgroups, the address is not read,
    /// and the loop of the rounds runs once by constants alone, so a driver compiles none.
    CountedGroups,
}

impl SpecKey {
    /// The keys of a `stage` function's threadgroup size and grid form: its `LocalSize` on each
    /// axis, its `FlatLocalSize` and its `MultiRegion`. An object function has keys of its own;
    /// every other stage that runs in threadgroups takes the kernel's.
    pub(crate) fn dispatch_keys(stage: Stage) -> DispatchKeys {
        match stage {
            Stage::Object => DispatchKeys {
                local: [Axis::X, Axis::Y, Axis::Z].map(SpecKey::ObjectLocalSize),
                flat: SpecKey::ObjectFlatLocalSize,
                multi_region: SpecKey::ObjectMultiRegion,
            },
            _ => DispatchKeys {
                local: [Axis::X, Axis::Y, Axis::Z].map(SpecKey::LocalSize),
                flat: SpecKey::FlatLocalSize,
                multi_region: SpecKey::MultiRegion,
            },
        }
    }
}

/// The specialization keys of one stage's threadgroup size and grid form
/// ([`SpecKey::dispatch_keys`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DispatchKeys {
    /// `sx`, `sy`, `sz`.
    pub local: [SpecKey; 3],
    /// `sn = sx·sy·sz`.
    pub flat: SpecKey,
    /// Whether the dispatch takes its grid and region base from push fields.
    pub multi_region: SpecKey,
}

/// A push-constant field kind, in the fixed placement order (the derived `Ord`).
///
/// `select` places a function's fields in this order into the stage's push window and spills the
/// rest to the stage's `ArgumentTable`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PushField {
    /// Device address (`u64`) of the stage's parameter block under the identity domains: the
    /// fields placed past the push window (`PushLoc::ArgumentTable`), at their placed offsets, in
    /// memory the consumer writes for the call (16-byte aligned, `argument_table_size` bytes).
    /// It sorts first, so the window always holds it.
    ArgumentTableAddress,
    /// Device address (`u64`) of the execution range (Metal's
    /// `MTLIndirectCommandBufferExecutionRange`, a `u32` location then a `u32` length) a vertex
    /// function compiled under `LoweringInputs::indirect_range` reads in its first block: an
    /// invocation of a command outside it ([`PushField::IndirectSequence`]) returns before the
    /// body, its `[[position]]` outside every clip volume, so the command draws nothing. The
    /// consumer points it at the range an execution reads from a buffer, and at a range of every
    /// command (location 0, length `u32::MAX`) for a direct draw or an execution over a range
    /// the CPU gives. Placed with the other addresses.
    IndirectRange,
    /// The command (`u32`) of an indirect command buffer's execution that the draw is, less its
    /// part's first ([`PushField::IndirectBase`]), which a vertex function compiled under
    /// `LoweringInputs::indirect_range` adds to it and tests against its
    /// [`PushField::IndirectRange`]: the sequence index an execution's `SEQUENCE_INDEX` token
    /// pushes there, 0 for a direct draw. Placed beside the addresses, so the vertex window always
    /// holds it.
    IndirectSequence,
    /// The first command (`u32`) of the part of an indirect command buffer's execution that the
    /// draw is: a consumer may run an execution's commands as several parts, each counting its
    /// sequences ([`PushField::IndirectSequence`], or a multi-draw's draws under
    /// `LoweringInputs::indirect_records`) from 0, and pushes each part's first here. 0
    /// for a direct draw. Placed beside the addresses, so the vertex window always holds it.
    IndirectBase,
    /// Device address (`u64`) of command 0's record of the indirect command buffer whose execution
    /// the draw is of, which a function compiled under `LoweringInputs::indirect_records` reads
    /// its command's record past: a consumer runs each part of the execution as one multi-draw
    /// over the records, each draw a command, the first [`PushField::IndirectBase`]. For a direct
    /// draw, the address of 64 bytes of zeros (`IndirectDrawLayout::new(0, 0)`'s record), or for a
    /// direct draw of patches such a record that holds its factors' and indices' addresses. A
    /// multiple of 8. Placed beside the addresses, so the vertex window always holds it. For a
    /// kernel, whose every dispatch of an execution is one command, the address of that command's
    /// own record (`IndirectDispatchLayout`).
    IndirectRecords,
    /// How the records at [`PushField::IndirectRecords`] lie and which of their fields the draw
    /// takes (`u32`, `IndirectDrawLayout::push_word`, a kernel's
    /// `IndirectDispatchLayout::push_word`), 0 for a direct draw. Placed beside them.
    IndirectLayout,
    /// Region base and grid of a multi-region dispatch (`lower::dispatch`'s module docs). Under
    /// the identity domains every dispatch the host knows is a region: its first threadgroup in
    /// Metal's grid (0 unless the consumer splits the dispatch), Metal's threadgroup size, and
    /// Metal's `threads_per_grid`; an indirect dispatch states a zero grid, and its kernel takes
    /// `NumWorkgroups` times its workgroup size.
    DispatchRegion,
    /// Device address (`u64`) of a draw's three threadgroup counts, Metal's
    /// `MTLDispatchThreadgroupsIndirectArguments` (three `u32`s at a multiple of 4): a folded
    /// object function's grid in threadgroups (`lower::dispatch`'s folded groups), which it reads
    /// there, its threadgroup size, its threads per grid where the draw states them, and its
    /// partial flag in its [`PushField::DispatchRegion`]. An indirect buffer holds counts in this
    /// layout. Placed after the region, so the push window always holds it. A kernel with a private
    /// arena past the floor (`RuntimeFact::PrivateArena`) takes one too, which its pipelines of
    /// [`SpecKey::CountedGroups`] true read alone: the address of an indirect dispatch's counts,
    /// whose threadgroups the kernel's workgroups run in rounds (`RuntimeFact::PrivateArena`
    /// states the dispatch). 0 for a dispatch the consumer counts, whose workgroups are its
    /// threadgroups.
    GroupCountsAddress,
    /// Residual bind offset of a descriptor-form slot: the bind offset minus the descriptor base,
    /// modulo 2^32. A kernel's uniform view of a constant-space argument has none: its descriptor
    /// starts at the bind address (`LoweringInputs::uniform_constant_buffers`).
    SlotBindOffset(SlotRef),
    /// The stencil bit a fragment function that writes `[[stencil]]` on a device without
    /// `VK_EXT_shader_stencil_export` keeps its fragment for (`RuntimeFact::StencilBitDraws`): one
    /// `u32`, `k`. Below 8 the function discards a fragment whose output's bit `k` is 0; at 8 or
    /// more it keeps every fragment. Ordered before the slot addresses, as `FetchedColor` is.
    StencilBit,
    /// What a fragment function that writes `[[stencil]]` on a device without
    /// `VK_EXT_shader_stencil_export` leaves at its color location
    /// (`RuntimeFact::StencilValues`): one `u32`, the low 16 bits a front-facing fragment's word,
    /// the high 16 a back-facing one's. A word's low 8 bits are those of the output it writes, the
    /// others written 0, and its bit 8 says that it writes: a fragment whose word lacks it leaves
    /// what the location holds. Ordered before the slot addresses, as `FetchedColor` is.
    StencilFaces,
    /// Under the identity domains, the element of the set-1 sampled-texture array through which a
    /// fragment function reads color attachment `color` (`[[color(n)]]`): one `u32`, the index of
    /// an element holding a 2D view of the attachment's level and slice (multisampled in a
    /// multisampled pipeline; a 2D array view whose first layer is that slice for a colour of
    /// `LoweringInputs::arrayed_fetches`, fetched at the fragment's layer; a 3D view of its level
    /// for one of `LoweringInputs::volume_fetches`, whose first plane is in the word too), which the
    /// function
    /// fetches as `texels` at the integer part of its `FragCoord` (and its `SampleId`). No
    /// descriptor holds the attachment. Its fetches are ordered after earlier draws only by the
    /// consumer's barriers, not after an overlapping earlier fragment of the same draw
    /// (`PrecisionNote::UnorderedFetchWithinDraw`). Ordered before the slot addresses, so on the
    /// floor a fragment function that pushes no parameter block's address places it in the four
    /// bytes a vertex function's push end may leave below the fragment function's first eight-byte
    /// field.
    FetchedColor { color: u32, texels: SampledType },
    /// Under the identity domains, the element of set 2, the second-plane array, through which a
    /// fragment function reads the alpha plane of `RGB10A8_2P_XR10` color attachment `color`
    /// (`[[color(n)]]`, a read that may use its alpha lane): one `u32`, the index of the
    /// attachment's texture, whose set-2 element holds that plane's sampled view in the attachment
    /// feedback layout, which the function fetches at the integer part of its `FragCoord`, as it
    /// fetches the colour plane through `FetchedColor`'s element, which it pushes beside it. A
    /// function reads it only on a device with the attachment feedback loop. Ordered before the
    /// slot addresses, as `FetchedColor` is.
    FetchedPlane { color: u32 },
    /// Guest base address of a static-root slot. Under the identity domains, a `u64`: a buffer
    /// slot's device address (its `gpuAddress` plus the bind offset) less 2^31, modulo 2^64
    /// (`docs/API.md`, section 5), and a texture or sampler slot's `gpuResourceID`
    /// (`docs/RESOURCE-ID.md`), 0 for nil.
    SlotGuestBase(SlotRef),
    /// Stride of a pulled vertex buffer layout.
    VertexBufferStride(u32),
    /// The address (`u64`, a multiple of 4) of the compute encoder's stage-in region, six `u32`s
    /// in the layout of Metal's `MTLStageInRegionIndirectArguments`: its origin `xyz`, then its size
    /// `xyz`. The consumer's copy of the region `setStageInRegion:` gave, or the bytes of the buffer
    /// `setStageInRegionWithIndirectBuffer:indirectBufferOffset:` named. A `[[stage_in]]` attribute
    /// stepping by thread position clamps its element to the region and adds the region's origin,
    /// and `[[grid_origin]]` and `[[grid_size]]` read it.
    StageInRegionAddress,
    /// The tessellation factor buffer's `instanceStride` (`u32`), a field of a tessellation
    /// pipeline's synthesized control stage.
    TessellationFactorInstanceStride,
    /// The tessellation factor scale as the control stage multiplies by it (`float`,
    /// `bind::tessellation_factor_scale`), a control-stage field: the encoder's under
    /// `tessellationFactorScaleEnabled`, and in a pipeline made for indirect command buffers the
    /// command's ([`IndirectDrawLayout::factor_scale`](crate::pipeline::IndirectDrawLayout::factor_scale)),
    /// 1 for a direct draw, its low bits the draw's count of control points
    /// ([`IndirectDrawLayout::patch_word`](crate::pipeline::IndirectDrawLayout::patch_word)).
    TessellationFactorScale,
    /// The draw's `numberOfPatchControlPoints` (`u32`), at least 1 and at most 32: a control-stage
    /// field of a function that states no count of control points (`[[patch(quad)]]`), whose patches
    /// are the draw's, but in a pipeline made for indirect command buffers, where the scale's word
    /// holds it.
    PatchControlPoints,
    /// The mipmap level count (`u32`) of the storage texture bound to the slot, 0 where the slot's
    /// resource ID is nil.
    TextureLevels(SlotRef),
    /// Under the identity domains, the first element (`u32`) of the run of set 1's storage-image
    /// array that holds the levels of the storage texture bound to a slot read or written at a
    /// level other than the constant 0, each its own single-level storage view, in order from the
    /// texture's first level (`docs/RESOURCE-ID.md`): an access at level `l` reads or writes element
    /// `first + min(l, max(n, 1) − 1)`, `n` the slot's [`PushField::TextureLevels`], and only
    /// where `l < n`. A texture of one level pushes its resource ID's index, whose storage element
    /// is that level, and nil pushes 0.
    TextureLevelBase(SlotRef),
    /// Under the identity domains, the first element (`u32`) of the run of set 1's storage-image
    /// array that holds the levels of the texture bound to a slot whose texels are `ulong` and which
    /// a texture atomic updates, each its own single-level storage view of `R64_UINT`, in order from
    /// the texture's first level: every access of the slot's texels is made there, at level `l` as
    /// at the run of [`PushField::TextureLevelBase`], in whose place the slot has this field. Nil
    /// pushes 0.
    TextureWordBase(SlotRef),
    /// The instance count (`u32`) of the instance acceleration structure bound at the buffer slot,
    /// 0 where none is bound (`RuntimeFact::AccelerationStructureInstanceCount`).
    InstanceCount(SlotRef),
    /// The render encoder's viewport count (`u32`, `setViewports:count:`) for a vertex function
    /// that writes `[[viewport_array_index]]`: it stores `ViewportIndex` as 0 for an index at or
    /// past it. 0 where the encoder never set its viewports, which keeps every index 0, as Metal's
    /// one default viewport does.
    ViewportCount,
    /// The render pass's `renderTargetArrayLength` (`u32`) for a vertex function that writes
    /// `[[render_target_array_index]]` and writes `Layer`: it stores `Layer` as 0 for an index at
    /// or past it, as Metal renders the pass's first layer there.
    RenderTargetArrayLength,
    /// The stride (`u32`) the compute encoder binds the kernel buffer at this Metal index with
    /// (`setBuffer:offset:attributeStride:atIndex:` and its forms, its low 32 bits,
    /// `MTLAttributeStrideStatic`'s `2^32 - 1` included), 0 where it binds none, which a
    /// `[[stage_in]]` layout of `MTLBufferLayoutStrideDynamic` fetches at. A layout of a fixed
    /// stride reads its own, compiled in, whatever the bind's.
    StageInStride(u32),
    /// The draw's depth range fold for a vertex function compiled under
    /// `LoweringInputs::depth_range_fold`: one `uvec4`, the bits of two `f32`s, a word that is 0
    /// where the draw is not clipped at the near and far planes (Metal's `Clamp` depth clip mode)
    /// and any other where it is, and a word nothing reads. The two are `[znear, zfar - znear]` of
    /// the draw's viewport 0, the position's z the function stores being `znear * w + (zfar -
    /// znear) * z`, where the draw takes that viewport's depths as `[0, 1]`; or those of the range
    /// the depths it takes map onto the viewport's.
    DepthRangeFold,
    /// The map of the draw's viewport for a vertex function compiled under
    /// `LoweringInputs::viewport_fold`: one `uvec4` holding the bits of four `f32`s, `[sx, tx, sy,
    /// ty]`, the position's x and y the function stores being `sx * x + tx * w` and `sy * y + ty *
    /// w`.
    ViewportFold,
    /// The channel widths of the storage texture bound to the slot (`u32`;
    /// `metal::format::integer_channels_word`, 0 where the consumer binds a neutral): byte `c`
    /// holds `32 - bits` of channel `c` (red to alpha) of an integer format narrower than 32 bits,
    /// else 0, and an integer texel's write saturates each lane to that range in the image's
    /// signedness, as Metal stores it (a slot whose storage choice declares no format).
    TextureIntegerChannels(SlotRef),
    /// How Metal's bicubic filter treats the texels of the texture bound to the slot (`u32`;
    /// `metal::format::bicubic_texels_word`, `metal::format::BICUBIC_TEXELS_UNBOUND` where the
    /// slot is bound to nothing): a bicubic sample of the slot selects its filter, clamp
    /// and border texels on it at run time, so one module serves every bound format.
    BicubicTexels(SlotRef),
    /// Under `SpecKey::TextureRows`, the rows of the texture bound to a rows-capable slot
    /// (`TextureSlot::rows`, `uvec2`): its pitch in texels, then its width in bits 0-15 and its
    /// height in bits 16-31; the pitch 0 where the texture is not rows of its buffer, whose
    /// accesses then take its image. Sixteen bits hold any width or height Metal gives a 2D
    /// texture: its largest is 16,384 by 16,384 texels, which no GPU family of Metal's feature set
    /// tables passes, below 2^16. The rows hold texel `(x, y)` at element `y * pitch + x` of the
    /// texture's texel-buffer view, its element in set 1's texel-buffer arrays at its index; an
    /// access with `x` or `y` past the width or height is out of bounds (a read Metal's
    /// out-of-bounds texel, a write dropped).
    TextureRows(SlotRef),
    /// The render encoder's alpha test reference (`setAlphaTestReferenceValue:`) for a fragment
    /// function compiled under `LoweringInputs::alpha_test`: one `u32`, the reference's 8-bit
    /// unorm code as Metal's alpha test compares it (`bind::alpha_test_code` of the reference),
    /// which the function compares its color 0's alpha's code with.
    AlphaTestReference,
    /// The render encoder's blend color (`setBlendColorRed:green:blue:alpha:`) for a fragment
    /// function that computes a color attachment's blend itself by a factor of it: a `uvec4`, the
    /// bits of its four `f32`s, red first, as the encoder was given them. The function clamps them
    /// as Metal's blend at the attachment does.
    BlendColor,
    /// Where the render pass's samples lie in a pixel, for a fragment function that calls
    /// `get_sample_position()`: a `uvec4` of 16 bits a sample, sample 0 in the low half of the
    /// first word, each `x` in its low byte and `y` in its high one, in sixteenths of a pixel from
    /// its top left corner (0 to 16). A sample the pass has none of may hold any value.
    SamplePositions,
    /// Under the identity domains, the sampler a sample takes through a constexpr sampler
    /// (`SamplerRef::Constexpr`), used as the field's [`CombinedSampler`] states: one `u32`, the
    /// index (1 to 3,999, `docs/RESOURCE-ID.md`) of the element of the set-1 sampler array of the
    /// use (plain, compare, or integer texture) that holds the device's sampler
    /// [`CombinedSampler::constexpr_sampler`] describes, as a runtime sampler's resource ID names
    /// its element. Metal compiles a constexpr sampler into the function; the consumer makes it
    /// a device sampler of its own. The use's coordinates are normalized: the function scales a
    /// pixel sampler's coordinates itself.
    ConstexprSampler(CombinedSampler),
    /// Under the identity domains, the device address of the factors a tessellation pipeline's
    /// synthesized control stage reads (`u64`): the factor buffer's address plus the encoder's
    /// offset (`setTessellationFactorBuffer:offset:instanceStride:`). No function places it: the
    /// pipeline's interface states it in a vertex-stage placement of its own, at the
    /// `TessellationState::push_offset`.
    TessellationFactorAddress,
    /// Under the identity domains, the device address of the patch index buffer's words a
    /// tessellation pipeline's synthesized control stage reads (`u64`): the buffer's address plus
    /// the draw's `patchIndexBufferOffset` (`drawPatches:` and `drawIndexedPatches:`'s), a
    /// multiple of 4; 0 for a draw without a patch index buffer, whose patch indices are the
    /// patches' positions. Placed as [`PushField::TessellationFactorAddress`] is.
    PatchIndexAddress,
    /// Under the identity domains, the device address of the control-point indices a
    /// tessellation pipeline with a control-point index type reads (`u64`): the
    /// `drawIndexedPatches:` call's control-point index buffer's address plus its
    /// `controlPointIndexBufferOffset`, a multiple of the index size. Placed as
    /// [`PushField::TessellationFactorAddress`] is.
    ControlPointIndexAddress,
    /// The device address (`u64`, a multiple of 16) of the runtime's memory that holds a kernel's
    /// private arena past the floor (`RuntimeFact::PrivateArena`): one slot of the fact's
    /// `slot_bytes` for each invocation of the dispatch, the invocation's slot its index in its
    /// dispatch, `((wz · ny + wy) · nx + wx) · n + LocalInvocationIndex` with `(wx, wy, wz)` its
    /// `WorkgroupId`, `(nx, ny, nz)` the dispatch's `NumWorkgroups` and `n` its workgroup's
    /// invocations. The memory holds a slot for every invocation of the dispatch, and no other
    /// dispatch that may run beside it reaches those slots. Nothing is zeroed: the arena's bytes
    /// are undefined until the thread writes them, as Metal's private memory is.
    PrivateArenaAddress,
    /// The device address (`u64`, a multiple of 16) of the stage's constant data
    /// (`StageModule::constant_data`), which the consumer keeps, unwritten, in memory of the
    /// pipeline's own for as long as the pipeline runs.
    ConstantDataAddress,
    /// The device address (`u64`, a multiple of 4) of the texture buffers' swizzle table: 65,536
    /// `u32`s, entry `i` the [`TexelSwizzle`](crate::metal::resource_word::TexelSwizzle) of the
    /// texture buffer whose resource ID holds index `i`, 0 where no such texture buffer reads
    /// through a swizzle. Pushed to a function compiled under `LoweringInputs::texel_swizzles` that
    /// reads a texture buffer, and to no other.
    TexelSwizzles,
    /// The device address (`u64`, a multiple of 4) of the textures' level table: 65,536 `u32`s,
    /// entry `i` the [`HandleLevels`](crate::metal::resource_word::HandleLevels) of the texture
    /// whose resource ID holds index `i`: its last level and the first element of its levels' run
    /// in set 1's storage array, or 0. Pushed to a function that reads or writes a storage texture
    /// through a handle at a level other than the constant 0, and to no other.
    HandleLevels,
    /// The device address (`u64`, a multiple of 4) of the textures' table of 64-bit views: 65,536
    /// `u32`s, entry `i` the [`HandleLevels`](crate::metal::resource_word::HandleLevels) of the
    /// texture whose resource ID holds index `i` over the run of set 1's storage array that holds a
    /// single-level storage view of `R64_UINT` of each of its levels, its first one too
    /// ([`PushField::TextureWordBase`]), or 0 for a texture without one. Pushed to a function that
    /// updates a `ulong` texel by a texture atomic through a handle, and to no other.
    HandleWords,
    /// Under the identity domains, the memory of the texture buffer bound to a slot whose texels are
    /// `ulong` and which a texture atomic updates (`uvec4`): the device address of its first texel, a
    /// multiple of 8, low word first, then its width in texels and a word nothing reads; zeros for
    /// nil. Every access of the slot's texels is made in that memory, texel `i` the 8 bytes at
    /// `8 * i`, and none at or past the width.
    TexelBufferMemory(SlotRef),
    /// The size of the first level of the texture bound to the slot (`u32`): its width in bits
    /// 0-15 and its height in bits 16-31, 0 where the slot's resource ID is nil. A view's is its own
    /// first level's, a cube's a face's, a 1D texture's height 1. Sixteen bits hold any width or
    /// height Metal gives a texture that is no texture buffer ([`PushField::TextureRows`]). A
    /// function reads a slot's width or height here, and what it scales pixel coordinates by, in
    /// place of a query of the image, but for a 3D texture's and a texture buffer's, and where the
    /// words would be what makes its fields spill into a parameter block
    /// (`lower::texture::push_sizes`). Late in the order, so of a function that spills anyway they
    /// are among the first in the block.
    TextureSize(SlotRef),
    /// Device address (`u64`) of the indirect command buffer whose commands an execution draws
    /// (its `gpuResourceID`, its records' header), whose vertex buffers' attribute strides a vertex
    /// function compiled with `LoweringInputs::command_strides` reads in its command's record
    /// (`IndirectDrawLayout::vertex_stride`) in place of `PushField::VertexBufferStride`, for each
    /// slot the header counts. For a direct draw, and for commands that inherit the encoder's
    /// buffers, the address of a header of zeros, which counts none.
    CommandStrides,
    /// Device address (`u64`) of the header of the indirect command buffer whose commands an
    /// execution draws (its `gpuResourceID`), past which its commands lie. A vertex function
    /// compiled under `LoweringInputs::indirect_range` without `LoweringInputs::indirect_records`
    /// has it only where words of its buffer slots spill into its parameter block, which an
    /// execution's commands share: it reads the word of each spilled slot the header counts in its
    /// command's record (`IndirectDrawLayout::vertex_slot`) in place of the slot's own
    /// [`PushField::SlotGuestBase`]. For a direct draw, and for commands that inherit the encoder's
    /// buffers, the address of a header of zeros, which counts none.
    CommandHeader,
    // The check's fields come last in the order: what every access reads is placed ahead of what
    // only a checked access reads, so where a function's fields spill into its parameter block
    // they are the first to go.
    /// Under the identity domains, the device address (`u64`) of 64 bytes of zeros, at a multiple
    /// of 16, that nothing writes: a load of a buffer slot checked against its `SlotBounds`
    /// reads each of its units there where the check fails, and what several loads through one null
    /// pointer read together (at most 64 bytes) is read there, so each reads zero (`docs/API.md`,
    /// section 5). [`SEQ_CST_FENCE_WORD`] bytes past it lies the device's fence word, one `u32`
    /// per device that a `seq_cst` fence adds 1 to (`lower::sync::barrier`'s total order) and
    /// nothing reads: the memory there is the consumer's, one block for the device's life, and its
    /// first value may be any. Being a multiple of 16 it is never `u64::MAX`, the value a floor
    /// stage whose tail it is tests for (`lower::push::tail_never_pushed`).
    ZeroAddress,
    /// Under the identity domains, a buffer slot's buffer (`uvec2`): the bytes of the buffer before
    /// the slot's bind offset (the bind offset), then the buffer's length; for a `set*Bytes` copy 0
    /// and its length, for nil 0 and 0. A load, store or atomic of the slot at a byte offset `m`
    /// from the bind offset, read as signed, that is not a translation-time constant, and a load
    /// the translator makes where the program did not run it (a kernel's constant-reference load
    /// made in its entry block, a load of a branch's arm Metal's backend speculates) at any `m`, is
    /// checked against the buffer, `(len >= n) && (m + before <= len - n)` in `u32`, as `m + before <
    /// len - min(len, n - 1)` with the limit made once per slot and size: outside, a load reads
    /// zero at `ZeroAddress` and a store or atomic runs nothing (`docs/API.md`, section 5). A
    /// buffer is at most 2 GiB, so the length is never `u32::MAX`: a floor stage whose tail it is
    /// tests whether both words are all ones (`lower::push::tail_never_pushed`), which the consumer
    /// never pushes.
    SlotBounds(SlotRef),
    /// On `Device::from_queries`' profile, the zero word (`u32`) a stage
    /// whose pushed fields include no tail kind (`lower::push::tail_kind`) pushes as its tail,
    /// `lower::push::HOLE_BYTES` above them, and tests whether it is non-zero: the consumer pushes
    /// it zero with the stage's other fields, so the test never holds. No placement lists it
    /// among its fields: it is the push-block member at `PushPlacement::tail_word`.
    TailWord,
    /// What a vertex function that writes `[[viewport_array_index]]` folds into its position under
    /// `LoweringInputs::depth_range_fold` or `LoweringInputs::viewport_fold`, in place of
    /// [`PushField::DepthRangeFold`] and [`PushField::ViewportFold`]: 32 `uvec4`s, element `2 v`
    /// what the first holds and element `2 v + 1` what the second holds for the draw's viewport
    /// `v`, of the 16 Metal takes. The function reads those of the viewport its vertex's index
    /// selects, its index below [`PushField::ViewportCount`] and 0 at or past it, and of the folds
    /// it is compiled under alone: the consumer need write no other. No push window holds the field,
    /// so it is always one of the parameter block's (`PushLoc::ArgumentTable`).
    ViewportFolds,
}

/// The offset past `PushField::ZeroAddress` of the device's fence word: one `u32`, at a multiple of
/// 4, that every sequentially consistent fence the device runs adds 1 to at `Device` scope, so
/// those fences are totally ordered (Metal's `memory_order_seq_cst` on `atomic_thread_fence`, which
/// Vulkan's memory model has no order for). The consumer's memory at the zero range's address
/// holds at least this many bytes and 4 more, one block for the device's life, of which no reader
/// of the zero range reads past its first 64 bytes and nothing reads the word; its value may start
/// as any and nothing depends on it. 256 bytes past the zeros, it lies on another cache line than
/// they do.
pub const SEQ_CST_FENCE_WORD: u64 = 256;

/// A relocatable literal: which decoration operand the serializer reserved, and for what.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Symbol {
    /// `OpDecorate Binding` literal.
    Binding(ResourceSlot),
    /// `OpDecorate DescriptorSet` literal.
    DescriptorSet(ResourceSlot),
    /// `OpDecorate Location` literal.
    Location(VaryingKey),
    /// `OpDecorate Component` literal.
    Component(VaryingKey),
    /// `OpDecorate SpecId` literal.
    SpecId(SpecKey),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(class: SlotClass, index: u32) -> SlotRef {
        SlotRef {
            stage: Stage::Kernel,
            class,
            index,
        }
    }

    /// The fixed kind order is the derived `Ord`; within a kind, fields order by slot.
    #[test]
    fn push_fields_order_by_d13_kind_order() {
        let ordered = [
            PushField::ArgumentTableAddress,
            PushField::DispatchRegion,
            PushField::GroupCountsAddress,
            PushField::SlotBindOffset(slot(SlotClass::Buffer, 0)),
            PushField::SlotBindOffset(slot(SlotClass::Buffer, 7)),
            PushField::SlotGuestBase(slot(SlotClass::Buffer, 0)),
            PushField::VertexBufferStride(0),
            PushField::VertexBufferStride(3),
        ];
        let mut shuffled = ordered;
        shuffled.reverse();
        shuffled.sort();
        assert_eq!(shuffled, ordered);
    }

    #[test]
    fn symbols_are_send_and_sync() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<SlotRef>();
        send_sync::<ResourceSlot>();
        send_sync::<HandleClass>();
        send_sync::<VaryingKey>();
        send_sync::<SpecKey>();
        send_sync::<PushField>();
        send_sync::<Symbol>();
    }
}
