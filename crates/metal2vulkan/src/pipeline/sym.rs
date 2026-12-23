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
    /// `[[buffer(n)]]`, n < 31.
    Buffer,
    /// `[[texture(n)]]`, n < 128.
    Texture,
    /// `[[sampler(n)]]`, n < 16.
    Sampler,
}

/// A Metal argument slot of one stage: the unit the binder binds and runtime facts name.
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
    /// The visible-function tables an argument buffer names, whose resource IDs are their words'
    /// device addresses: the class of a pointer to one, which no array holds.
    FunctionTable,
}

impl HandleClass {
    /// The sampler heap class of use `use_`.
    pub fn sampler(use_: crate::metal::sampler::SamplerUse) -> HandleClass {
        HandleClass::Sampler {
            compare: use_.compare,
            integer: use_.integer_texture,
        }
    }

    /// The sampler use of a sampler class, `None` for an image class.
    pub fn sampler_use(self) -> Option<crate::metal::sampler::SamplerUse> {
        match self {
            HandleClass::Sampler { compare, integer } => {
                Some(crate::metal::sampler::SamplerUse::new(compare, integer))
            }
            HandleClass::Image(_) | HandleClass::SecondPlane(_) | HandleClass::FunctionTable => {
                None
            }
        }
    }
}

/// A binding the translator adds that has no Metal slot.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SyntheticBinding {
    /// The render pass's imageblock storage: a coherent `R32Uint` 2D-array storage image whose
    /// layer `w` holds word `w` of every pixel's imageblock cell, which a tile dispatch whose
    /// function's explicit imageblock stands alone stages its tile's cells from and back.
    Imageblock,
    /// The render pass's tile threadgroup memory: a storage buffer of words holding each tile's
    /// `SpecKey::TileThreadgroupLength` bytes, tile `(x, y)` at tile index
    /// `x + y · SpecKey::TileGridWidth`, which the pass keeps across its draws and tile
    /// dispatches and starts at zero (`RuntimeFact::TileThreadgroupMemory`).
    TileMemory,
}

/// What kind of resource a [`ResourceSlot`] names.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResourceKind {
    Buffer,
    Heap(HandleClass),
    Synthetic(SyntheticBinding),
    /// The acceleration structure bound at the stage's `[[buffer(n)]]` slot
    /// `ResourceSlot::index`, which holds structures of this level.
    AccelerationStructure(AccelerationStructureLevel),
    /// A tile function's color attachment of this color index, as a storage image the
    /// function's tile staging loads and stores.
    TileAttachment(u32),
    /// A fragment function's input attachment of this colour index, the colour attachment its
    /// render pass object takes as the input attachment of the same index
    /// (`LoweringInputs::input_attachments`): binding `c` of `pipeline::INPUT_ATTACHMENT_SET`.
    InputAttachment(u32),
}

/// What a bound acceleration structure holds: the binder binds a top-level structure, so a
/// primitive structure is bound through a one-instance top-level structure over it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AccelerationStructureLevel {
    /// `primitive_acceleration_structure`: geometry.
    Primitive,
    /// `instance_acceleration_structure`: instances of acceleration structures, primitive ones
    /// or, under a multi-level intersector, instance ones. A Vulkan top-level structure holds one
    /// level of instances, so the binder builds instances of primitive structures only.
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

impl SamplerRef {
    /// A constexpr sampler's address modes on its `s`, `t` and `r` coordinates, as Metal names
    /// them (`MTLSamplerAddressMode`; `address::clamp_to_zero` is `ClampToZero`, a border color's
    /// `ClampToBorderColor`). `None` for a runtime sampler's slot, whose modes its bound state
    /// holds, and for words that state no sampler.
    pub fn constexpr_address_modes(self) -> Option<[crate::metal::SamplerAddressMode; 3]> {
        match self {
            SamplerRef::Constexpr(words) => crate::lower::sampler::address_modes(words),
            SamplerRef::Slot(_) => None,
        }
    }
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
    /// The compute encoder's imageblock width (`setImageblockWidth:height:`, default 0); in a
    /// fragment function that reaches its tile's threadgroup memory, the render pass's tile
    /// width.
    ImageblockWidth,
    /// The compute encoder's imageblock height (`setImageblockWidth:height:`, default 0); in a
    /// fragment function that reaches its tile's threadgroup memory, the render pass's tile
    /// height.
    ImageblockHeight,
    /// The width of the render area a tile dispatch covers (`renderTargetWidth`, default 0).
    RenderAreaWidth,
    /// The height of the render area a tile dispatch covers (`renderTargetHeight`, default 0).
    RenderAreaHeight,
    /// The byte offset of a tile or fragment function's threadgroup argument `i` in its tile's
    /// threadgroup memory (`setThreadgroupMemoryLength:offset:atIndex:`, default 0).
    TgOffset(u32),
    /// The bytes of each tile's threadgroup memory: the render pass's `threadgroupMemoryLength`
    /// rounded up to 16 (default 0).
    TileThreadgroupLength,
    /// The tiles across the render pass's render area, `ceil(width / tile width)` (default 0):
    /// the stride of a tile row in `SyntheticBinding::TileMemory`.
    TileGridWidth,
    /// An object function's threads per threadgroup on one axis (`threadsPerObjectThreadgroup`):
    /// its `LocalSize`, a key of its own so that a mesh render pipeline's object and mesh
    /// threadgroups take separate sizes.
    ObjectLocalSize(Axis),
    /// An object function's `FlatLocalSize`.
    ObjectFlatLocalSize,
    /// An object function's `MultiRegion`.
    ObjectMultiRegion,
    /// The level, in sixty-fourths of a level, that Metal's `calculate_clamped_lod` answers
    /// outside a fragment function through the runtime sampler bound to the slot, before the
    /// texture's last level bounds it (`u32`, default 0): `metal::sampler::query_min_level` of
    /// its descriptor (0 without a mip filter, else its `lodMinClamp` on Metal's grid). A slot
    /// bound to no sampler takes 0.
    SamplerMinLevel(SlotRef),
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
    /// texture slot of it names. A binder sets it true for a draw or dispatch that binds a texture
    /// buffer held as words at a texture buffer slot the stage declares, or, where `handles`, while
    /// a texture buffer held as words may be reached through a handle.
    TexelBufferWords { stage: Stage, handles: bool },
    /// Boolean: the stage reads and writes the 2D textures that are rows of their buffers (default
    /// false). Declared only by a stage compiled under `LoweringInputs::texture_rows` that reads,
    /// writes or queries the size of a rows-capable slot (`TextureSlot::rows`), or reads or writes
    /// a 2D texture through a handle where its function writes no texture through a handle in a
    /// way only the texture's image serves (`StageInterface::handle_image_writes`). Where it is
    /// false every such access is the texture's image's, as without the input, and every rows arm
    /// (`lower::texture::rows`) is dead code at pipeline creation; where it is true each such
    /// access of a slot tests the slot's [`PushField::TextureRows`] and of a handle its entry in
    /// the rows table ([`PushField::RowsTable`]), and reaches the texture as rows of its buffer
    /// where the pitch there is not 0: the element of set 1's uniform texel-buffer array (a read
    /// of a `sample` or `read` slot) or storage one (a `write` or `read_write` slot, or a storage
    /// handle) at the texture's index, at texel `y * pitch + x`.
    TextureRows { stage: Stage },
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
    /// Device address (`u64`) of the first index a de-indexed draw reads
    /// (`LoweringInputs::primitive_id_indices`): the index buffer's address plus the draw's index
    /// buffer offset, a multiple of the index size; or of a private list form draw's list
    /// (`LoweringInputs::private_list`). A vertex function compiled in either form reads its
    /// stream position's raw index there: a hole the consumer fills
    /// (`PushHole::CaptureIndexAddress`), placed with the other addresses so the vertex window
    /// always holds it.
    CaptureIndexAddress,
    /// Device address (`u64`) of the execution range (Metal's
    /// `MTLIndirectCommandBufferExecutionRange`, a `u32` location then a `u32` length) a vertex
    /// function compiled under `LoweringInputs::indirect_range` reads in its first block: an
    /// invocation of a command outside it ([`PushField::IndirectSequence`]) returns before the
    /// body, its `[[position]]` outside every clip volume, so the command draws nothing. The
    /// binder points it at the range an execution reads from a buffer, and at a range of every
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
    /// multiple of 8. Placed beside the addresses, so the vertex window always holds it.
    IndirectRecords,
    /// How the records at [`PushField::IndirectRecords`] lie and which of their fields the draw
    /// takes (`u32`, `IndirectDrawLayout::push_word`), 0 for a direct draw. Placed beside them.
    IndirectLayout,
    // The three amplification words come right after the addresses in the order, so every stage
    // window holds them (at most 32 bytes before them, 12 of them): a draw of one amplification
    // writes them alone, between its draws, never through an `ArgumentTable`.
    /// The amplification (`u32`) a draw of one amplification draws, which a function compiled
    /// under `LoweringInputs::amplification_draws` reads as its `[[amplification_id]]`.
    AmplificationId,
    /// That amplification's `renderTargetArrayIndexOffset` (`u32`, its view mapping's; 0 for
    /// `nil` mappings): under `LoweringInputs::amplification_draws` a vertex function adds it to
    /// the render target slice index it writes (0 where it writes none), and a fragment
    /// function whose vertex function writes none reads it as its `[[render_target_array_index]]`.
    AmplificationLayerOffset,
    /// That amplification's `viewportArrayIndexOffset` (`u32`), added to the viewport index and
    /// read as `AmplificationLayerOffset` is.
    AmplificationViewportOffset,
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
    /// layout. Placed after the region, so the push window always holds it.
    GroupCountsAddress,
    /// Device address (`u64`) of the 32-byte region record a flat or folded kernel
    /// (`LoweringInputs::flat_grid`, `LoweringInputs::folded_groups`) reads its `DispatchRegion`
    /// value from, which a preprocess writes beside its dispatch's group counts. Such a kernel
    /// declares it in place of `DispatchRegion`, and in its place in the order: a per-region field
    /// the push window always holds.
    ReplayRegionAddress,
    /// Base vertex and base instance without `shaderDrawParameters`.
    BaseVertexInstance,
    /// The draw's vertices per primitive `n`, a `u32`: 3 for a triangle list, 2 for a line list,
    /// 1 for a strip or points. A vertex function compiled under
    /// `LoweringInputs::primitive_id_varying` writes `(VertexIndex - first) / n` to the primitive
    /// ID's varying (`IoRole::PrimitiveId`), `first` the draw's base vertex (Vulkan's `BaseVertex`
    /// with `shaderDrawParameters`, lane 0 of `BaseVertexInstance` without). The binder writes it
    /// for each draw without indices, direct or indirect.
    VerticesPerPrimitive,
    /// Residual bind offset of a descriptor-form slot: the bind offset minus the descriptor base,
    /// modulo 2^32. A kernel's uniform view of a constant-space argument has none: its descriptor
    /// starts at the bind address (`LoweringInputs::uniform_constant_buffers`).
    SlotBindOffset(SlotRef),
    /// The stencil bit a fragment function that writes `[[stencil]]` on a device without
    /// `VK_EXT_shader_stencil_export` keeps its fragment for (`RuntimeFact::StencilBitDraws`): one
    /// `u32`, `k`. Below 8 the function discards a fragment whose output's bit `k` is 0; at 8 or
    /// more it keeps every fragment. Ordered before the slot addresses, as `FetchedColor` is.
    StencilBit,
    /// Under the identity domains, the element of the set-1 sampled-texture array
    /// through which a fragment function reads color attachment `color` (`[[color(n)]]`): one
    /// `u32`, the index of an element holding a 2D view of the attachment's level and slice
    /// (multisampled in a multisampled pipeline; a 2D array view whose first layer is that slice
    /// for a colour of `LoweringInputs::arrayed_fetches`, fetched at layer 0), which the function
    /// fetches as `texels` at the integer part of its `FragCoord` (and its `SampleId`). No
    /// descriptor holds the attachment.
    /// The function states `RuntimeFact::FramebufferFetch` for the color, and its fetches are
    /// ordered after earlier draws only by the consumer's barriers, not after an overlapping
    /// earlier fragment of the same draw (`PrecisionNote::UnorderedFetchWithinDraw`). Ordered
    /// before the slot addresses, so on the floor a fragment function that
    /// pushes no parameter block's address places it in the four bytes a vertex function's push
    /// end may leave below the fragment function's first eight-byte field.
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
    /// The compute encoder's stage-in region (`setStageInRegion:`): its origin `xyz` and its size
    /// `xyz`, one `uvec4` each (`w` 0).
    StageInRegion,
    /// The tessellation factor buffer's residual bind offset (`u32`), as `SlotBindOffset`'s: a
    /// field of a tessellation pipeline's synthesized control stage.
    TessellationFactorOffset,
    /// The tessellation factor buffer's `instanceStride` (`u32`), a control-stage field.
    TessellationFactorInstanceStride,
    /// The encoder's tessellation factor scale rounded to `half` (`float`), a control-stage field.
    TessellationFactorScale,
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
    /// The instance count (`u32`) of the instance acceleration structure bound at the buffer slot,
    /// 0 where none is bound (`RuntimeFact::AccelerationStructureInstanceCount`).
    InstanceCount(SlotRef),
    /// The render encoder's viewport count (`u32`, `setViewports:count:`) for a vertex function
    /// that writes `[[viewport_array_index]]` (`RuntimeFact::ViewportCount`): it stores
    /// `ViewportIndex` as 0 for an index at or past it. 0 where the encoder never set its
    /// viewports, which keeps every index 0, as Metal's one default viewport does.
    ViewportCount,
    /// The render pass's `renderTargetArrayLength` (`u32`) for a vertex function that writes
    /// `[[render_target_array_index]]` and writes `Layer` (`RuntimeFact::RenderTargetArrayLength`
    /// without `layer_dropped`): it stores `Layer` as 0
    /// for an index at or past it, as Metal renders the pass's first layer there.
    RenderTargetArrayLength,
    /// The patch index buffer's residual bind offset (`u32`), as `SlotBindOffset`'s: a field of
    /// a tessellation pipeline's synthesized control stage.
    PatchIndexOffset,
    /// Whether the patch draw binds a patch index buffer (`u32`, 1 or 0), a control-stage field.
    PatchIndexBound,
    /// The draw's band of a pipeline variant that draws its lines as bands
    /// (`VariantKey::line_band`, `link::band`): one `vec4` of the synthesized evaluation stage's
    /// own push range, `[sx, sy, h, 0]`, the half extent of the draw's Vulkan viewport 0 (its
    /// height negative, as the runtime's viewports are) and half the band's width in pixels.
    LineBand,
    /// The stride (`u32`) the compute encoder binds the kernel buffer at this Metal index with
    /// (`setBuffer:offset:attributeStride:atIndex:` and its forms, its low 32 bits,
    /// `MTLAttributeStrideStatic`'s `2^32 - 1` included), 0 where it binds none, which a
    /// `[[stage_in]]` layout of `MTLBufferLayoutStrideDynamic` fetches at
    /// (`RuntimeFact::StageInStride`).
    StageInStride(u32),
    /// The draw's depth clamp range for a fragment function compiled under
    /// `LoweringInputs::depth_clamp_range` (`RuntimeFact::DepthClampRange`): one `uvec2` holding
    /// the bits of two `f32`s, `[low, high]`, which the function clamps the depth it writes to
    /// after Metal's `[0, 1]`.
    DepthClampRange,
    /// The draw's depth range fold for a vertex function compiled under
    /// `LoweringInputs::depth_range_fold` (`RuntimeFact::DepthRangeFold`): one `uvec2` holding
    /// the bits of two `f32`s, `[znear, zfar - znear]` of the draw's viewport 0, the position's z
    /// the function stores being `znear * w + (zfar - znear) * z`.
    DepthRangeFold,
    /// The map of the draw's viewport for a vertex function compiled under
    /// `LoweringInputs::viewport_fold` (`RuntimeFact::ViewportFold`): one `uvec4` holding the bits
    /// of four `f32`s, `[sx, tx, sy, ty]`, the position's x and y the function stores being
    /// `sx * x + tx * w` and `sy * y + ty * w`.
    ViewportFold,
    /// The draw's layout for a vertex function compiled in the primitive ID's de-indexed form
    /// (`LoweringInputs::primitive_id_indices`), a `uvec4`, of a draw run from vertex 0: 0, the
    /// index count, the first instance, and the base vertex. Stream position `p = VertexIndex`
    /// reads its raw index at `PushField::CaptureIndexAddress`, and its vertex is that index plus
    /// the base vertex.
    CaptureLayout,
    /// The channel widths of the storage texture bound to the slot (`u32`;
    /// `metal::format::integer_channels_word`, 0 where the binder binds a neutral): byte `c`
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
    /// Under `SpecKey::TextureRows`, the device address (`u64`, a multiple of 8) of the rows table:
    /// one `uvec2` for each index of the texture class (`docs/RESOURCE-ID.md`), 65,536 of them,
    /// in [`PushField::TextureRows`]' layout, the pitch 0 where the texture at the index is not
    /// rows of its buffer. A read or write of a 2D texture through a handle reads its handle's
    /// element's entry.
    RowsTable,
    /// The render encoder's alpha test reference (`setAlphaTestReferenceValue:`) for a fragment
    /// function compiled under `LoweringInputs::alpha_test`: one `u32`, the reference's 8-bit
    /// unorm code as Metal's alpha test compares it (`bind::alpha_test_code` of the reference),
    /// which the function compares its color 0's alpha's code with.
    AlphaTestReference,
    /// Where the render pass's samples lie in a pixel, for a fragment function that calls
    /// `get_sample_position()` (`RuntimeFact::SamplePositions`): a `uvec4` of 16 bits a sample,
    /// sample 0 in the low half of the first word, each `x` in its low byte and `y` in its high
    /// one, in sixteenths of a pixel from its top left corner (0 to 16). A sample the pass has none
    /// of may hold any value.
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
    // The check's fields come last in the order: what every access reads is placed ahead of what
    // only a checked access reads, so where a function's fields spill into its parameter block
    // they are the first to go.
    /// Under the identity domains, the device address (`u64`) of 16 bytes of zeros, at a multiple
    /// of 16, that nothing writes: a load of a buffer slot checked against its `SlotBounds`
    /// reads each of its units there where the check fails, so it reads zero (`docs/API.md`,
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
}

/// The offset past `PushField::ZeroAddress` of the device's fence word: one `u32`, at a multiple of
/// 4, that every sequentially consistent fence the device runs adds 1 to at `Device` scope, so
/// those fences are totally ordered (Metal's `memory_order_seq_cst` on `atomic_thread_fence`, which
/// Vulkan's memory model has no order for). The consumer's memory at the zero range's address
/// holds at least this many bytes and 4 more, one block for the device's life, of which no reader
/// of the zero range reads past its first 16 bytes and nothing reads the word; its value may start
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
            PushField::CaptureIndexAddress,
            PushField::DispatchRegion,
            PushField::GroupCountsAddress,
            PushField::ReplayRegionAddress,
            PushField::BaseVertexInstance,
            PushField::VerticesPerPrimitive,
            PushField::SlotBindOffset(slot(SlotClass::Buffer, 0)),
            PushField::SlotBindOffset(slot(SlotClass::Buffer, 7)),
            PushField::SlotGuestBase(slot(SlotClass::Buffer, 0)),
            PushField::VertexBufferStride(0),
            PushField::VertexBufferStride(3),
            PushField::CaptureLayout,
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
