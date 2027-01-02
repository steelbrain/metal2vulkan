//! Render pipeline states: the translator's render pipeline of a descriptor's content, its shader
//! modules, and its `VkPipeline`s, one for each topology class drawn.
//! docs/runtime/RENDER-PIPELINES.md says what a state compiles, what its pipelines bake and what
//! waits for a make; this names what holds it.
//!
//! Every state of one content, the translator's key of its descriptor
//! (`Device::queried_render_descriptor_key`), shares one [`RenderCompiled`]: the translation, its
//! shader modules and their `VkPipeline`s. The device's one map of contents (`kernel_map`), which
//! compute states use too, holds each. A content the map does not hold is decoded, for the inputs
//! its functions compile under (`Device::render_stage_inputs`), and lowered, and its record is kept
//! in the cache directory (`crate::cache`).
//!
//! What a `VkPipeline` bakes beside the content is its draws' topology class and [`Raster`]: the
//! depth clip mode, the triangle fill mode, and whether its pass sets sample positions, which one
//! pipeline then serves whatever the positions, dynamic state. A draw in such a pass takes a
//! `VkPipeline` of its class made for custom locations by the first that needs it, as a draw under
//! `Clamp` or `Lines` does.
//!
//! What a draw supplies is the content's [`Draws`]: each function's slots with their accesses, its
//! push fields (addresses, resource IDs and indices of the slots, the fragment function's after the
//! vertex function's), and the vertex buffers its fixed-function vertex input reads.
//!
//! The main `VkPipeline`s are the triangle class's and that of the class the descriptor names. The
//! state's make does everything up to the driver's create of them and answers; the consumer's
//! [`RenderPipelineState::finish_pipeline`] call makes them after, on a thread of its own, or else
//! the first draw that needs each, which waits for it ([`Main`]). No other class is made before a
//! draw of it, as only a draw gives the class.
//!
//! With graphics pipeline libraries (`floor::Capabilities::pipeline_libraries`), each `VkPipeline`
//! is a link of a front and a back ([`Part`]), each made by the first make that takes it and kept
//! with the content ([`Parts`]). Without them each is made whole, and a first draw of another class
//! compiles the content again wherever the driver keeps the class in a pipeline
//! (`dynamicPrimitiveTopologyUnrestricted` false).
//!
//! A post-tessellation content's one `VkPipeline` is the patch class's, its main one. Its draws
//! push the factors' address ([`FieldValue::TessellationFactors`]), the patch indices'
//! ([`FieldValue::PatchIndices`]) and the control points' ([`FieldValue::ControlPointIndices`]),
//! the strides of the descriptor's layouts ([`FieldValue::Word`]), the factor buffer's instance
//! stride ([`FieldValue::TessellationFactorStride`]) and the encoder's factor scale
//! ([`FieldValue::TessellationFactorScale`]). A state made for indirect command buffers with either
//! of the last two is refused ([`RenderPipelineKind::Tessellation`]), as Metal makes none with the
//! scale and no command carries the stride; its control stage reads each command's own scale
//! ([`FieldValue::CommandFactorScale`]).
//!
//! A mesh render pipeline state (`Device::new_mesh_render_pipeline_state`) is a content of its own,
//! compiled at each creation (`Device::compile_mesh_pipeline`), as the translator gives no key of a
//! mesh descriptor before its compile: the device's map of contents and the cache directory's
//! records hold none. Its stages are the object function's (or the translator's launcher, where it
//! has none), the mesh function's and the fragment function's, whose tables are [`OBJECT`],
//! [`MESH`] and [`FRAGMENT`]. Each of its object and mesh stages runs every draw in one workgroup
//! of the state's maximum ([`MeshThreads`]), specialized at the creation, so its one `VkPipeline`
//! is its main one, made as a triangle class's: a mesh pipeline takes no vertex input, input
//! assembly or dynamic topology. The encoder's mesh draws draw it (`crate::mesh_draw`), and only
//! they ([`Refusal::MeshDraw`] for a draw of primitives or patches).

use crate::cache::{self, Kept, Key, Lowerings};
use crate::command_functions::Stated;
use crate::constants::Constants;
use crate::counters::{Counters, FirstUse, Gauge, LibraryPart, Metric, Origin, TranslatorCall};
use crate::device::{lock, Core};
use crate::drawn_clears;
use crate::each_pixel::each_pixel;
use crate::encoder::{
    stepped_lengths, threadgroup_length, BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS,
};
use crate::error::{
    DrawInputCause, Error, Gap, Limit, Refusal, RenderPipelineKind, StageGap, WorkGroupLimit,
};
use crate::fault::{Held, PipelinePart};
use crate::floor::DriverBug;
use crate::hazard::Access;
use crate::kernel_map::{
    under_bindings, Aliases, Chroma, Handles, KernelKey, Kinds, Layered, MadeFor, MEMO_ENTRIES,
};
use crate::last_used::LastUsed;
use crate::made::Made;
use crate::pass::Pass;
use crate::pipeline::{
    access, created_through_cache, extended_slot, kept_addresses, loaded, lower,
    made_through_cache, number_samplers, of_the_device, passes, reads_input_attachments,
    reads_second_planes, slot_usage, slot_value, texture_access, translating, writes_no_more,
    FieldValue, Numbered, WordsRun,
};
use crate::program::Program;
use crate::reaper::{Free, Job};
use crate::ring::CHUNK;
use crate::sampler::constexpr_notes;
use crate::state_ids::{self, PipelineStateId, PipelineStateIdRefused, StateId};
use crate::texture::{LevelViews, TextureObject};
use crate::times::host_time;
use crate::unordered::Early;
use ash::vk;
use metal2vulkan::cache::{Hash256, VariantKey};
use metal2vulkan::device::EnabledCaps;
use metal2vulkan::library::FunctionCompileKey;
use metal2vulkan::metal::vertex::{vertex_alignment, vk_vertex_format};
use metal2vulkan::metal::{
    BindingAccess, PrimitiveTopologyClass, TessellationControlPointIndexType, TextureUsage,
    VertexStepFunction,
};
use metal2vulkan::pipeline::{
    specialize, Axis, BlendColorOrder, BufferKind, CombinedSampler, LinkedFunctions,
    LoweringInputs, MeshPipelineDescriptor, NumberedSampler, PrecisionNote, PushField, PushLoc,
    RenderPipeline, RenderPipelineDescriptor, RenderStageInputs, RuntimeFact, SamplerRef,
    SlotClass, SlotInterface, SlotRef, SpecKey, Stage, StageEntries, StageSource, VertexStride,
};
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// `MTLRenderPipelineState`.
///
/// A cheap handle: clones share one state. A command buffer that draws with it keeps it until it
/// retires. States of one content (the functions, their constant values and linked functions, and
/// the descriptor's fields that change the compile) share its translation and `VkPipeline`s, so a
/// guest that makes one state many times compiles it once; each numbers its own samplers.
#[derive(Clone)]
pub struct RenderPipelineState {
    pub(crate) inner: Arc<RenderInner>,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl RenderPipelineState {
    /// For the tests: the vertex function and the fragment function the state keeps, none for a
    /// stage the consumer compiled or none.
    pub(crate) fn kept_functions(&self) -> [Option<&metal2vulkan::library::Function>; 2] {
        fn function(stage: Option<&StageSource>) -> Option<&metal2vulkan::library::Function> {
            match stage {
                Some(StageSource::Function(f)) => Some(&f.function),
                _ => None,
            }
        }
        match &self.inner.descriptor {
            Some(descriptor) => [
                function(Some(&descriptor.vertex)),
                function(descriptor.fragment.as_ref()),
            ],
            None => [None, None],
        }
    }

    /// For the tests: the bytes the state keeps of its vertex function's library and of its
    /// fragment function's: the whole library where it lives, the function's own module where it
    /// does not, 0 for a stage the consumer compiled or none.
    pub(crate) fn kept_library_bytes(&self) -> [usize; 2] {
        self.kept_functions().map(|f| {
            f.map_or(0, |f| {
                (f.library()).map_or(f.bitcode().len(), |library| library.bytes().len())
            })
        })
    }
}

pub(crate) struct RenderInner {
    /// The list that keeps it (`crate::kept`).
    kept_by: crate::kept::KeptBy,
    /// What the state's content compiles to, shared with every state of that content.
    pub(crate) compiled: Arc<RenderCompiled>,
    /// Its tag ([`RenderPipelineState::set_tag`]), read as an encoder sets the state.
    pub(crate) tag: AtomicU64,
    /// The samplers the state numbers and the indices the consumer gave them.
    pub(crate) numbered: Numbered,
    /// Its number among the states made with the descriptor's `supportIndirectCommandBuffers`;
    /// `None` for any other.
    command: Option<StateId>,
    /// The program has its ID ([`RenderPipelineState::gpu_resource_id`]), or gave a command the
    /// state.
    named: OnceLock<()>,
    /// The descriptor the state was made of (`newRenderPipelineStateWithDescriptor:error:`'s),
    /// whose functions keep their library: the content of a pass that lacks colours past its last
    /// colour attachment, or that fetches a 2D array attachment, is made of a render pipeline
    /// descriptor ([`RenderPipelineState::for_pass`]). `None` for a mesh state
    /// (`newRenderPipelineStateWithMeshDescriptor:options:reflection:error:`'s): no pass makes its
    /// content again.
    descriptor: Option<RenderPipelineDescriptor>,
    /// A mesh state's descriptor: its object, mesh and fragment functions, whose linked functions
    /// number their handles ([`RenderPipelineState::function_handle`]) and which a draw that needs
    /// a texture buffer's swizzle compiles again ([`RenderPipelineState::content`]); none for any
    /// other state.
    mesh: Option<Box<MeshPipelineDescriptor>>,
    /// The state of the content's twin of each [`Fold`] ([`RenderPipelineState::folded`]), taken at
    /// the state's first draw that needs it, or the translator's refusal of it, which every later
    /// such draw of the state answers without lowering again.
    folded: [Made<Result<RenderPipelineState, metal2vulkan::error::Error>>; Fold::KINDS],
    /// The states of this state's contents for a pass or for its draws
    /// ([`RenderPipelineState::for_pass`], [`RenderPipelineState::for_draws`]), each under what it
    /// was made for: the last [`MEMO_ENTRIES`] taken, so a state takes one again with no key of
    /// its descriptor and no lookup of the device's map. A content for a pass taken here keeps the
    /// contents for its draws in its own `taken`, so a state holds up to six contents beside its
    /// own while it lives (two for its passes, each with two for its draws).
    taken: Mutex<LastUsed<Taken, RenderPipelineState>>,
    /// The program of the handle the state was made through (`crate::program`): what lives there
    /// decides what the state is made for and what [`RenderPipelineState::finish_pipeline`] makes. A
    /// draw looks at its queue's.
    program: Arc<Program>,
    /// The state of this state's first content for what its functions reach through a handle alone
    /// ([`Chroma::of_handles`]), and what it is for: made once, by the first draw that needs it or
    /// an earlier [`RenderPipelineState::finish_pipeline`], and held as long as the state.
    asked: Made<(Kinds, RenderPipelineState)>,
    /// The state of this state's content with the map of extended-range textures
    /// (`Kinds::maps`), where its own has none: made once, by the first draw that needs it or
    /// an earlier [`RenderPipelineState::finish_pipeline`], and held as long as the state.
    extended: Made<RenderPipelineState>,
    /// What [`RenderPipelineState::kept_addresses`] answers of the vertex function and of the
    /// fragment function, each once asked.
    kept_addresses: [OnceLock<u32>; 2],
}

/// Who asks for a render content, and so what a lookup and a make of it count as
/// ([`render_pipeline_state`]).
#[derive(Clone, Copy, Default)]
struct Asked {
    /// A render encoder's draw or state set, on its thread.
    encode: bool,
    /// The content holds the map of extended-range textures for a state whose own has none
    /// ([`Metrics::extended_contents`](crate::Metrics)).
    extends: bool,
}

/// What a render state's content beside its own was taken for: a pass whose colours of the
/// first (one bit an index) it lacks, whose colours of the second it fetches through 2D
/// array or 3D views and whose sample positions, where the third is set, its fragment function
/// reads at ([`RenderPipelineState::for_pass`]), a pass of formats or samples it does not name, for
/// a state that rasterizes nothing ([`RenderPipelineState::unrasterized`]), or its draws' bindings
/// and the textures alive in their queue's program, as its content is made for them ([`MadeFor`],
/// [`RenderPipelineState::for_draws`]).
#[derive(PartialEq)]
enum Taken {
    Pass(u8, Layered, bool),
    Unrasterized(crate::render_pass::Form),
    Draws(MadeFor),
}

/// The vertex function's index in a draw's tables, and the fragment function's.
pub(crate) const VERTEX: usize = 0;
pub(crate) const FRAGMENT: usize = 1;
/// A mesh render pipeline state's object function's index in a draw's tables (its launcher's,
/// where it has none), and its mesh function's.
pub(crate) const OBJECT: usize = 2;
pub(crate) const MESH: usize = 3;
/// A draw's tables: [`VERTEX`], [`FRAGMENT`], [`OBJECT`] and [`MESH`].
pub(crate) const TABLES: usize = 4;

/// Where a draw's field goes: a byte offset of the push range, or of a function's parameter block
/// (its table's), which a draw writes into the parameter ring.
#[derive(Clone, Copy)]
pub(crate) enum DrawPlace {
    Push(u32),
    Block(usize, u32),
}

/// The push fields and fixed-function bindings that depend on a buffer slot's offset.
#[derive(Clone, Copy)]
pub(crate) enum OffsetUse {
    Address {
        at: usize,
        mask: u64,
    },
    Bounds(usize),
    /// The vertex binding of this place in the content's, and its [`DrawBinding::mask`].
    Vertex {
        binding: usize,
        mask: u64,
    },
}

const OFFSET_SLOTS: usize = TABLES * BUFFER_SLOTS as usize;

/// A flat index into the offset uses, grouped by stage and buffer slot.
pub(crate) struct OffsetLayout {
    starts: [usize; OFFSET_SLOTS + 1],
    uses: Vec<OffsetUse>,
    writable: [u32; TABLES],
}

impl OffsetLayout {
    pub(crate) fn new(
        fields: &[(DrawPlace, usize, FieldValue)],
        bindings: &[DrawBinding],
        pulled: &[PulledBuffer],
        buffers: &[(usize, u32, Access)],
    ) -> Self {
        // An offset a draw rounds down is one the fast path leaves, as one it refuses.
        let rounds = |table: usize, slot: u32| {
            (pulled.iter())
                .find(|pulled| table == VERTEX && pulled.index == slot)
                .map_or(0, |pulled| pulled.mask)
        };
        let mut uses: Vec<_> = fields
            .iter()
            .filter_map(|&(place, table, value)| {
                let DrawPlace::Push(at) = place else {
                    return None;
                };
                let (slot, used) = match value {
                    FieldValue::BufferAddress { slot, mask } => (
                        slot,
                        OffsetUse::Address {
                            at: at as usize,
                            mask: mask | rounds(table, slot),
                        },
                    ),
                    FieldValue::BufferBounds(slot) => (slot, OffsetUse::Bounds(at as usize)),
                    _ => return None,
                };
                (slot < BUFFER_SLOTS).then_some((Self::index(table, slot), used))
            })
            .chain(bindings.iter().enumerate().filter_map(|(binding, bound)| {
                let mask = bound.mask;
                (bound.index < BUFFER_SLOTS).then_some((
                    Self::index(VERTEX, bound.index),
                    OffsetUse::Vertex { binding, mask },
                ))
            }))
            .collect();
        uses.sort_unstable_by_key(|&(slot, _)| slot);
        let mut starts = [0; OFFSET_SLOTS + 1];
        for &(slot, _) in &uses {
            starts[slot + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut writable = [0; TABLES];
        for &(table, slot, access) in buffers {
            if access.writes() && slot < BUFFER_SLOTS {
                writable[table] |= 1 << slot;
            }
        }
        Self {
            starts,
            uses: uses.into_iter().map(|(_, used)| used).collect(),
            writable,
        }
    }

    fn index(table: usize, slot: u32) -> usize {
        table * BUFFER_SLOTS as usize + slot as usize
    }

    // Inlined: each draw behind a moved buffer asks it for each.
    #[inline(always)]
    pub(crate) fn uses(&self, table: usize, slot: u32) -> &[OffsetUse] {
        let index = Self::index(table, slot);
        &self.uses[self.starts[index]..self.starts[index + 1]]
    }

    pub(crate) fn writes(&self, dirty: [u32; TABLES]) -> bool {
        (dirty.iter().zip(&self.writable)).any(|(&dirty, &writable)| dirty & writable != 0)
    }
}

/// The tables of an [`IdLayout`]: the vertex function's and the fragment function's. An object or a
/// mesh function's draws fill their push bytes each.
const ID_TABLES: usize = FRAGMENT + 1;

/// Where the push range holds the resource ID of each texture and sampler slot from which a draw
/// takes that ID, a texture's size beside it, and nothing else: another plain texture ([`crate::texture::TextureInner::plain`]),
/// or another sampler state, at the slot moves those bytes alone. At a slot the functions do
/// not name it moves nothing.
pub(crate) struct IdLayout {
    /// Each slot's word of the push range, by table; [`UNNAMED`](Self::UNNAMED) for a slot its
    /// function does not name, and [`NOWHERE`](Self::NOWHERE) for one it stores to or reads as
    /// storage, one of which it takes another field (a level count, the channels an integer write
    /// saturates to, a bicubic filter's treatment), and one whose reads may go through an input
    /// attachment ([`Draws::in_place_textures`]).
    textures: [[u8; TEXTURE_SLOTS as usize]; ID_TABLES],
    samplers: [[u8; SAMPLER_SLOTS as usize]; ID_TABLES],
    /// Each texture slot's word of the push range that holds its texture's size
    /// ([`FieldValue::TextureSize`]), by table; [`UNNAMED`](Self::UNNAMED) where none does.
    sizes: [[u8; TEXTURE_SLOTS as usize]; ID_TABLES],
}

/// What a draw takes of another plain texture, or of another sampler state, at a slot.
#[derive(Clone, Copy)]
pub(crate) enum IdPlace {
    /// Its resource ID, at byte `id` of the push range, and a texture's size at byte `size`, where
    /// its function reads it.
    Push { id: usize, size: Option<usize> },
    /// Nothing: the functions do not name the slot.
    Unnamed,
}

impl IdLayout {
    const NOWHERE: u8 = u8::MAX;
    const UNNAMED: u8 = u8::MAX - 1;

    /// The layout of a content of `fields`, all in its push range, whose texture slots, each with
    /// what it asks of its texture, are `usages`, and may be read `in_place` by its fragment
    /// function.
    fn new(
        fields: &[(DrawPlace, usize, FieldValue)],
        usages: &[(usize, u32, TextureUsage)],
        in_place: &[u32],
    ) -> IdLayout {
        let mut layout = IdLayout {
            textures: [[Self::UNNAMED; TEXTURE_SLOTS as usize]; ID_TABLES],
            samplers: [[Self::UNNAMED; SAMPLER_SLOTS as usize]; ID_TABLES],
            sizes: [[Self::UNNAMED; TEXTURE_SLOTS as usize]; ID_TABLES],
        };
        // The slots a field named so far, by table: the textures', then the samplers'.
        let mut named = [[0u128; ID_TABLES]; 2];
        // A slot of a second field has no place.
        let once = |held: &mut u8, named: &mut u128, slot: u32, word| {
            *held = match *named >> slot & 1 {
                0 => word,
                _ => Self::NOWHERE,
            };
            *named |= 1 << slot;
        };
        for &(place, table, value) in fields {
            let word = match place {
                DrawPlace::Push(at) if at.is_multiple_of(4) => (u8::try_from(at / 4).ok())
                    .filter(|&word| word < Self::UNNAMED)
                    .unwrap_or(Self::NOWHERE),
                _ => Self::NOWHERE,
            };
            let (slot, word) = match value {
                FieldValue::TextureId(slot) => (slot, word),
                FieldValue::TextureSize(slot) if word != Self::NOWHERE => {
                    if let Some(held) = Self::slot_mut(&mut layout.sizes, table, slot) {
                        *held = word;
                    }
                    continue;
                }
                FieldValue::IntegerChannels(slot)
                | FieldValue::BicubicTexels(slot)
                | FieldValue::TextureLevels(slot)
                | FieldValue::TextureSize(slot)
                | FieldValue::TextureLevelBase(slot)
                | FieldValue::TextureWordBase(slot)
                | FieldValue::TexelBufferMemory(slot)
                | FieldValue::TextureRows(slot) => (slot, Self::NOWHERE),
                FieldValue::SamplerId(slot) => {
                    if let Some(held) = Self::slot_mut(&mut layout.samplers, table, slot) {
                        once(held, &mut named[1][table], slot, word);
                    }
                    continue;
                }
                _ => continue,
            };
            if let Some(held) = Self::slot_mut(&mut layout.textures, table, slot) {
                once(held, &mut named[0][table], slot, word);
            }
        }
        let in_place = (in_place.iter()).map(|&slot| (FRAGMENT, slot, false));
        let used = (usages.iter())
            .map(|&(table, slot, asked)| (table, slot, asked == TextureUsage::SHADER_READ));
        for (table, slot, sampled) in used.chain(in_place) {
            if let Some(held) = Self::slot_mut(&mut layout.textures, table, slot) {
                // A slot the function uses through no field is not one it does not name.
                if !sampled || *held == Self::UNNAMED {
                    *held = Self::NOWHERE;
                }
            }
        }
        layout
    }

    fn slot_mut<const N: usize>(
        words: &mut [[u8; N]; ID_TABLES],
        table: usize,
        slot: u32,
    ) -> Option<&mut u8> {
        words.get_mut(table)?.get_mut(slot as usize)
    }

    /// Where slot `slot`'s ID is by `words`; `None` where a draw may take more of the slot.
    fn place<const N: usize>(
        words: &[[u8; N]; ID_TABLES],
        table: usize,
        slot: u32,
    ) -> Option<IdPlace> {
        match *words.get(table)?.get(slot as usize)? {
            Self::NOWHERE => None,
            Self::UNNAMED => Some(IdPlace::Unnamed),
            word => Some(IdPlace::Push {
                id: 4 * usize::from(word),
                size: None,
            }),
        }
    }

    /// Where the ID of texture slot `slot` of `table` is, and its size.
    pub(crate) fn texture(&self, table: usize, slot: u32) -> Option<IdPlace> {
        let mut place = Self::place(&self.textures, table, slot)?;
        if let IdPlace::Push { size, .. } = &mut place {
            let word = self.sizes[table][slot as usize];
            *size = (word != Self::UNNAMED).then_some(4 * usize::from(word));
        }
        Some(place)
    }

    /// Where the ID of sampler slot `slot` of `table` is.
    pub(crate) fn sampler(&self, table: usize, slot: u32) -> Option<IdPlace> {
        Self::place(&self.samplers, table, slot)
    }
}

/// A fixed-function vertex binding of a content.
#[derive(Clone, Copy)]
pub(crate) struct DrawBinding {
    /// Its Vulkan binding.
    pub(crate) binding: u32,
    /// The vertex buffer index it reads.
    pub(crate) index: u32,
    /// Its stride.
    pub(crate) stride: BindingStride,
    /// The largest component size of an attribute it holds (of the whole format for a packed one),
    /// less 1: Vulkan's vertex input fetches at no address off it, and a draw rounds the bind's
    /// address down to it, as an Apple M3 Max does (the conformance suite's
    /// `vertex-offset-misaligned`).
    pub(crate) mask: u64,
    /// Where its attributes end in a vertex's record.
    pub(crate) end: u32,
    /// It steps once a vertex, not once an instance or a number of them.
    pub(crate) per_vertex: bool,
}

/// A vertex buffer the vertex function of a content fetches attributes from itself, and reads for
/// nothing else (`BufferSlot::attributes_alone`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PulledBuffer {
    /// The vertex buffer index.
    pub(crate) index: u32,
    /// [`DrawBinding::mask`] of the attributes fetched there.
    pub(crate) mask: u64,
    /// Where they end in a vertex's record.
    pub(crate) end: u32,
    /// Their layout's stride, 0 for one whose record is every vertex's; `None` is the bind's
    /// (`MTLBufferLayoutStrideDynamic`).
    pub(crate) stride: Option<u32>,
    /// They step once a vertex, or not at all, and not once an instance or a number of them.
    pub(crate) per_vertex: bool,
}

/// Where a fixed-function vertex binding's stride comes from.
#[derive(Clone, Copy)]
pub(crate) enum BindingStride {
    /// The descriptor's, which the content's pipelines bake, or, where the content's strides are
    /// dynamic state ([`Draws::strides`]), which each draw binds.
    Static(u32),
    /// The bind's (`MTLBufferLayoutStrideDynamic`), which each draw binds as dynamic state, held
    /// to what Vulkan's vertex input fetches at: a multiple of `alignment`, the largest component
    /// size of an attribute the binding holds (of the whole format for a packed one), and 0 or at
    /// least `end`, where its attributes end.
    PerBind { alignment: u32, end: u32 },
}

impl BindingStride {
    /// Whether Vulkan's vertex input fetches at `stride`, a slot's last bind's, under `most`, the
    /// device's `maxVertexInputBindingStride`; the descriptor's own always is.
    pub(crate) fn fetches(self, stride: u64, most: u32) -> bool {
        match self {
            BindingStride::Static(_) => true,
            BindingStride::PerBind { alignment, end } => {
                stride <= u64::from(most)
                    && stride.is_multiple_of(u64::from(alignment))
                    && (stride == 0 || stride >= u64::from(end))
            }
        }
    }
}

/// What a draw takes of what is bound where the pipeline state before it was another, slot by slot,
/// of a content whose draws take nothing else: its push range holds the addresses and the bounds of
/// buffers, the IDs of textures it only reads and of samplers, textures' sizes, and words that are
/// the state's ([`Draws::taken`]). So such a draw looks once at each buffer, for its alignment, its
/// memory and its places together. A field of the content is in one of the lists, once.
pub(crate) struct Bindings {
    /// The push range, with the content's own words in it.
    pub(crate) push: Box<[u8]>,
    /// Where the zero range's address goes ([`FieldValue::ZeroAddress`]).
    pub(crate) zero: Vec<u16>,
    /// Where the ID of each constexpr sampler of the state's goes, and which it is
    /// ([`FieldValue::ConstexprSampler`]).
    pub(crate) constexprs: Vec<(u16, u16)>,
    /// Each buffer slot a function or a vertex binding takes, whose places [`OffsetLayout::uses`]
    /// gives.
    pub(crate) buffers: Vec<(u8, u8)>,
    /// Each texture slot's ID's place, and that of each texture's size.
    pub(crate) textures: Vec<SlotPlace>,
    pub(crate) sizes: Vec<SlotPlace>,
    /// Each sampler slot's ID's place.
    pub(crate) samplers: Vec<SlotPlace>,
}

/// A place of the push range, and the table and the slot what goes there is of.
type SlotPlace = (u16, u8, u8);

impl Bindings {
    /// That of the content of `draws`; none where a draw of it may ask more: a field of another
    /// kind, one in a parameter block, a stride each bind sets, or a texture looked at for more
    /// than its ID.
    fn of(draws: &Draws) -> Option<Bindings> {
        if !draws.plain || draws.asks_textures || draws.strides || draws.reaches_commands {
            return None;
        }
        let mut taken = Bindings {
            push: vec![0; draws.push_len.next_multiple_of(4) as usize].into(),
            zero: Vec::new(),
            constexprs: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            sizes: Vec::new(),
            samplers: Vec::new(),
        };
        for &(place, table, value) in &draws.fields {
            let DrawPlace::Push(at) = place else {
                return None;
            };
            let (at, table) = (u16::try_from(at).ok()?, table as u8);
            let of = |slot: u32| Some((at, table, u8::try_from(slot).ok()?));
            match value {
                // Among the buffers its functions use.
                FieldValue::BufferAddress { .. } | FieldValue::BufferBounds(_) => {}
                FieldValue::ZeroAddress => taken.zero.push(at),
                FieldValue::ConstexprSampler(which) => {
                    taken.constexprs.push((at, u16::try_from(which).ok()?));
                }
                FieldValue::TextureId(slot) => taken.textures.push(of(slot)?),
                FieldValue::TextureSize(slot) => taken.sizes.push(of(slot)?),
                FieldValue::SamplerId(slot) => taken.samplers.push(of(slot)?),
                FieldValue::Word(word) => {
                    let at = usize::from(at);
                    (taken.push.get_mut(at..at + 4)?).copy_from_slice(&word.to_le_bytes());
                }
                _ => return None,
            }
        }
        let used = draws.buffers.iter().map(|&(table, slot, _)| (table, slot));
        let named = (draws.addresses.slots.iter()).map(|&(table, slot, _)| (table, slot));
        let fetched = draws.bindings.iter().map(|binding| (VERTEX, binding.index));
        for (table, slot) in used.chain(named).chain(fetched) {
            let slot = u8::try_from(slot)
                .ok()
                .filter(|&slot| u32::from(slot) < BUFFER_SLOTS)?;
            taken.buffers.push((table as u8, slot));
        }
        taken.buffers.sort_unstable();
        taken.buffers.dedup();
        // A slot whose bounds alone it reads is one a function uses.
        debug_assert!(draws.fields.iter().all(|&(_, table, value)| match value {
            FieldValue::BufferBounds(slot) => taken.buffers.contains(&(table as u8, slot as u8)),
            _ => true,
        }));
        Some(taken)
    }
}

/// The fields of a content ([`Draws::fields`]) that hold an address a draw looks at where its
/// bindings or its pipeline state changed, apart from the rest: a draw that reads many textures
/// has few of them.
#[derive(Default)]
pub(crate) struct Addresses {
    /// Each [`FieldValue::BufferAddress`], in the fields' order: its table, slot and mask.
    pub(crate) slots: Vec<(usize, u32, u64)>,
    /// A field is [`FieldValue::ZeroAddress`].
    pub(crate) zero: bool,
    /// A field is [`FieldValue::IndirectRange`].
    pub(crate) whole: bool,
    /// The device's tables whose addresses are among the fields, a bit each (`IndexTable::bit`):
    /// those a draw makes first. `levels` says of the same fields which runs it names in them.
    pub(crate) tables: u8,
    /// A field is [`FieldValue::HandleLevels`], and one is [`FieldValue::HandleWords`]: a bit each,
    /// [`LevelViews`]'s.
    pub(crate) levels: u8,
}

impl Addresses {
    pub(crate) fn of(fields: &[(DrawPlace, usize, FieldValue)]) -> Addresses {
        let tables = crate::pipeline::tables_of(fields.iter().map(|&(_, _, value)| value));
        let mut of = Addresses {
            tables,
            ..Addresses::default()
        };
        for &(_, table, value) in fields {
            match value {
                FieldValue::BufferAddress { slot, mask } => of.slots.push((table, slot, mask)),
                FieldValue::ZeroAddress => of.zero = true,
                FieldValue::IndirectRange => of.whole = true,
                FieldValue::HandleLevels => of.levels |= 1 << LevelViews::Own as u8,
                FieldValue::HandleWords => of.levels |= 1 << LevelViews::Words as u8,
                _ => {}
            }
        }
        of
    }
}

/// What a draw of a content supplies, from the translator.
pub(crate) struct Draws {
    /// The constant data of each function whose module holds none of it, by its function's table.
    pub(crate) constant_data: Vec<(usize, Constants)>,
    /// Each buffer slot a function uses: its function's table ([`VERTEX`], [`FRAGMENT`],
    /// [`OBJECT`] or [`MESH`]), its index and its access.
    pub(crate) buffers: Vec<(usize, u32, Access)>,
    /// Each texture slot a function uses, likewise.
    pub(crate) textures: Vec<(usize, u32, Access)>,
    /// The same slots, a bit each, by table.
    pub(crate) texture_slots: [u128; TABLES],
    /// Each texture slot a function only queries, with its function, sorted: its interface entry
    /// samples, reads and writes nothing (`TextureAccess`), as a query of its width, height,
    /// depth, array length, level count or sample count reads no texel. A draw reads no
    /// attachment of its pass through one (`crate::render_encoder`'s `attachment_reads`).
    pub(crate) queried: Vec<(usize, u32)>,
    /// Each texture buffer slot a function uses, with its function: where a texture buffer held as
    /// words is bound at one, a draw of a content with a words twin runs it
    /// ([`RenderCompiled::binds_words`]).
    pub(crate) texel_buffers: Vec<(usize, u32)>,
    /// Each texture slot a function uses, with its function and the usage Metal asks of the
    /// texture bound there (`crate::pipeline::slot_usage`).
    pub(crate) usages: Vec<(usize, u32, TextureUsage)>,
    /// The slots of `textures` a function reaches through a storage image or writes: of the texture
    /// at any other slot a draw asks a shader-read usage alone.
    pub(crate) stored: Vec<(usize, u32, Access)>,
    /// The texture slots each function samples, gathers or reads as `float` through a sampled
    /// image, bit `i` slot `i`: those whose texels a content with the map of extended-range
    /// textures maps (`Kinds::maps`).
    pub(crate) extended_slots: [u128; TABLES],
    /// Each texture slot a function reads through its storage image (`TextureSlot::storage`, a
    /// `read_write` slot it reads), with its function, which takes no swizzle: the content lowered
    /// for a swizzled texture bound there applies it.
    pub(crate) storage_reads: Vec<(usize, u32)>,
    /// Each texture slot whose storage image a function declares without a format, with its
    /// function (`crate::pipeline::Interface`'s `formatless`).
    pub(crate) formatless: Vec<(usize, u32)>,
    /// The fragment function's texture slots it reads only at the fragment's own pixel
    /// (`StageModule::own_pixel_textures`), sorted: what a draw copies of an attachment it reads
    /// through one on a device without the attachment feedback loop (`crate::shadow`).
    pub(crate) own_pixel: Vec<u32>,
    /// The colour attachments the fragment function reads at its own pixel (`[[color(n)]]`)
    /// through the element a draw pushes for each (`PushField::FetchedColor`), sorted: each an
    /// attachment read of the pass through its texture's second element, ordered after every
    /// earlier draw of the pass (`crate::render_encoder`).
    pub(crate) fetched: Vec<u32>,
    /// The colours of `fetched` whose alpha plane the fragment function reads too, through the
    /// set-2 element a draw pushes for each (`PushField::FetchedPlane`), sorted: each an
    /// `RGB10A8_2P_XR10` attachment whose plane the pass renders in the feedback layout
    /// (`crate::render_encoder`).
    pub(crate) planes_fetched: Vec<u32>,
    /// The colours the fragment function reads through its input attachment where the word a draw
    /// pushes for it says so (`StageInterface::in_place_colors`), sorted: both framebuffer-fetched
    /// colours (`fetched`) on a device without the attachment feedback loop and 32-bit float
    /// shader-blended colours (which may appear here without `fetched`), where the pass renders
    /// each colour as its own input (`crate::render_pass::own_input`).
    pub(crate) in_place_colors: Vec<u32>,
    /// The slots of `own_pixel` whose texel reads read the input attachment of the colour their
    /// resource ID's word names where it says so (`StageInterface::in_place_textures`), sorted: on
    /// a device without the attachment feedback loop, a draw reads such a slot's texture in place
    /// where it is the image, first level and layer, format, identity components and 2D type of a
    /// colour the pass renders as its own input (`docs/RESOURCE-ID.md`).
    pub(crate) in_place_textures: Vec<u32>,
    /// Each texture slot a function samples through a bicubic constexpr sampler, with its
    /// function: the slots whose `PushField::BicubicTexels` a draw writes from the bound texture,
    /// and whose texture a draw's checks refuse where the filter's treatment of its format is not
    /// established (`Gap::BicubicTexels`). Empty for every other content.
    pub(crate) bicubic: Vec<(usize, u32)>,
    /// Each texture slot a function writes or reads at a level other than the constant 0, or updates
    /// `ulong` texels of, with its function: the slots whose `PushField::TextureLevelBase` or
    /// `PushField::TextureWordBase` a draw writes, the first element of the bound texture's run of
    /// level elements of those views, which a draw's checks hold first. Empty for every other
    /// content.
    pub(crate) levels: Vec<(usize, u32, LevelViews)>,
    /// Each fixed-function vertex binding: its binding, the vertex buffer index it reads, and its
    /// stride.
    pub(crate) bindings: Vec<DrawBinding>,
    /// The vertex buffers whose attributes the vertex function fetches itself
    /// (`VertexInputState::pulled`) and which it reads for nothing else, in their order: a draw
    /// gives it a bind's offset there rounded down, as vertex input fetches at one. None where the
    /// function is post-tessellation, whose attributes no record on Metal reads at an offset off
    /// their alignment.
    pub(crate) pulled: Vec<PulledBuffer>,
    /// Whether a binding's stride is set per bind (`MTLBufferLayoutStrideDynamic`): the
    /// content's pipelines take every binding's stride as dynamic state
    /// (`VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`), and each draw binds its vertex buffers
    /// with their strides (`vkCmdBindVertexBuffers2`).
    pub(crate) strides: bool,
    /// Whether a function reads through an address that is not one of its slots.
    pub(crate) reads_unbound: bool,
    /// The order of Metal's blend color in the draws' blend constants
    /// (`GraphicsState::blend_color_order`).
    pub(crate) blend_color_order: BlendColorOrder,
    /// Whether the fragment function reads the encoder's blend color (`PushField::BlendColor`).
    pub(crate) pushes_blend_color: bool,
    /// Why, where a stage before the fragments may touch what an earlier pass rendered, or write what
    /// an earlier command reads: it uses a texture slot, writes memory, or reads through something
    /// other than its slots. A pass that draws it waits for the passes before
    /// it with every stage (`crate::unordered`). Counter samples between a pass's stages, which the
    /// runtime does not take, would ask it of their pass too: the vertex stage's time would else
    /// hold no wait for the passes before.
    pub(crate) early: Option<Early>,
    /// Whether a function copies render commands (`RuntimeFact::CommandCopies`): what they hold goes
    /// to the buffers it may write (`crate::command_functions`).
    pub(crate) copies_commands: bool,
    /// What its functions encode that no command's record holds, which each draw joins to the
    /// buffers they may write (`crate::command_functions`).
    pub(crate) encodes: Stated,
    /// Whether a function does either, asked once where the facts are found.
    pub(crate) reaches_commands: bool,
    /// Whether a function may read, sample or gather a `float` colour texture through a handle
    /// (`PipelineInterface::handle_float_images`): while a 4:2:2 texture lives in its program, a
    /// draw runs the content lowered under `LoweringInputs::chroma_handles`, and while a texture
    /// with a second plane lives, its content lowered under `LoweringInputs::two_plane_handles`,
    /// and while one of `BGR10_XR_sRGB` lives, its content lowered under
    /// `LoweringInputs::xr_srgb_handles`.
    pub(crate) handle_float_images: bool,
    /// Whether a stage's function may write a plain 2D texture as `float` through a handle
    /// (`PipelineInterface::handle_float_writes`): it runs its content lowered under
    /// `LoweringInputs::padded_handles` while a padded 10-bit plane lives, as one that reads one so.
    pub(crate) handle_float_writes: bool,
    /// Whether a function may read a texture buffer through a handle
    /// (`PipelineInterface::handle_texel_reads`): while one that reads through a swizzle lives in
    /// its queue's program, a draw runs the content lowered under `LoweringInputs::texel_swizzles`.
    pub(crate) handle_texel_reads: bool,
    /// Whether a function may sample a colour texture through a sampler it reaches through a handle
    /// (`PipelineInterface::handle_samplers`): while a sampler state that reads a border lives
    /// beside an extended-range texture, a draw runs the content lowered under
    /// `LoweringInputs::extended_borders`.
    pub(crate) handle_samplers: bool,
    /// Whether each table's function looks up the swizzle of a texture buffer it reads
    /// (`PushField::TexelSwizzles`).
    pub(crate) texel_swizzles: [bool; TABLES],
    /// Whether a function reads set 2, the second-plane array
    /// (`crate::pipeline::reads_second_planes`): the content's pipelines are made with the
    /// device's second layout, and a draw of it binds set 2 first where its command buffer has
    /// not.
    pub(crate) planes: bool,
    /// Whether the fragment function reads set 3, the input attachments
    /// (`crate::pipeline::reads_input_attachments`): the content's pipelines are made with the
    /// device's layout of them, and a draw of it binds its pass's set 3 first.
    pub(crate) inputs: bool,
    /// Whether a function writes through an address that is not one of its slots.
    pub(crate) writes_unbound: bool,
    /// Whether a function may reach a texture through its storage image through something other
    /// than its slots (`PipelineInterface::unbound_storage_textures`): an argument buffer's
    /// `access::write` or `access::read_write` texture, a resource ID.
    pub(crate) unbound_storage: bool,
    /// Whether a function may write a texture so (`PipelineInterface::writes_unbound_textures`).
    pub(crate) writes_handles: bool,
    /// Whether a draw looks at what is bound to its texture slots for more than their IDs: it
    /// writes one, reads one as storage, samples one through a bicubic filter or names one's levels,
    /// or [`unbound_storage`](Self::unbound_storage).
    pub(crate) asks_textures: bool,
    /// Whether a function may reach a resource through something other than its slots, for any
    /// use (`PipelineInterface::reaches_unbound_handles`): a command buffer that draws it holds
    /// every release committed after it until it retires (`crate::command::Gpu::unbound`).
    pub(crate) reaches_unbound: bool,
    /// Whether a function writes memory (`PipelineInterface::writes_memory`).
    pub(crate) writes_memory: bool,
    /// Whether the images its functions touch are those its texture slots hold, which they only
    /// read, and they write no memory: a pass whose first draw touches nothing earlier passes wrote
    /// may run beside them (`crate::unordered`).
    pub(crate) slots_alone: bool,
    /// The bytes of the push range the functions read, from 0.
    pub(crate) push_len: u32,
    /// Each field: where it goes, the tables it reads, and its value.
    pub(crate) fields: Vec<(DrawPlace, usize, FieldValue)>,
    /// The addresses among them that a draw looks at before it fills its push bytes.
    pub(crate) addresses: Addresses,
    /// Offset-dependent push fields and vertex bindings of a draw with no spilled block.
    pub(crate) offsets: Option<Box<OffsetLayout>>,
    /// Where such a draw's push range holds its textures' and its sampler states' IDs.
    pub(crate) ids: Option<Box<IdLayout>>,
    /// What a draw takes of what is bound, where it takes nothing else.
    pub(crate) taken: Option<Box<Bindings>>,
    /// A field is a storage texture's level count or first level element
    /// ([`FieldValue::TextureLevels`], [`FieldValue::TextureLevelBase`]).
    pub(crate) pushes_levels: bool,
    /// Each function's parameter block, where its fields spill past its share of the push range:
    /// its length, and the push offset of its address (`PushField::ArgumentTableAddress`).
    pub(crate) blocks: [Option<(u32, u32)>; TABLES],
    /// Whether a function has one.
    pub(crate) spills: bool,
    /// Whether a draw must be at base instance 0: a binding has a divisor other than 1 and the
    /// device does not report `supportsNonZeroFirstInstance` (VUID-vkCmdDraw-pNext-09461).
    pub(crate) first_instance_zero: bool,
    /// Whether the vertex function is post-tessellation: the content draws patches alone, through
    /// its patch-class `VkPipeline`, and reads the encoder's tessellation factor buffer.
    pub(crate) patches: bool,
    /// Whether the control stage reads the tessellation factor buffer's instance stride: a
    /// per-instance factor step function.
    pub(crate) factor_stride: bool,
    /// Whether the control stage reads the encoder's tessellation factor scale
    /// (`tessellationFactorScaleEnabled`).
    pub(crate) factor_scale: bool,
    /// A post-tessellation vertex function's control-point index type
    /// (`tessellationControlPointIndexType`), `None` for any other function: other than `None`,
    /// the content draws indexed patches alone, whose control stage reads each control point's
    /// index at the address a draw pushes ([`FieldValue::ControlPointIndices`]); `None`, plain
    /// patches alone.
    pub(crate) control_point_index_type: TessellationControlPointIndexType,
    /// Whether a function reads its command's record (`PushField::IndirectRecords`,
    /// `crate::indirect::RecordDraws`), which a direct draw supplies too.
    pub(crate) records: bool,
    /// Whether each function of a mesh state that reads its region or a buffer slot reads its
    /// command's record (`LoweringInputs::mesh_records`), as one the consumer compiled does not.
    pub(crate) mesh_records: bool,
    /// Whether it does so for patches, whose record holds their addresses.
    pub(crate) patch_records: bool,
    /// Whether the vertex function writes `[[viewport_array_index]]`
    /// (`GraphicsState::writes_viewport_index`): its primitives reach every viewport the encoder
    /// set, where any other function's reach viewport 0.
    pub(crate) selects_viewport: bool,
    /// The colour location the fragment function writes its stencil output to on a device without
    /// stencil export (`RuntimeFact::StencilValues`), whose attachment the pass's rendering holds
    /// for each draw of the content (`crate::stencil_values`).
    pub(crate) stencil_values: Option<StencilOutput>,
    /// Whether a draw of the content asks nothing that its base instance or the stencil reference
    /// may change, and nothing each draw does again: it reads no patches' record, takes any base
    /// instance, writes no stencil value, copies no commands and pushes no level
    /// element
    /// (`crate::render_encoder`'s `settles`). What it may reach past its slots, each draw looks at
    /// ([`RenderCompiled::past_slots`]).
    pub(crate) lasts: bool,
    /// Whether what a draw of the content asks beside that is its bound resources alone, in a pass
    /// whose draws read no attachment: it writes no memory, reaches no storage image past its
    /// slots, reads no attachment, set 2 or set 3, spills no parameter block and rasterizes
    /// (`crate::render_encoder`'s `facts_again`, which looks at what it reads past its slots and at
    /// the stages its pass waits with).
    pub(crate) plain: bool,
}

/// A fragment function's stencil output that goes to a colour location ([`Draws::stencil_values`]).
#[derive(Clone, Copy)]
pub(crate) struct StencilOutput {
    /// The location.
    pub(crate) color: u32,
    /// The push offset of the word that says what each face writes there
    /// (`PushField::StencilFaces`).
    pub(crate) at: u32,
    /// Whether a draw may run again, as the function writes no colour and no memory
    /// (`PrecisionNote::StencilOutputOverlap`), nor an object or mesh function memory.
    pub(crate) again: bool,
}

impl Draws {
    /// Whether the vertex function reads a fold of its position that `pushed` names, or every
    /// viewport's of each fold it was lowered for ([`FieldValue::ViewportFolds`]).
    fn folds(&self, pushed: impl Fn(FieldValue) -> bool) -> bool {
        (self.fields.iter())
            .any(|&(_, _, value)| pushed(value) || matches!(value, FieldValue::ViewportFolds))
    }

    /// Whether every image its functions may read or write, but the pass's own attachments, is at a
    /// slot of [`textures`](Self::textures), which they read alone, and no function writes memory:
    /// what a draw touches is then what its slots hold ([`slots_alone`](Self::slots_alone)).
    ///
    /// Every field is named, with no `..`: a new one is said here to reach nothing more, or the
    /// runtime does not compile.
    fn reaches_slots_alone(&self) -> bool {
        let Draws {
            stored,
            reads_unbound,
            writes_unbound,
            unbound_storage,
            reaches_unbound,
            writes_memory,
            copies_commands,
            encodes,
            handle_float_images,
            handle_float_writes,
            handle_texel_reads,
            handle_samplers,
            // What a draw reads of buffers: a write of one orders itself (`crate::unordered`).
            constant_data: _,
            buffers: _,
            queried: _,
            // Each such write goes through a storage image, which `unbound_storage` names.
            writes_handles: _,
            texel_buffers: _,
            usages: _,
            extended_slots: _,
            storage_reads: _,
            formatless: _,
            own_pixel: _,
            bicubic: _,
            levels: _,
            bindings: _,
            pulled: _,
            strides: _,
            blend_color_order: _,
            pushes_blend_color: _,
            texel_swizzles: _,
            push_len: _,
            fields: _,
            addresses: _,
            offsets: _,
            ids: _,
            taken: _,
            pushes_levels: _,
            blocks: _,
            spills: _,
            first_instance_zero: _,
            patches: _,
            factor_stride: _,
            factor_scale: _,
            control_point_index_type: _,
            records: _,
            mesh_records: _,
            patch_records: _,
            selects_viewport: _,
            stencil_values: _,
            // What it reads of its pass's attachments, which the pass answers for.
            fetched: _,
            planes_fetched: _,
            in_place_colors: _,
            in_place_textures: _,
            inputs: _,
            // The slots, the second planes of what they hold, and what is answered from other
            // fields.
            textures: _,
            texture_slots: _,
            planes: _,
            early: _,
            reaches_commands: _,
            asks_textures: _,
            lasts: _,
            plain: _,
            slots_alone: _,
        } = self;
        stored.is_empty()
            && encodes.is_empty()
            && !(*reads_unbound || *writes_unbound || *unbound_storage || *reaches_unbound)
            && !(*writes_memory || *copies_commands)
            && !(*handle_float_images || *handle_float_writes)
            && !(*handle_texel_reads || *handle_samplers)
    }

    /// What its functions may reach through a handle that only a content lowered for it reads or
    /// writes as Metal does.
    pub(crate) fn through_handles(&self) -> Handles {
        Handles {
            reads: self.handle_float_images,
            writes: self.handle_float_writes,
            texels: self.handle_texel_reads,
            samplers: self.handle_samplers,
            border: true,
        }
    }
}

/// The state Vulkan 1.3 lets a draw set, which every render `VkPipeline` takes as dynamic.
const DYNAMIC: [vk::DynamicState; 17] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::BLEND_CONSTANTS,
];

/// What one render pipeline content compiles to, shared by every state of it and held by the
/// device's map of contents until the map forgets it.
pub(crate) struct RenderCompiled {
    core: Arc<Core>,
    /// What it was made from, for the device's slowest pipeline makes
    /// ([`Counters::slow_pipelines`]): its maker sets it once the content is made.
    origin: Origin,
    /// The content's modules and `VkPipeline`s of the own inputs form, its only form on a device
    /// with the attachment feedback loop.
    own: FormSets,
    /// On a device without the loop, those of the no inputs form (`crate::render_pass`), which a
    /// draw of a pass of that form takes: of the content's own modules where its fragment function
    /// reads no input attachment, else of its second translation's, lowered without them
    /// (`VariantKey::input_attachments` false), which reads every attachment through the copy
    /// form. The first draw that takes one of its `VkPipeline`s makes it, but the main ones that
    /// [`finish`](Self::finish) makes. Absent on a device with the loop, for a fragment function
    /// that requires an ordered input attachment, and for one that needs a second plane's input
    /// attachment.
    bare: Option<FormSets>,
    /// The fixed-function state every `VkPipeline` of the content takes.
    fixed: Fixed,
    /// The graphics pipeline libraries every `VkPipeline` of the content links, its words twin's
    /// and its no inputs form's included, on a device with them (`floor::Capabilities::pipeline_libraries`);
    /// none elsewhere.
    parts: Parts,
    /// The line or the point class's list topology, where the descriptor names that class
    /// (`inputPrimitiveTopology`): its `VkPipeline` at the default raster state is a main one too
    /// ([`Cells::named`]).
    named: Option<vk::PrimitiveTopology>,
    /// Whether a stage reaches a texture buffer through a handle (an argument buffer's texture),
    /// which no slot names, where the content has a words twin ([`FormSets::words`]).
    word_handles: bool,
    /// Whether a draw may reach more than its slots hold: a texture whose kind asks another content
    /// or the words twin, through a handle, which what lives in the draw's program and what the encoder
    /// declares may ask of the next draw though nothing bound changed ([`stands`](Self::stands));
    /// any resource past its slots; or what an earlier pass wrote, in its vertex stages.
    pub(crate) past_slots: bool,
    /// Whether a draw of another state before it leaves more to ask than what is bound: it is
    /// [`past_slots`](Self::past_slots), or may touch an image its slots don't hold
    /// ([`Draws::slots_alone`]).
    pub(crate) looks_again: bool,
    /// Whether a draw of points rasterizes them: the vertex function writes `[[point_size]]`, or
    /// the descriptor names the point class, under which Metal draws a point of a function that
    /// writes no size 1 pixel wide (the module writes `PointSize` 1.0). Under any other class
    /// Metal rasterizes no point of such a function and runs its vertex function all the same
    /// (`metal2vulkan::pipeline::GraphicsState::writes_point_size`).
    rasterizes_points: bool,
    /// Whether the fragment module interpolates an input at a sample
    /// (`metal2vulkan::pipeline::GraphicsState::interpolates_at_sample`), which Vulkan does not
    /// take in a pipeline that rasterizes at custom sample locations
    /// (`VUID-VkGraphicsPipelineCreateInfo-sampleLocationsEnable-01524`): in a pass of those a draw
    /// goes through a content of the state's own for them ([`RenderPipelineState::for_pass`]).
    interpolates_at_sample: bool,
    /// The raster state the content's main `VkPipeline`s are made under: the default one, in a pass
    /// in OpenGL mode where the descriptor's `openGLModeEnabled` flag says that it draws in such
    /// passes and the device draws them. The pass decides, so a draw in a pass of the other mode
    /// takes another `VkPipeline`, made at the first one. Each new state of a draw is compared with
    /// it, so it is held as that one word.
    usual: Raster,
    /// The fragment function reads a flat input or `[[barycentric_coord]]`
    /// (`metal2vulkan::pipeline::GraphicsState::reads_flat_input`,
    /// `metal2vulkan::pipeline::GraphicsState::reads_barycentric_coord`), where the provoking
    /// vertex shows ([`Raster::last`]).
    shows_vertex_order: bool,
    /// Whether the fragment function may read `[[position]]`'s z or w
    /// (`metal2vulkan::library::CompiledFunction::reads_position_depth`), where a viewport's depth
    /// range shows; `false` without a fragment function.
    reads_position_depth: bool,
    /// The translator's notes of where the pipeline's answers may differ from Metal's, and its
    /// functions' constexpr samplers' (`constexpr_notes`).
    notes: Vec<PrecisionNote>,
    /// The translator's content digest of the pipeline (`RenderPipeline::content_digest`), once a
    /// caller has asked for it ([`RenderPipelineState::content_digest`]); a mesh state's from its
    /// making, as the state keeps no descriptor to translate again.
    digest: OnceLock<Hash256>,
    /// Metal's `allocatedSize` of the content: the bytes of its stages' translated SPIR-V,
    /// summed, taken from the translation (no module is kept for it).
    allocated_size: u64,
    /// What a draw supplies.
    pub(crate) draws: Draws,
    /// A pass whose barrier before a draw with it had the fragment stages alone wait came to a draw
    /// that needs every stage to (`Draws::early`), for which its rendering ended: the next pass
    /// such a draw begins waits with every stage from its start.
    pub(crate) early_after: std::sync::atomic::AtomicBool,
    /// The samplers a state numbers, the vertex function's then the fragment function's, each in
    /// Metal's order, and each constexpr sampler a function samples through, by its place there,
    /// with its use.
    numbered: Vec<NumberedSampler>,
    pub(crate) constexprs: Vec<(usize, CombinedSampler)>,
    /// Metal's `imageblockSampleLength` of the content: its color attachments' texels as Metal
    /// packs them (`metal::format::imageblock_sample_length`); `None` where a color format has no
    /// measured place in Metal's record.
    imageblock_sample: Option<u32>,
    /// The descriptor's `supportIndirectCommandBuffers`.
    indirect: bool,
    /// A mesh render pipeline state's threadgroups; `None` for a vertex function's content.
    pub(crate) mesh: Option<MeshThreads>,
    /// What a mesh state whose object function takes threadgroup memory from the encoder draws
    /// through; `None` for any other, and for the states it makes.
    pub(crate) object_memory: Option<Box<ObjectMemory>>,
    /// The content's number, which no other content of the process takes: the key of its
    /// executions' shapes (`crate::indirect`), which outlive no content they name.
    pub(crate) id: u64,
    /// The descriptor's key digest, which names the content's file of a draw in the no inputs form
    /// ([`finish`](Self::finish)) in the cache directory: of a state's own content that has two
    /// forms and whose `finish` makes one ([`takes_either`](Self::takes_either)), else none.
    form_key: Option<Hash256>,
    /// For the device tests: where held, the meeting of the two forms' makes of one
    /// [`finish`](RenderCompiled::finish).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) meeting: Meeting,
    /// For the device tests: each `vkCreateGraphicsPipelines` call of the content, in the calls'
    /// order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) passes: Mutex<Vec<PipelineCall>>,
    /// What the content was made for beside its descriptor, as [`render_pipeline_state`] takes it.
    content: MadeFor,
}

/// Metal's `maxTotalThreadgroupsPerMeshGrid` of a mesh descriptor that states 0, as an M3 Max
/// answers it (macOS 27.0.1, the conformance probe `mesh_pipeline_limits.m`, `plain`).
const METAL_MESH_GRID: u32 = 1 << 20;

/// Metal's SIMD-group width, which a mesh state answers for each of its object and mesh stages
/// (`objectThreadExecutionWidth`, `meshThreadExecutionWidth`), as a compute state answers for its
/// kernel (`ComputePipelineState::thread_execution_width`).
const EXECUTION_WIDTH: u32 = 32;

/// What a mesh render pipeline state answers of its threadgroups, and the workgroups its object
/// and mesh stages run each draw's threadgroup in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshThreads {
    /// The list of what the mesh function emits (`GraphicsState::topology`).
    pub(crate) topology: metal2vulkan::vk::PrimitiveTopology,
    /// `maxTotalThreadsPerObjectThreadgroup`: the translator's stated maximum, Metal's rule
    /// (`GraphicsState::max_total_threads_per_object_threadgroup`), capped by the task stage's
    /// `maxTaskWorkGroupInvocations` and `maxTaskWorkGroupSize[0]`; `None` without an object
    /// function.
    pub(crate) object: Option<u32>,
    /// `maxTotalThreadsPerMeshThreadgroup`, likewise, capped by `maxMeshWorkGroupInvocations` and
    /// `maxMeshWorkGroupSize[0]`.
    pub(crate) mesh: u32,
    /// The object stage's workgroup, its threads in one row: its answer rounded up to the
    /// stages' subgroup multiple (`RuntimeFact::LocalSizeConstraint`), 0 without an object
    /// function; then the mesh stage's.
    pub(crate) workgroups: [u32; 2],
    /// `maxTotalThreadgroupsPerMeshGrid`: the descriptor's, else [`METAL_MESH_GRID`].
    pub(crate) grid: u32,
    /// `requiredThreadsPerObjectThreadgroup` and `requiredThreadsPerMeshThreadgroup`: the
    /// descriptor's, zeros where it states none.
    pub(crate) required: [[u32; 3]; 2],
    /// Metal's maximum of the object stage (0 without an object function) and of the mesh stage,
    /// uncapped: a draw's threadgroup past it is Metal's refusal (`Refusal::ThreadgroupSize`).
    pub(crate) metal: [u32; 2],
    /// The Vulkan limit that holds each stage's answer on this device, with its value: the lesser
    /// of the stage's invocations and its workgroup width (`Limit::MeshThreadgroupThreads`).
    pub(crate) caps: [(WorkGroupLimit, u32); 2],
    /// The device's task grid: `maxTaskWorkGroupCount` and `maxTaskWorkGroupTotalCount`, within
    /// which an object grid runs whole and past which it runs in pieces.
    pub(crate) task_grid: ([u32; 3], u32),
    /// `maxMeshOutputLayers`, where the mesh function writes `[[render_target_array_index]]`: the
    /// most layers of a pass it draws in (`Limit::MeshOutputLayers`).
    pub(crate) layers: Option<u32>,
}

/// The threadgroup memory a mesh state's object function takes from the encoder
/// (`setObjectThreadgroupMemoryLength:atIndex:`, `RuntimeFact::ObjectThreadgroupArena`), and the
/// states it draws through: its translation again, with the lengths in its modules.
pub(crate) struct ObjectMemory {
    /// The state's translation, and what its descriptor states beside it.
    pipeline: RenderPipeline,
    content: Content,
    /// The bytes of the object stage's workgroup memory beside the lengths: the function's own
    /// threadgroup variables, and the words its entry keeps its mesh grid in.
    own: u32,
    /// The most bytes of it the device takes, those included: `maxTaskSharedMemorySize`, or what
    /// `maxTaskPayloadAndSharedMemorySize` leaves the function's payload where that is less.
    max: u32,
    /// The states of the last [`MEMORY_ENTRIES`] sets of lengths drawn with.
    made: Mutex<LastUsed<Vec<(u32, u32)>, RenderPipelineState>>,
}

/// How many sets of object threadgroup memory lengths a mesh state keeps the `VkPipeline`s of. A
/// draw of another makes one, as a first-use wait, and the state lets go the set drawn with least
/// recently.
const MEMORY_ENTRIES: usize = 8;

impl ObjectMemory {
    /// What `pipeline`, of `content`, takes on a device of `limits`: `None` where its object
    /// function has no threadgroup memory argument.
    fn of(
        pipeline: RenderPipeline,
        content: Content,
        limits: &metal2vulkan::device::MeshLimits,
    ) -> Option<Box<ObjectMemory>> {
        let (own, payload) = object_arena(&pipeline)?;
        let shared = limits.max_task_payload_and_shared_memory_size;
        Some(Box::new(ObjectMemory {
            pipeline,
            content,
            own,
            max: (limits.max_task_shared_memory_size).min(shared.saturating_sub(payload)),
            made: Mutex::new(LastUsed::new(MEMORY_ENTRIES)),
        }))
    }

    /// For the device tests: how many states it holds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn held(&self) -> usize {
        lock(&self.made).each().count()
    }

    /// The lengths of the function's arguments, each by its index, of the encoder's `set` (0 for
    /// one it did not set), rounded up as a dispatch rounds a kernel's
    /// (`encoder::stepped_lengths`).
    ///
    /// Err: [`Limit::ThreadgroupMemory`] for more than the device's object stage takes.
    fn lengths(&self, set: &[(u32, u32)]) -> Result<Vec<(u32, u32)>, Error> {
        let indices = (self.content.object_lengths.iter()).map(|&(index, _)| index);
        let mut lengths: Vec<u32> = (indices.clone())
            .map(|index| threadgroup_length(set, index))
            .collect();
        let bytes = |lengths: &[u32]| {
            u64::from(self.own) + lengths.iter().map(|&length| u64::from(length)).sum::<u64>()
        };
        stepped_lengths(&mut lengths, bytes, self.max).map_err(|length| {
            Error::Limit(Limit::ThreadgroupMemory {
                length,
                max: self.max,
                static_length: self.own,
            })
        })?;
        Ok(indices.zip(lengths).collect())
    }
}

/// The bytes an object function's entry keeps its mesh grid in, a `uvec3` of workgroup memory.
const OBJECT_GRID: u32 = 12;

/// The bytes a translated object function's workgroup memory takes beside its threadgroup memory
/// arguments, and those of its payload, whole words and 32 at least, which share a limit; `None` where
/// it has no such argument.
fn object_arena(pipeline: &RenderPipeline) -> Option<(u32, u32)> {
    (pipeline.dependencies.iter()).find_map(|dependency| match dependency.fact {
        RuntimeFact::ObjectThreadgroupArena {
            static_bytes,
            payload,
        } => Some((
            static_bytes.saturating_add(OBJECT_GRID),
            payload.map_or(0, |bytes| bytes.max(32).next_multiple_of(4)),
        )),
        _ => None,
    })
}

impl MeshThreads {
    /// [`topology`](Self::topology), as the device's calls name it.
    pub(crate) fn drawn(&self) -> vk::PrimitiveTopology {
        vk::PrimitiveTopology::from_raw(self.topology.as_raw())
    }

    /// The threadgroups of `pipeline`, of descriptor `d`, on a device of `limits`.
    ///
    /// Err: [`Gap::RenderPipeline`] of [`RenderPipelineKind::Specialization`] for a stage whose
    /// device limit holds no multiple of its subgroup size, or a pipeline that states no mesh
    /// maximum.
    fn of(
        pipeline: &RenderPipeline,
        d: &MeshPipelineDescriptor,
        limits: &metal2vulkan::device::MeshLimits,
    ) -> Result<MeshThreads, Error> {
        let refused = || {
            Error::Unsupported(Gap::RenderPipeline {
                kind: RenderPipelineKind::Specialization,
            })
        };
        // The stages' subgroup multiple: each a power of two, so the largest is a multiple of
        // every other.
        let multiple = (pipeline.dependencies.iter())
            .filter_map(|dependency| match dependency.fact {
                RuntimeFact::LocalSizeConstraint { multiple } => Some(multiple),
                _ => None,
            })
            .fold(1, u32::max);
        let g = &pipeline.graphics;
        let object = match g.max_total_threads_per_object_threadgroup {
            Some(stated) => {
                let device = (
                    limits.max_task_work_group_invocations,
                    limits.max_task_work_group_size[0],
                );
                Some(within(stated, device, multiple).ok_or_else(refused)?)
            }
            None => None,
        };
        let device = (
            limits.max_mesh_work_group_invocations,
            limits.max_mesh_work_group_size[0],
        );
        let stated = g
            .max_total_threads_per_mesh_threadgroup
            .ok_or_else(refused)?;
        let mesh = within(stated, device, multiple).ok_or_else(refused)?;
        let required = |size: Option<[u32; 3]>| size.unwrap_or([0; 3]);
        let cap = |(invocations, width): (u32, u32)| match invocations <= width {
            true => (WorkGroupLimit::Invocations, invocations),
            false => (WorkGroupLimit::Width, width),
        };
        Ok(MeshThreads {
            topology: g.topology,
            object: object.map(|(answer, _)| answer),
            mesh: mesh.0,
            workgroups: [object.map_or(0, |(_, workgroup)| workgroup), mesh.1],
            grid: (d.max_total_threadgroups_per_mesh_grid)
                .filter(|&grid| grid > 0)
                .unwrap_or(METAL_MESH_GRID),
            required: [
                required(d.required_threads_per_object_threadgroup),
                required(d.required_threads_per_mesh_threadgroup),
            ],
            metal: [
                g.max_total_threads_per_object_threadgroup.unwrap_or(0),
                stated,
            ],
            caps: [
                cap((
                    limits.max_task_work_group_invocations,
                    limits.max_task_work_group_size[0],
                )),
                cap(device),
            ],
            task_grid: (
                limits.max_task_work_group_count,
                limits.max_task_work_group_total_count,
            ),
            layers: (pipeline
                .interface
                .push
                .iter()
                .flat_map(|stage| &stage.fields))
            .any(|f| f.field == PushField::RenderTargetArrayLength)
            .then_some(limits.max_mesh_output_layers),
        })
    }
}

/// The answer and the workgroup of a stage whose stated maximum is `stated`, on a device whose
/// stage takes `invocations` in a workgroup and `width` along its x: the least of the three, and
/// its workgroup that many threads in one row rounded up to a multiple of `multiple` (a power of
/// two), or the device's limit rounded down to one where that is less, the answer then within it.
/// None where the device's limit holds no multiple.
fn within(stated: u32, (invocations, width): (u32, u32), multiple: u32) -> Option<(u32, u32)> {
    let limit = invocations.min(width);
    let answer = stated.min(limit);
    let up = answer.next_multiple_of(multiple);
    let workgroup = match up <= limit {
        true => up,
        false => limit / multiple * multiple,
    };
    (workgroup > 0).then_some((answer.min(workgroup), workgroup))
}

/// What a pipeline draws of a triangle: `polygonMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Polygon {
    /// Its area, `FILL`.
    #[default]
    Fill,
    /// Its edges, `LINE`.
    Edges,
    /// Its vertices, `POINT`.
    Vertices,
}

impl Polygon {
    fn mode(self) -> vk::PolygonMode {
        match self {
            Polygon::Fill => vk::PolygonMode::FILL,
            Polygon::Edges => vk::PolygonMode::LINE,
            Polygon::Vertices => vk::PolygonMode::POINT,
        }
    }
}

/// How a draw's depth is clipped: Metal's depth clip mode, in a pass in OpenGL mode or not. One
/// value of both, so that a [`Raster`] is one 32-bit word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum DepthClip {
    /// `MTLDepthClipModeClip`: at `z = 0` and `z = w`.
    #[default]
    Clip,
    /// `MTLDepthClipModeClamp`: nowhere, the depth clamped to the viewport's (`depthClampEnable`).
    Clamp,
    /// `Clip` in a pass in OpenGL mode whose draws' viewports take it
    /// (`RenderCommandEncoder::clip_open_gl`): at `z = -w` and `z = w`, the viewport state chaining
    /// `VkPipelineViewportDepthClipControlCreateInfoEXT` with `negativeOneToOne`.
    OpenGlClip,
    /// `Clamp` in such a pass, its depths mapped from `z = -w`.
    OpenGlClamp,
}

impl DepthClip {
    pub(crate) fn of(clamp: bool, open_gl: bool) -> DepthClip {
        match (clamp, open_gl) {
            (false, false) => DepthClip::Clip,
            (true, false) => DepthClip::Clamp,
            (false, true) => DepthClip::OpenGlClip,
            (true, true) => DepthClip::OpenGlClamp,
        }
    }

    pub(crate) fn clamps(self) -> bool {
        matches!(self, DepthClip::Clamp | DepthClip::OpenGlClamp)
    }

    pub(crate) fn open_gl(self) -> bool {
        matches!(self, DepthClip::OpenGlClip | DepthClip::OpenGlClamp)
    }
}

/// What the render encoder sets that a `VkPipeline` bakes: `setDepthClipMode:`,
/// `setTriangleFillMode:` and `setProvokingVertexMode:`, in
/// `VkPipelineRasterizationStateCreateInfo`, which only `VK_EXT_extended_dynamic_state3` makes
/// dynamic, and the floor does not require it, and whether its pass sets sample positions, which
/// only a pipeline made with `sampleLocationsEnable` takes, and whether its pass is in OpenGL mode.
/// The default is Metal's, `Clip`, `Fill` and the first vertex, at the default positions, in a pass
/// that is not. Four fields of a byte each, laid out as one 32-bit word ([`word`](Self::word)): each
/// state a program sets and each new state of a draw compares and copies it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C, align(4))]
pub(crate) struct Raster {
    /// `setDepthClipMode:`, and whether the pass is in OpenGL mode.
    pub(crate) clip: DepthClip,
    /// `MTLTriangleFillMode`: `polygonMode`, of triangles and patches alone.
    pub(crate) polygon: Polygon,
    /// The pass rasterizes at positions of its own (`crate::positions`): the pipeline chains
    /// `VkPipelineSampleLocationsStateCreateInfoEXT` with `sampleLocationsEnable`, the locations
    /// its dynamic state (`VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT`), which the encoder records
    /// before the pass's first draw.
    pub(crate) positions: bool,
    /// Flat inputs are read from a primitive's last vertex: the pipeline chains
    /// `VkPipelineRasterizationProvokingVertexStateCreateInfoEXT`. Of a draw's, only a content
    /// that shows it takes it ([`RenderCompiled::shows_vertex_order`]), so any other draws through
    /// one `VkPipeline` under both modes. A static state, not `vkCmdSetProvokingVertexModeEXT`'s:
    /// RADV gives a vertex shader whose pipeline names the dynamic one another register, written
    /// at each such pipeline's bind, which every program would pay for a mode few set.
    pub(crate) last: bool,
}

impl Raster {
    /// The state as the word its fields are, in their order: compared with one that is no constant,
    /// it is one comparison where the fields are four.
    pub(crate) fn word(self) -> u32 {
        let Raster {
            clip,
            polygon,
            positions,
            last,
        } = self;
        u32::from_ne_bytes([clip as u8, polygon as u8, positions.into(), last.into()])
    }

    /// What a draw takes of the encoder's: all of it, but the first vertex for an execution of an
    /// indirect command buffer's commands (`executes`), which read their flat inputs from it under
    /// either provoking vertex mode, as Metal's do.
    pub(crate) fn drawn(self, executes: bool) -> Raster {
        Raster {
            last: self.last && !executes,
            ..self
        }
    }
}

/// A render content's `VkPipeline`s of one set of stage modules: its plain modules' or its words
/// twin's ([`FormSets::words`]).
#[derive(Default)]
pub(crate) struct Cells {
    /// The main `VkPipeline`: the triangle class's, or a post-tessellation vertex function's patch
    /// class's, its only class, at the default [`Raster`].
    primary: Main,
    /// The named class's `VkPipeline` at the default raster state, a main one too, where the
    /// descriptor names the line or the point class ([`RenderCompiled::named`]).
    named: Main,
    /// The cells of the other `VkPipeline`s, each by its class's list topology and its raster
    /// state, each made by the first draw that takes it: the line and the point class's at the
    /// default raster state where the descriptor names neither, and those under other raster
    /// states. At most 35: the triangle or patch class's 23 other raster states, eight of the
    /// line class and four of the point class.
    later: Later,
}

/// The end of a chain of [`Cells::later`], or its next cell. A cell is whole before it can be found
/// and stays where it is until the content drops, so a draw reads the chain with no lock and holds
/// a cell with no count, whoever adds another meanwhile ([`Cells::later_cell`]).
#[derive(Default)]
struct Later(OnceLock<Box<LaterCell>>);

/// A cell of [`Cells::later`].
struct LaterCell {
    class: vk::PrimitiveTopology,
    raster: Raster,
    main: Main,
    next: Later,
}

impl Cells {
    /// Every `VkPipeline` made: a cell no call or draw made, or whose make failed, holds none.
    pub(crate) fn made(&self) -> Vec<vk::Pipeline> {
        let later = std::iter::successors(self.later.0.get(), |cell| cell.next.0.get());
        (self.primary.get().into_iter())
            .chain(self.named.get())
            .chain(later.filter_map(|cell| cell.main.get()))
            .collect()
    }

    /// The cell of `class` under `raster` in [`later`](Self::later), entered empty at the chain's end
    /// where there is none. Of two that meet at the end, one enters its cell and the other then
    /// looks at that one, and goes on behind it where it is another's: so no cell is entered twice.
    /// Entering makes no `VkPipeline`: a draw that makes one cell's holds no draw that takes
    /// another's, and a draw that takes the same meets the make in flight and waits for it
    /// ([`Main::pipeline`]).
    pub(crate) fn later_cell(&self, class: vk::PrimitiveTopology, raster: Raster) -> &Main {
        let mut end = &self.later;
        loop {
            let cell = end.0.get_or_init(|| {
                Box::new(LaterCell {
                    class,
                    raster,
                    main: Main::default(),
                    next: Later::default(),
                })
            });
            if cell.class == class && cell.raster.word() == raster.word() {
                return &cell.main;
            }
            end = &cell.next;
        }
    }
}

/// One of a render content's graphics pipeline libraries (`floor::Capabilities::pipeline_libraries`), by what
/// its make bakes: the key of its cell in [`Parts`]. Each `VkPipeline` of the content links one
/// front and one back, each made by the first make that takes it. A stage compiled without its
/// neighbour state's (the vertex input without the vertex stage, the attachments without the
/// fragment stage) runs extra code at each draw, so each library holds a stage with the state it
/// meets: what one gives up is what a whole `VkPipeline`'s compile learns across its vertex and
/// fragment stages.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    /// The vertex input interface and the pre-rasterization shaders, of the plain or the words
    /// twin's modules (`words`) of the own inputs form or of the no inputs form (`inputs`), for
    /// the class of `topology` under `raster`'s depth clip, fill and provoking vertex modes. A mesh
    /// content takes no vertex input interface. A content without a fragment function takes its fragment
    /// shader state here, as Vulkan makes no fragment shader library without a stage
    /// (`VUID-VkGraphicsPipelineCreateInfo-flags-06644`), with the multisample state of whether
    /// the pass sets sample positions (`raster.positions`), which that state takes as the
    /// fragment output interface does (`VUID-VkGraphicsPipelineCreateInfo-pLibraries-06635`);
    /// any other content's front takes no positions.
    Front {
        words: bool,
        inputs: bool,
        topology: vk::PrimitiveTopology,
        raster: Raster,
    },
    /// The fragment shader and the fragment output interface, of the plain or the words twin's
    /// fragment module (`words`) of the form (`inputs`), for whether the pass sets sample
    /// positions; of a content without a fragment function the output interface alone, which
    /// takes no module (`words` false).
    Back {
        words: bool,
        inputs: bool,
        positions: bool,
    },
}

impl Part {
    /// The part its makes count in ([`Metrics::front_libraries_made`](crate::Metrics) and the
    /// others of each part).
    fn counted(self) -> LibraryPart {
        match self {
            Part::Front { .. } => LibraryPart::Front,
            Part::Back { .. } => LibraryPart::Back,
        }
    }
}

/// A render content's graphics pipeline libraries, each in its [`Main`] cell by its [`Part`],
/// shared by every `VkPipeline` of the content that links it and freed with the content after
/// them. At most 84: a front for each module set (the plain modules and the words twin's) and
/// form at each class's raster states, which are 12 of the triangle or patch class, four of the
/// line class and two of the point class (72), and a back for each module set, form and positions
/// (8); and as many fronts again of a content drawn in passes in OpenGL mode and in others. Without
/// a fragment function no state reads the provoking vertex, so a front for six, two and two raster
/// states and for each positions (80), and a back for each form and positions (4). The lock is held
/// only to find or enter a cell, never across a make.
#[derive(Default)]
struct Parts(Mutex<Vec<(Part, Arc<Main>)>>);

impl Parts {
    /// The cell of `part`, entered empty where there is none.
    fn cell(&self, part: Part) -> Arc<Main> {
        let mut parts = lock(&self.0);
        if let Some((_, cell)) = (parts.iter()).find(|&&(p, _)| p == part) {
            return Arc::clone(cell);
        }
        let cell = Arc::new(Main::default());
        parts.push((part, Arc::clone(&cell)));
        cell
    }

    /// Every library made: a cell whose make failed holds none.
    fn made(&mut self) -> Vec<vk::Pipeline> {
        let parts = self.0.get_mut().unwrap_or_else(|e| e.into_inner());
        (parts.iter()).filter_map(|(_, cell)| cell.get()).collect()
    }
}

/// A set of a render content's modules, one a stage, with the `VkPipeline`s made of them.
struct Set {
    /// Shared by the two forms' sets where one translation serves both.
    modules: Arc<Modules>,
    cells: Cells,
}

impl Set {
    /// The set of `modules`, no `VkPipeline` of it made.
    fn of(modules: Arc<Modules>) -> Set {
        Set {
            modules,
            cells: Cells::default(),
        }
    }
}

/// A render content's sets of one form: of the own inputs form or of the no inputs form
/// (`crate::render_pass`).
struct FormSets {
    /// On a device without the attachment feedback loop, the render pass object of the form, of
    /// the content's attachment formats and samples, that the sets' `VkPipeline`s are made against,
    /// held while they live; `None` on a device with the loop, where they are made for dynamic
    /// rendering.
    pass: Option<Arc<crate::render_pass::Object>>,
    /// Each stage's module (its specialization constants fixed), entry point and stage.
    plain: Set,
    /// The words twin's, where a stage declares `SpecKey::TexelBufferWords`: each stage's module
    /// specialized with it true, whose `VkPipeline`s a draw that binds a texture buffer held as
    /// words where a function reaches it runs, each made in the same make as the plain one of its
    /// class and raster state, counted
    /// ([`Gauges::word_pipelines`](crate::Gauges::word_pipelines)).
    words: Option<Set>,
}

impl FormSets {
    /// The no inputs form's sets against `pass`, of the modules of `bare`, the second translation
    /// of a content of `own` draws, with a words twin's where the content has one (`twin`).
    ///
    /// Err: [`DrawInputCause::DescriptorSet`] where `bare` reads an input attachment, or reaches
    /// other slots, push fields or attachment reads than `own`, whose draws a draw of either form
    /// supplies; as [`stage_module`].
    fn bare(
        core: &Arc<Core>,
        pass: Arc<crate::render_pass::Object>,
        (bare, own): (&RenderPipeline, &Draws),
        (window, twin): ((bool, u32), bool),
        content: &Content,
    ) -> Result<FormSets, Error> {
        let mesh = content.mesh;
        let (of_bare, _) = draws(bare, window, mesh.is_some())?;
        let agree = !of_bare.inputs
            && of_bare.buffers == own.buffers
            && of_bare.textures == own.textures
            && of_bare.push_len == own.push_len
            && of_bare.fields.len() == own.fields.len()
            && of_bare.blocks == own.blocks
            && of_bare.own_pixel == own.own_pixel
            && of_bare.fetched == own.fetched
            && of_bare.constant_data == own.constant_data;
        if !agree {
            return Err(draw_input(DrawInputCause::DescriptorSet));
        }
        let set = |words| Modules::of(core, &bare.stages, content.specialized(), words);
        Ok(FormSets {
            pass: Some(pass),
            plain: Set::of(set(false)?),
            words: match twin {
                true => Some(Set::of(set(true)?)),
                false => None,
            },
        })
    }

    /// The sets of the same modules against `pass`, no `VkPipeline` of them made: the no inputs
    /// form's, where the content's fragment function reads no input attachment.
    fn against(&self, pass: Arc<crate::render_pass::Object>) -> FormSets {
        let again = |set: &Set| Set::of(Arc::clone(&set.modules));
        FormSets {
            pass: Some(pass),
            plain: again(&self.plain),
            words: self.words.as_ref().map(again),
        }
    }

    /// The set of the words twin where `words` and the content has one, else the plain one.
    fn set(&self, words: bool) -> &Set {
        match &self.words {
            Some(twin) if words => twin,
            _ => &self.plain,
        }
    }

    /// Each set with whether it is the words twin's.
    fn sets(&mut self) -> impl Iterator<Item = (&mut Set, bool)> {
        let words = self.words.iter_mut().map(|set| (set, true));
        std::iter::once((&mut self.plain, false)).chain(words)
    }
}

/// The cell of one of a content's `VkPipeline`s: a main one ([`Cells::primary`],
/// [`Cells::named`]), made by a state's [`RenderPipelineState::finish_pipeline`] call or by the
/// first draw that needs it, or another ([`Cells::later`]), made by the first draw that takes it;
/// a draw that meets a make in flight waits for it. It is made by one thread at a time; a make
/// that failed keeps nothing, and the next call or draw, a draw that waited for it included,
/// makes it again.
#[derive(Default)]
pub(crate) struct Main(Made<vk::Pipeline>);

#[cfg(test)]
pub(crate) use crate::made::WAITING;

/// For the device tests: one `vkCreateGraphicsPipelines` call of a content
/// ([`RenderCompiled::passes`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PipelineCall {
    /// Of the own inputs form, else of the no inputs form.
    pub(crate) inputs: bool,
    /// It linked libraries.
    pub(crate) linked: bool,
    /// The bits of the shader stages it handed the driver (`vk::ShaderStageFlags`), 0 for a link.
    pub(crate) stages: u32,
    /// The render pass object its create info named, null for dynamic rendering.
    pub(crate) pass: vk::RenderPass,
    /// That render pass object's subpass orders input attachment reads within a draw
    /// (`render_pass::Object::ordered`); false for dynamic rendering.
    pub(crate) ordered: bool,
    /// Its colour blend state takes
    /// `VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT`; false
    /// for a link, which sets no state.
    pub(crate) ordered_blend: bool,
    /// Its line width is dynamic state (`VK_DYNAMIC_STATE_LINE_WIDTH`); false for a link, which
    /// takes its libraries' states.
    pub(crate) line_width: bool,
    /// Its provoking vertex is a primitive's last ([`Raster::last`]); false for a link, as above.
    pub(crate) last_vertex: bool,
    /// Its colour write masks, four bits an attachment from the lowest; 0 for a link, as above.
    pub(crate) masks: u32,
    /// It turns an attachment's writes off by `VkPipelineColorWriteCreateInfoEXT`; false for a
    /// link, as above.
    pub(crate) writes_off: bool,
}

/// For the device tests: the meeting of the two forms' makes of one
/// [`RenderCompiled::finish`]. Where [`hold`](Self::hold) held it, each form's make waits
/// at its start, up to [`Meeting::PATIENCE`], until both forms' makes have been in flight at once,
/// and counts a meeting where they have: two for a make whose forms ran at once, none for one
/// whose forms ran one after the other, each giving up its wait.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Default)]
pub(crate) struct Meeting {
    held: std::sync::atomic::AtomicBool,
    /// The forms' makes in flight, the most in flight at once, and the meetings counted.
    forms: Mutex<(u32, u32, u32)>,
    arrived: std::sync::Condvar,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl Meeting {
    /// How long a form's make waits for the other's: a make whose forms run one after the other
    /// never meets, so each gives up and the test fails rather than hangs.
    const PATIENCE: std::time::Duration = std::time::Duration::from_secs(10);

    /// Holds each form's make of the content's next makes at its start until it meets the other's.
    pub(crate) fn hold(&self) {
        self.held.store(true, Relaxed);
    }

    /// The meetings counted: one for each form's make that met the other's.
    pub(crate) fn met(&self) -> u32 {
        lock(&self.forms).2
    }

    /// A form's make begins: where held, it waits until both forms' makes have been in flight at
    /// once, or for [`PATIENCE`](Self::PATIENCE), and counts a meeting where they have.
    fn arrive(&self) {
        if !self.held.load(Relaxed) {
            return;
        }
        let mut forms = lock(&self.forms);
        forms.0 += 1;
        forms.1 = forms.1.max(forms.0);
        self.arrived.notify_all();
        let waited = self
            .arrived
            .wait_timeout_while(forms, Self::PATIENCE, |forms| forms.1 < 2);
        let (mut forms, _) = waited.unwrap_or_else(std::sync::PoisonError::into_inner);
        if forms.1 >= 2 {
            forms.2 += 1;
        }
    }

    /// A form's make ends.
    fn leave(&self) {
        if self.held.load(Relaxed) {
            lock(&self.forms).0 -= 1;
        }
    }
}

impl Main {
    /// The pipeline, where it is made.
    fn get(&self) -> Option<vk::Pipeline> {
        self.0.get().copied()
    }

    /// Makes the pipeline with `make` on the calling thread, where it is neither made nor being
    /// made: its nanoseconds where this made it, none where it did not need to, or the make's
    /// error, which keeps nothing.
    pub(crate) fn make_ahead(
        &self,
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<Option<u64>, Error> {
        let mut began = 0;
        let made = self.0.ahead(|| {
            began = host_time();
            make()
        })?;
        Ok(made.map(|_| host_time().saturating_sub(began)))
    }

    /// The pipeline: read with no lock where it is made; else waited for where another thread is
    /// making it, and made with `make` on the calling thread where none is or that make failed. A
    /// call that did not find it made is a first-use wait at `site`, for a pipeline of the content
    /// of `origin`.
    pub(crate) fn pipeline(
        &self,
        (counters, origin): (&Counters, &Origin),
        site: FirstUse,
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<vk::Pipeline, Error> {
        if let Some(pipeline) = self.get() {
            return Ok(pipeline);
        }
        crate::submit::hand_over();
        let began = host_time();
        let pipeline = self.waited(make)?;
        let ended = host_time();
        counters.first_use_wait(site, ended.saturating_sub(began));
        counters.pipeline_waited(origin, began, ended);
        Ok(pipeline)
    }

    /// As [`pipeline`](Self::pipeline), counting no wait: a library's cell ([`Parts`]), whose
    /// make is part of the make of a pipeline's cell, which counts it.
    fn waited(
        &self,
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<vk::Pipeline, Error> {
        self.0.ensure(make).copied()
    }
}

/// The Vulkan call that makes a content's `VkPipeline`s and libraries.
const CREATE: &str = "vkCreateGraphicsPipelines";

/// One stage's shader module and what a `VkPipeline` of it takes.
pub(crate) struct Module {
    pub(crate) module: vk::ShaderModule,
    /// Of the module's words, its entry's flags and its subgroup size, for the pipeline cache.
    pub(crate) key: Key,
    /// The stage's module for draws of points, where it declares `SpecKey::PointClass` or
    /// `SpecKey::PolygonPoints`: a point has the size the function writes, and one whose size is
    /// not greater than 0 draws nothing.
    pub(crate) points: Option<vk::ShaderModule>,
    pub(crate) entry: &'static CStr,
    pub(crate) stage: vk::ShaderStageFlags,
    pub(crate) flags: vk::PipelineShaderStageCreateFlags,
    /// The subgroup size the translator pins for the stage (`StageModule::required_subgroup_size`:
    /// Metal's 32, on a device that lists the stage in `requiredSubgroupSizeStages`), which its
    /// SIMD-group operations are lowered for; `None` where it pins none.
    pub(crate) subgroup_size: Option<u32>,
}

/// A content's modules of one set of stages, which it owns: the reaper takes them as they drop,
/// with the content or on any way out of its making.
struct Modules {
    core: Arc<Core>,
    each: Vec<Module>,
}

impl Modules {
    /// The module of each of `stages`, its words twin's where `words`.
    ///
    /// Err: as [`stage_module`].
    fn of(
        core: &Arc<Core>,
        stages: &[metal2vulkan::pipeline::StageModule],
        made: Specialized<'_>,
        words: bool,
    ) -> Result<Arc<Modules>, Error> {
        let mut modules = Modules {
            core: Arc::clone(core),
            each: Vec::with_capacity(stages.len()),
        };
        for stage in stages {
            (modules.each).push(stage_module(core, stage, made, words)?);
        }
        Ok(Arc::new(modules))
    }
}

impl Drop for Modules {
    fn drop(&mut self) {
        for stage in &self.each {
            for module in std::iter::once(stage.module).chain(stage.points) {
                (self.core.reaper).give(Job::Free(Free::ShaderModule(module)));
            }
        }
    }
}

/// Each of `stages`' required subgroup size as Vulkan chains it
/// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), where the translator pins one.
pub(crate) fn subgroup_sizes(
    stages: &[Module],
) -> Vec<Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>> {
    (stages.iter())
        .map(|stage| {
            (stage.subgroup_size).map(|size| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(size)
            })
        })
        .collect()
}

/// The create info of each of `stages`, for draws of points where `points` ([`Module::points`]),
/// with its required subgroup size of `subgroups` ([`subgroup_sizes`]) chained where it has one. A stage's module holds its specialization
/// constants fixed ([`specialize`]), so the one specialization a create info takes is `alpha`, the
/// fragment stage's word of a state with alpha to coverage or alpha to one ([`alpha_said`]).
pub(crate) fn stage_infos<'a>(
    stages: &'a [Module],
    subgroups: &'a mut [Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>],
    points: bool,
    alpha: Option<&'a vk::SpecializationInfo<'a>>,
) -> Vec<vk::PipelineShaderStageCreateInfo<'a>> {
    (stages.iter())
        .zip(subgroups.iter_mut())
        .map(|(stage, subgroup)| {
            let info = vk::PipelineShaderStageCreateInfo::default()
                .flags(stage.flags)
                .stage(stage.stage)
                .module(stage.points.filter(|_| points).unwrap_or(stage.module))
                .name(stage.entry);
            let info = match alpha {
                Some(alpha) if stage.stage == vk::ShaderStageFlags::FRAGMENT => {
                    info.specialization_info(alpha)
                }
                _ => info,
            };
            match subgroup {
                Some(subgroup) => info.push_next(subgroup),
                None => info,
            }
        })
        .collect()
}

/// The constant [`alpha_said`]'s bytes are given for, which no module has.
pub(crate) const ALPHA_SAID: [vk::SpecializationMapEntry; 1] = [vk::SpecializationMapEntry {
    constant_id: u32::MAX,
    offset: 0,
    size: 2,
}];

/// What the fragment stage of a state says of its alpha to coverage and its alpha to one, `None` of
/// a state with neither, whose stages are made as they stand.
///
/// Mesa's KosmicKrisp compiles both into the fragment shader and leaves them out of the key it keeps
/// its compiled shaders under (26.3.1 and 26.3.2), so a state with either took the shader of its
/// equal without it, made before, and drew every sample. The stage is in that key, and Vulkan has
/// the constant do nothing: "If a constantID value is not a specialization constant ID used in the
/// shader, that map entry does not affect the behavior of the pipeline."
pub(crate) fn alpha_said(coverage: bool, one: bool) -> Option<[u8; 2]> {
    (coverage || one).then(|| [coverage, one].map(u8::from))
}

/// The fixed-function state of a content's `VkPipeline`s, as Vulkan takes it: the descriptor's
/// vertex layout, attachments, blending, sample count and private sample mask, as the translator
/// states them.
struct Fixed {
    bindings: Vec<vk::VertexInputBindingDescription>,
    /// Each instance-rate binding's divisor other than 1, a per-instance step rate the translator
    /// states only where device creation enabled the step-rate feature.
    divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
    discard: bool,
    samples: vk::SampleCountFlags,
    alpha_to_coverage: bool,
    /// `alphaToOneEnabled`, the device's own (`alphaToOne`, which device creation enables where
    /// the device reports it; the translator refuses the state on a device without it).
    alpha_to_one: bool,
    /// The descriptor's private sample mask and sample coverage as one mask of the samples the
    /// draws write (`GraphicsState::sample_mask`), Vulkan's `pSampleMask`; `None` where it keeps
    /// every sample or the fragment function applies it itself.
    sample_mask: Option<u32>,
    blends: Vec<vk::PipelineColorBlendAttachmentState>,
    /// Whether each attachment's writes are on (`VkPipelineColorWriteCreateInfoEXT`), of a content
    /// that turns attachment 1's off ([`Fixed::beside_a_second_output`]); empty for every other,
    /// whose masks alone say what is written.
    writes: Vec<vk::Bool32>,
    /// The logic operation the translator states (private render state), the device's own
    /// (`logicOp`, which the floor requires); `None` with the operation off, or copy or no-op,
    /// which the attachments' states already draw.
    logic_op: Option<vk::LogicOp>,
    /// Each colour attachment's format by Metal index, `UNDEFINED` for an absent one, and past
    /// them the second plane of each attachment of a format Metal holds in two planes
    /// (`metal::format::second_plane_attachments`).
    colors: Vec<vk::Format>,
    /// How many of `colors`' last entries are second planes.
    planes: usize,
    /// The location of the colour that takes the fragment function's stencil output
    /// ([`Draws::stencil_values`]), none of `colors`' (its entry there `UNDEFINED`), or one whose
    /// place it takes ([`stands`](Fixed::stands)): its `VkPipeline`s render `R8_UNORM` there
    /// ([`rendered`](Fixed::rendered)).
    values: Option<u32>,
    /// Bit `c` for each Metal colour `c` of a pixel format no texture of the runtime has
    /// (`Footprint::NoTexture`: the packed 10-bit formats), whose entry in `colors` is another
    /// format's, named so that the `VkPipeline` can be made: no pass attaches it.
    imageless: u8,
    /// Bit `c` for each Metal colour `c` a draw of the content writes: an attachment the fragment
    /// function has an output for and whose write mask is not none, or whose second plane's is not.
    written: u8,
    /// Whether a draw of the content blends a colour it writes, by the blend the driver is given.
    blended: bool,
    /// A patch list's control points per patch (`patchControlPoints`), 0 but for a
    /// post-tessellation vertex function's content.
    patch_control_points: u32,
    /// The depth and the stencil attachment's formats, `UNDEFINED` for none.
    depth: vk::Format,
    stencil: vk::Format,
    /// Whether the vertex function folds the viewport's depth range into its position
    /// (`PushField::DepthRangeFold`, or its viewport's of `PushField::ViewportFolds`): its clip
    /// distances clip what Metal's clip volume clips,
    /// and every `VkPipeline` of the content takes `depthClampEnable`, which clamps the depth to
    /// the viewport's `[0, 1]` as Metal stores it, in place of the depth clip.
    fold: bool,
}

impl Fixed {
    /// The key of the states a `VkPipeline` of the content takes of it: those before the
    /// rasterizer where `front`, those of the fragments and the attachments where `back`. A library
    /// names those of its half alone, so a content that differs from another in one half finds the
    /// other's library.
    fn key(&self, front: bool, back: bool) -> Key {
        let Fixed {
            bindings,
            divisors,
            attributes,
            discard,
            samples,
            alpha_to_coverage,
            alpha_to_one,
            sample_mask,
            blends,
            writes,
            logic_op,
            colors,
            planes: _,
            values,
            imageless: _,
            written: _,
            blended: _,
            patch_control_points,
            depth,
            stencil,
            fold,
        } = self;
        let mut states = vec![u32::from(*discard)];
        if front {
            // The lengths, so no two lists of states read as one another.
            states.extend([
                u32::from(*fold),
                *patch_control_points,
                bindings.len() as u32,
                divisors.len() as u32,
                attributes.len() as u32,
            ]);
            for binding in bindings {
                let rate = binding.input_rate.as_raw() as u32;
                states.extend([binding.binding, binding.stride, rate]);
            }
            for divisor in divisors {
                states.extend([divisor.binding, divisor.divisor]);
            }
            for attribute in attributes {
                let (location, format) = (attribute.location, attribute.format.as_raw() as u32);
                states.extend([location, attribute.binding, format, attribute.offset]);
            }
        }
        if back {
            states.extend([
                samples.as_raw(),
                u32::from(*alpha_to_coverage),
                u32::from(*alpha_to_one),
                u32::from(sample_mask.is_some()),
                sample_mask.unwrap_or(0),
                u32::from(logic_op.is_some()),
                logic_op.map_or(0, |op| op.as_raw() as u32),
                depth.as_raw() as u32,
                stencil.as_raw() as u32,
                blends.len() as u32,
                colors.len() as u32,
            ]);
            for blend in blends {
                states.extend([
                    blend.blend_enable,
                    blend.src_color_blend_factor.as_raw() as u32,
                    blend.dst_color_blend_factor.as_raw() as u32,
                    blend.color_blend_op.as_raw() as u32,
                    blend.src_alpha_blend_factor.as_raw() as u32,
                    blend.dst_alpha_blend_factor.as_raw() as u32,
                    blend.alpha_blend_op.as_raw() as u32,
                    blend.color_write_mask.as_raw(),
                ]);
            }
            states.extend(colors.iter().map(|color| color.as_raw() as u32));
            // None, or one for each of `blends`, whose count stands above: no list reads as
            // another, and a content that turns none off keeps its key.
            states.extend(writes);
            states.extend(values);
        }
        Key::of(&states)
    }
}

/// Whether a library of `subset` takes `stage`: a whole pipeline, of no subset, takes each.
fn takes(subset: vk::GraphicsPipelineLibraryFlagsEXT, stage: vk::ShaderStageFlags) -> bool {
    use vk::GraphicsPipelineLibraryFlagsEXT as L;
    let part = match stage == vk::ShaderStageFlags::FRAGMENT {
        true => L::FRAGMENT_SHADER,
        false => L::PRE_RASTERIZATION_SHADERS,
    };
    subset.is_empty() || subset.contains(part)
}

/// What a twin's vertex function folds of the viewport into its position, and whether it fetches
/// its own attributes ([`RenderPipelineState::folded`]): one bit each, in one byte, as an encoder
/// holds two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Fold(u8);

impl Fold {
    /// The folds a twin is made for: each set of them but none.
    const KINDS: usize = 7;

    pub(crate) fn new(depth: bool, viewport: bool, pulled: bool) -> Fold {
        Fold(u8::from(depth) | u8::from(viewport) << 1 | u8::from(pulled) << 2)
    }

    /// Its depth range (`VariantKey::depth_range_fold`).
    pub(crate) fn depth(self) -> bool {
        self.0 & 1 != 0
    }

    /// The map from its clip space to that of the viewport the draw records in its place
    /// (`VariantKey::viewport_fold`).
    pub(crate) fn viewport(self) -> bool {
        self.0 & 2 != 0
    }

    /// Its attributes, fetched in the shader at whatever stride a bind sets
    /// (`VariantKey::pulled_attributes`).
    pub(crate) fn pulled(self) -> bool {
        self.0 & 4 != 0
    }

    /// Whether a draw needs a twin.
    pub(crate) fn any(self) -> bool {
        self.0 != 0
    }

    /// The place of the twin of this fold, one that folds something.
    fn at(self) -> usize {
        usize::from(self.0) - 1
    }
}

impl crate::Device {
    /// `newRenderPipelineStateWithDescriptor:error:`, without reflection.
    ///
    /// A state's content is its descriptor: its functions with their constant values and linked
    /// functions, and every field. Every state of one content shares its translation, its shader
    /// modules and their `VkPipeline`s: a state of a content the device holds (the last 2,048
    /// contents used, compute and render together) costs the translator's key of the descriptor,
    /// which reads no function, and a lookup. For a
    /// content the device does not hold, the translator lowers each function on the calling
    /// thread, which waits for it, within its 20-second budget per lowering, and its shader
    /// modules are made here. The call answers before the driver's create of the content's main
    /// `VkPipeline`s, the triangle class's, and the line or the point class's where the
    /// descriptor's `inputPrimitiveTopology` names that class, which the consumer's
    /// [`finish_pipeline`](RenderPipelineState::finish_pipeline) call makes after it, on a thread
    /// of its own, or else the first draw that needs each; any other class's comes with the draws.
    /// Where the device has a cache directory ([`DeviceOptions::pipeline_cache_dir`]), a lowering
    /// a device made before is read from it in place of lowering again, and each `VkPipeline` is
    /// made through the pipeline data kept for it there; a content a device made before is read
    /// by its record there, kept under the translator's key of the descriptor, which names its two
    /// lowerings, so its functions are neither decoded nor specialized
    /// ([`Metrics::render_records_read`](crate::Metrics::render_records_read)). The
    /// `completionHandler:` forms are not built.
    ///
    /// [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
    ///
    /// The state numbers samplers as Metal's pipeline creation does
    /// (`PipelineInterface::numbered_samplers`), as
    /// [`new_compute_pipeline_state`](Self::new_compute_pipeline_state) numbers a kernel's: once
    /// the functions are lowered, `sampler_ids` takes the vertex function's, then the fragment
    /// function's, each in Metal's order, and answers the sampler index the consumer gives each.
    /// Each constexpr sampler a function samples through takes the device sampler of each use it
    /// has at its index before the call returns, and every draw pushes the index.
    ///
    /// Err: [`Error::Translation`], the translator's typed refusal or a descriptor Metal refuses,
    /// naming the vertex and the fragment function;
    /// [`Gap::RenderPipeline`] for what the runtime does not build, naming it;
    /// [`Refusal::PointSizeTopology`] for a vertex function that writes `[[point_size]]` under
    /// the line or the triangle class; [`Refusal::SamplerIds`] where `sampler_ids` answers another
    /// count; [`Refusal::IndicesNotGranted`] for a constexpr sampler's index;
    /// [`Limit::DeviceSamplers`]; [`Error::Vulkan`] where a shader
    /// module cannot be made.
    pub fn new_render_pipeline_state(
        &self,
        descriptor: &RenderPipelineDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        render_state_of((self.core(), self.program()), descriptor, sampler_ids)
    }

    /// `newRenderPipelineStateWithMeshDescriptor:options:reflection:error:`, without reflection.
    ///
    /// The translator compiles the descriptor's content on the calling thread, which waits for
    /// it, within one 20-second budget for them all: its object function where it has one (a
    /// launcher task stage the translator adds where it has none), its mesh function and its
    /// fragment function (`metal2vulkan::device::Device::compile_mesh_pipeline`). It does so at
    /// each call: the translator gives no key of a mesh descriptor before its compile, so neither
    /// the device's map of contents nor the cache directory holds one, and two states of one
    /// descriptor are two contents, each compiled. A device without the floor's mesh set
    /// (`VK_EXT_mesh_shader` with `taskShader`, `meshShader` and `multiDrawIndirect`) refuses the
    /// descriptor through the translator. Each of the object and
    /// mesh stages runs each draw's threadgroup in one workgroup of the state's maximum for the
    /// stage
    /// ([`max_total_threads_per_object_threadgroup`](RenderPipelineState::max_total_threads_per_object_threadgroup),
    /// [`max_total_threads_per_mesh_threadgroup`](RenderPipelineState::max_total_threads_per_mesh_threadgroup)),
    /// specialized here. The call answers before the driver's create of the content's one
    /// `VkPipeline`, which [`finish_pipeline`](RenderPipelineState::finish_pipeline) makes after
    /// it, or else the first draw that needs it. The render encoder's mesh draws draw it
    /// ([`RenderCommandEncoder::draw_mesh_threadgroups`](crate::RenderCommandEncoder::draw_mesh_threadgroups),
    /// [`draw_mesh_threads`](crate::RenderCommandEncoder::draw_mesh_threads),
    /// [`draw_mesh_threadgroups_indirect`](crate::RenderCommandEncoder::draw_mesh_threadgroups_indirect));
    /// a draw of primitives
    /// or patches with the state is [`Refusal::MeshDraw`].
    ///
    /// The state numbers samplers as
    /// [`new_render_pipeline_state`](Self::new_render_pipeline_state) does: `sampler_ids` takes
    /// the object function's, then the mesh function's, then the fragment function's.
    ///
    /// Err: [`Error::Translation`], the translator's typed refusal (`Unsupported{MeshShading}`
    /// on a device without the mesh set) or a descriptor Metal refuses, naming the object, mesh
    /// and fragment functions; [`Gap::RenderPipeline`] of [`RenderPipelineKind::SampleCount`] for
    /// a raster sample count other than a power of two up to 64, of
    /// [`RenderPipelineKind::Specialization`] for a mesh function's threadgroup memory argument,
    /// whose length no call of Metal's sets, and for a stage whose device limit holds no multiple of its subgroup size, and of the other kinds as
    /// [`new_render_pipeline_state`](Self::new_render_pipeline_state);
    /// [`Refusal::SamplerIds`]; [`Refusal::IndicesNotGranted`];
    /// [`Limit::DeviceSamplers`]; [`Error::Vulkan`] where a shader
    /// module cannot be made.
    pub fn new_mesh_render_pipeline_state(
        &self,
        descriptor: &MeshPipelineDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        let stages = (descriptor.object.iter())
            .chain([&descriptor.mesh])
            .chain(&descriptor.fragment);
        (self.mesh_render_pipeline_state(descriptor, sampler_ids))
            .map_err(|error| error.of_stages(stages))
    }

    /// [`new_mesh_render_pipeline_state`](Self::new_mesh_render_pipeline_state), its
    /// translator's error naming no function.
    fn mesh_render_pipeline_state(
        &self,
        descriptor: &MeshPipelineDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        let samples = descriptor.raster_sample_count;
        if !(samples.is_power_of_two() && samples <= 64) {
            return Err(Error::Unsupported(Gap::RenderPipeline {
                kind: RenderPipelineKind::SampleCount,
            }));
        }
        let core = self.core();
        let began = host_time();
        let compiled = RenderCompiled::of_mesh(core, descriptor, false);
        (core.counters).render_content_made(host_time().saturating_sub(began));
        let mut compiled = compiled?;
        compiled.origin = Origin::mesh(descriptor, began);
        let made_of = (None, Some(Box::new(descriptor.clone())));
        state_of(
            (core, self.program()),
            Arc::new(compiled),
            made_of,
            sampler_ids,
        )
    }
}

/// [`Device::new_render_pipeline_state`](crate::Device::new_render_pipeline_state) of the handle of
/// `maker`'s device and program.
pub(crate) fn render_state_of(
    maker: (&Arc<Core>, &Arc<Program>),
    descriptor: &RenderPipelineDescriptor,
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<RenderPipelineState, Error> {
    let stages = || std::iter::once(&descriptor.vertex).chain(&descriptor.fragment);
    // A state made for indirect command buffers, whose commands' draws take no content of
    // their own, holds the map of extended-range textures from the start.
    let lowers = !descriptor.support_indirect_command_buffers
        && stages().any(|stage| matches!(stage, StageSource::Function(_)));
    let made_for = MadeFor::of(Chroma::own(maker.1.extended(lowers)));
    render_pipeline_state(maker, descriptor, made_for, Asked::default(), sampler_ids)
        .map_err(|error| error.of_stages(stages()))
}

/// [`render_state_of`], its translator's error naming no function; with `layered`, the
/// content whose fragment
/// function fetches those colours through an element holding a 2D array view
/// (`LoweringInputs::arrayed_fetches`) or a 3D one (`LoweringInputs::volume_fetches`), and with `words` (bit `i` the vertex function's buffer
/// slot `i`, bit `32 + i` the fragment function's), the content that holds those slots to
/// what their accesses need (`LoweringInputs::word_bound_buffers`), and with `aliases` (its
/// first the vertex function's texture slots, its second the fragment function's), the
/// content that declares each such slot as its bound texture's storage alias and converts
/// there (`LoweringInputs::storage_images`), and with `chroma`, the content that
/// decodes the 4:2:2 textures it reaches (`LoweringInputs::chroma_pairs`,
/// `LoweringInputs::chroma_handles`), reads those held in two planes
/// (`LoweringInputs::two_plane_slots`, `LoweringInputs::two_plane_handles`) and decodes those of
/// `BGR10_XR_sRGB` (`LoweringInputs::xr_srgb_slots`, `LoweringInputs::xr_srgb_handles`), its other
/// slots and handles without the map of extended-range textures where `chroma` leaves it out
/// (`LoweringInputs::no_extended_slots`, `LoweringInputs::no_extended_handles`), and with `fold`,
/// the twin whose vertex function folds what it names of the viewport into its position or fetches
/// its attributes itself ([`RenderPipelineState::folded`]), counted
/// ([`Metrics::depth_range_twins`](crate::Metrics::depth_range_twins),
/// [`Metrics::viewport_twins`](crate::Metrics::viewport_twins),
/// [`Metrics::pulled_twins`](crate::Metrics::pulled_twins)). The device's map of contents keeps each under the descriptor's key with them, and the cache directory neither
/// reads nor keeps such a content's record: a record is a state's own content's, one with that map
/// and one without. Where `asked` is an encoder's, the lookup counts in
/// [`Metrics::content_lookups_at_encode`](crate::Metrics), and a content made here counts in
/// [`Metrics::translations_at_encode`](crate::Metrics), and one for `chroma`'s 4:2:2 textures in
/// [`Metrics::chroma_contents`](crate::Metrics) too, and for its textures held in two planes in
/// [`Metrics::two_plane_contents`](crate::Metrics).
fn render_pipeline_state(
    maker: (&Arc<Core>, &Arc<Program>),
    descriptor: &RenderPipelineDescriptor,
    made_for: MadeFor,
    asked: Asked,
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<RenderPipelineState, Error> {
    let core = maker.0;
    refuse(descriptor)?;
    if asked.encode {
        core.counters.count(Metric::ContentLookupsAtEncode);
    }
    let (chroma, fold) = (made_for.chroma, made_for.fold);
    let key = KernelKey {
        pipeline: core.translator.queried_render_descriptor_key(descriptor),
        required: None,
        made_for,
        lowers: false,
    };
    let compiled = match core.kernels.find_render(&key) {
        Some(compiled) => compiled,
        None => {
            let began = host_time();
            if chroma.four_two_two() {
                core.counters.count(Metric::ChromaContents);
            }
            if chroma.two_plane() {
                core.counters.count(Metric::TwoPlaneContents);
            }
            let made = (|| -> Result<Arc<RenderCompiled>, Error> {
                let content = key.pipeline.digest();
                // A content for a pass's 2D arrays or for its draws' bindings or viewport has no
                // record of its own, nor has one that reads its commands' records, whose name
                // would be that of the state's content under the device's other form of executions.
                let own = key.made_for.is_own() && !reads_records(core, descriptor);
                let content = (content, chroma.kinds.maps());
                let record = match own {
                    true => recorded(core, descriptor, content),
                    false => None,
                };
                // The lowerings a record names, or those made now, which a content of its own
                // keeps in its record, its no inputs form's fragment lowering with them where
                // it needs one ([`RenderCompiled::bare`]).
                let (lowered, bare, mut lowerings, kept) = match record {
                    Some((lowered, bare, lowerings)) => (lowered, bare, lowerings, true),
                    None => {
                        let (lowered, lowerings) =
                            lowered_content(core, descriptor, &key.made_for, true)?;
                        (lowered, None, lowerings, false)
                    }
                };
                let mut bared = false;
                let mut compiled =
                    RenderCompiled::of(core, &lowered, key.made_for.clone(), || {
                        if let Some(bare) = bare {
                            return Ok(bare);
                        }
                        let (bare, made) =
                            lowered_without_inputs(core, descriptor, &lowered, &key.made_for)?;
                        (lowerings.bare, bared) = (made.fragment, true);
                        Ok(bare)
                    })?;
                if own && (!kept || bared) {
                    cache::keep_record(core, content, &lowerings);
                }
                let one = compiled.bare.is_some() && !compiled.takes_either();
                compiled.form_key = (own && one).then_some(*content.0);
                compiled.origin = Origin::render(descriptor, began);
                let twins = [
                    (fold.depth(), Metric::DepthRangeTwins),
                    (fold.viewport(), Metric::ViewportTwins),
                    (fold.pulled(), Metric::PulledTwins),
                ];
                for (_, twin) in twins.into_iter().filter(|&(folds, _)| folds) {
                    core.counters.count(twin);
                }
                Ok((core.kernels).keep_render(key, Arc::new(compiled), &core.counters))
            })();
            let nanos = host_time().saturating_sub(began);
            core.counters.render_content_made(nanos);
            if asked.encode {
                (core.counters).translation_at_encode(nanos);
            }
            if asked.extends {
                core.counters.extended_content(nanos);
            }
            made?
        }
    };
    let made_of = (Some(descriptor.clone()), None);
    state_of(maker, compiled, made_of, sampler_ids)
}

/// A state of `compiled` made of a render pipeline's descriptor or of a mesh pipeline's, its
/// samplers numbered as `sampler_ids` answers.
fn state_of(
    (core, program): (&Arc<Core>, &Arc<Program>),
    compiled: Arc<RenderCompiled>,
    (descriptor, mesh): (
        Option<RenderPipelineDescriptor>,
        Option<Box<MeshPipelineDescriptor>>,
    ),
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<RenderPipelineState, Error> {
    let numbered = number_samplers(
        core,
        compiled.numbered.clone(),
        &compiled.constexprs,
        sampler_ids,
        constexpr_unstated,
    )?;
    Ok(RenderPipelineState {
        inner: Arc::new(RenderInner {
            kept_by: crate::kept::KeptBy::default(),
            command: compiled.indirect.then(StateId::default),
            named: OnceLock::new(),
            compiled,
            tag: AtomicU64::new(0),
            numbered,
            descriptor,
            mesh,
            folded: Default::default(),
            taken: Mutex::new(LastUsed::new(MEMO_ENTRIES)),
            program: Arc::clone(program),
            asked: Made::default(),
            extended: Made::default(),
            kept_addresses: Default::default(),
        }),
    })
}

/// Whether a content's lines are drawn by the device's default rule rather than Bresenham's:
/// - its state takes more than one sample a pixel, where Metal covers the samples inside the shape
///   half a pixel to either side of the line, and Bresenham's rule every sample of a pixel or none;
///   or
/// - it enables alpha to coverage or alpha to one, which Vulkan's Bresenham mode does not take
///   (`VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766`).
fn lines_by_device_rule(fixed: &Fixed) -> bool {
    fixed.samples != vk::SampleCountFlags::TYPE_1 || fixed.alpha_to_coverage || fixed.alpha_to_one
}

/// The samplers a state of a content numbers and the constexpr samplers its functions sample
/// through ([`RenderCompiled::numbered`]).
type Numbering = (Vec<NumberedSampler>, Vec<(usize, CombinedSampler)>);

/// [`Gap::RenderPipeline`] of [`RenderPipelineKind::DrawInput`] for `cause`.
fn draw_input(cause: DrawInputCause) -> Error {
    Error::Unsupported(Gap::RenderPipeline {
        kind: RenderPipelineKind::DrawInput { cause },
    })
}

/// [`draw_input`] of a constexpr sampler whose use the translator states no device sampler for.
fn constexpr_unstated() -> Error {
    draw_input(DrawInputCause::ConstexprSampler)
}

/// The Vulkan stages a pipeline's functions are modules of, each with its function's table.
const FUNCTIONS: [(metal2vulkan::vk::ShaderStage, usize); 5] = {
    use metal2vulkan::vk::ShaderStage;
    [
        (ShaderStage::VERTEX, VERTEX),
        (ShaderStage::TESSELLATION_EVALUATION, VERTEX),
        (ShaderStage::FRAGMENT, FRAGMENT),
        (ShaderStage::TASK_EXT, OBJECT),
        (ShaderStage::MESH_EXT, MESH),
    ]
};

/// The samplers a state of `pipeline` numbers and the constexpr samplers its functions sample
/// through ([`RenderCompiled::numbered`]), and what a draw of it supplies.
/// A mesh render pipeline's (`mesh`) object and mesh stages take their threadgroup facts from the
/// state's specialization ([`MeshThreads`]) and each draw's region and group counts.
///
/// Err: [`Gap::RenderPipeline`] of [`RenderPipelineKind::DrawInput`] for a pipeline that reads
/// what a draw does not supply, its [`DrawInputCause`] naming what: a function table, a parameter
/// block longer than a ring chunk, push bytes past the
/// device's push `window` (`DeviceProfile::push_window`), or a push field or bind-time fact the
/// encoder does not fill.
fn draws(
    pipeline: &RenderPipeline,
    (nonzero_first_instance, window): (bool, u32),
    mesh: bool,
) -> Result<(Draws, Numbering), Error> {
    let translated = &pipeline.interface;
    if !pipeline.layout.sets.iter().all(of_the_device) {
        return Err(draw_input(DrawInputCause::DescriptorSet));
    }
    let table = |stage| match (stage, mesh) {
        (Stage::Vertex, false) => Ok(VERTEX),
        (Stage::Fragment, _) => Ok(FRAGMENT),
        (Stage::Object, true) => Ok(OBJECT),
        (Stage::Mesh, true) => Ok(MESH),
        _ => Err(draw_input(DrawInputCause::Stage)),
    };
    // The slot's address, rounded down to a multiple of its argument's alignment.
    let mut aligned = Vec::new();
    let mut encodes = Stated::default();
    let (mut stencil_color, mut stencil_faces) = (None, None);
    for dependency in &pipeline.dependencies {
        match dependency.fact {
            RuntimeFact::AddressAlignment {
                slot:
                    SlotRef {
                        stage,
                        class: SlotClass::Buffer,
                        index,
                    },
                align,
            } if align.is_power_of_two() => {
                aligned.push((table(stage)?, index, u64::from(align) - 1))
            }
            // A fragment function's stencil output on a device without stencil export, which the
            // pass's rendering takes as a colour (`Draws::stencil_values`).
            RuntimeFact::StencilValues { color } => stencil_color = Some(color),
            // A copy of a render command (`Draws::copies_commands`).
            RuntimeFact::CommandCopies => {}
            // What a function encodes that no command's record holds (`Draws::encodes`).
            fact if encodes.state(fact) => {}
            // An object or mesh function's workgroup of the state's maximum of threads in one row, a
            // multiple of its subgroup size, which the state's creation specializes
            // ([`MeshThreads`]).
            RuntimeFact::LocalSizeConstraint { .. } if mesh => {}
            // An object or mesh function's predicated walk votes in a workgroup word beside its
            // arena, which the translator counted against the stage's workgroup memory at the
            // creation (refusing a function whose word does not fit), and in the arena an object
            // function's threadgroup memory arguments share.
            RuntimeFact::PredicationVote if mesh => {}
            // An object function's threadgroup memory arguments, whose lengths the encoder sets
            // and a draw's state specializes ([`ObjectMemory`]).
            RuntimeFact::ObjectThreadgroupArena { .. } if mesh => {}
            // The depth a stage's call stack is made for, which the translator checks against the
            // descriptor when it compiles, and nothing on the device reads.
            RuntimeFact::CallStackDepth { .. } => {}
            // `RuntimeFact` is non-exhaustive: a fact this match does not name is one a draw does
            // not supply, and the refusal names it.
            fact => {
                return Err(draw_input(DrawInputCause::RuntimeFact {
                    fact: fact.name(),
                }));
            }
        }
    }
    let mut buffers = Vec::new();
    let mut textures = Vec::new();
    let mut queried = Vec::new();
    let mut texel_buffers = Vec::new();
    let mut usages = Vec::new();
    let mut storage_reads = Vec::new();
    let mut formatless = Vec::new();
    let mut extended_slots = [0u128; TABLES];
    let mut texel_swizzles = [false; TABLES];
    for (slot, used) in &translated.slots {
        let at = table(slot.stage)?;
        match (slot.class, used) {
            (SlotClass::Buffer, SlotInterface::Buffer(buffer))
                if buffer.kind == BufferKind::Buffer =>
            {
                buffers.push((at, slot.index, access(buffer.access)));
            }
            // A visible-function table, read as its words at the slot's pushed address: the
            // table's own, which no command writes (`crate::function_table`).
            (SlotClass::Buffer, SlotInterface::Buffer(buffer))
                if buffer.kind == BufferKind::VisibleFunctionTable
                    && matches!(at, VERTEX | FRAGMENT) => {}
            (SlotClass::Texture, SlotInterface::Texture(texture)) => {
                textures.push((at, slot.index, texture_access(texture.access)));
                let used = texture.access;
                if !(used.sample || used.read || used.write) {
                    queried.push((at, slot.index));
                }
                usages.push((at, slot.index, slot_usage(texture)));
                extended_slots[at] |= extended_slot(slot.index, texture);
                if texture.texture_type == metal2vulkan::metal::TextureType::TextureBuffer {
                    texel_buffers.push((at, slot.index));
                }
                if texture.storage && texture.access.read {
                    storage_reads.push((at, slot.index));
                }
                if texture.storage && !texture.declared_format {
                    formatless.push((at, slot.index));
                }
            }
            (SlotClass::Sampler, SlotInterface::Sampler(_)) => {}
            _ => return Err(draw_input(DrawInputCause::Slot)),
        }
    }
    // The samplers a state numbers: the vertex function's, then the fragment function's.
    let mut numbered = Vec::new();
    let mut firsts = [0; TABLES];
    for (stage, samplers) in &translated.numbered_samplers {
        firsts[table(*stage)?] = numbered.len();
        numbered.extend(samplers.iter().copied());
    }
    let mut constexprs = Vec::new();
    let mut fields = Vec::new();
    let mut fetched = Vec::new();
    let mut planes_fetched = Vec::new();
    let mut bicubic = Vec::new();
    let mut levels = Vec::new();
    let mut push_len = 0;
    let mut blocks = [None; TABLES];
    let mut constant_data = Vec::new();
    for placement in &translated.push {
        let at = table(placement.stage)?;
        if let Some((offset, size)) = placement.push_range {
            push_len = push_len.max(offset + size);
        }
        let mut address = None;
        for placed in &placement.fields {
            let offset = match placed.loc {
                PushLoc::Push { offset } => DrawPlace::Push(offset),
                PushLoc::ArgumentTable { offset } => DrawPlace::Block(at, offset),
                _ => return Err(draw_input(DrawInputCause::PushField)),
            };
            let named = slot_value(placed.field, |stage, slot| {
                (aligned.iter())
                    .find(|&&(of, at, _)| at == slot && table(stage).is_ok_and(|stage| stage == of))
                    .map_or(0, |&(_, _, mask)| mask)
            });
            if let Some((stage, value)) = named {
                let of = table(stage)?;
                match value {
                    FieldValue::BicubicTexels(slot) => bicubic.push((of, slot)),
                    FieldValue::TextureLevelBase(slot) => {
                        levels.push((of, slot, LevelViews::Own));
                    }
                    FieldValue::TextureWordBase(slot) => {
                        levels.push((of, slot, LevelViews::Words));
                    }
                    _ => {}
                }
                fields.push((offset, of, value));
                continue;
            }
            let value = match placed.field {
                // The function's parameter block's address, which a draw writes once the block is
                // in the ring.
                PushField::ArgumentTableAddress => match offset {
                    DrawPlace::Push(pushed) => {
                        address = Some(pushed);
                        continue;
                    }
                    DrawPlace::Block(..) => {
                        return Err(draw_input(DrawInputCause::ArgumentBlockAddress));
                    }
                },
                PushField::ConstexprSampler(sampler) => {
                    let SamplerRef::Constexpr(words) = sampler.sampler else {
                        return Err(draw_input(DrawInputCause::ConstexprSampler));
                    };
                    let first = firsts[at];
                    let place = (numbered[first..].iter())
                        .position(|&n| n == NumberedSampler::Constexpr(words))
                        .ok_or_else(|| draw_input(DrawInputCause::ConstexprSampler))?
                        + first;
                    constexprs.push((place, sampler));
                    FieldValue::ConstexprSampler(place)
                }
                // A pulled layout's stride: the descriptor's, which the content fixes, or one set
                // per bind (`MTLBufferLayoutStrideDynamic`), which a draw pushes from the slot's
                // binding.
                PushField::VertexBufferStride(layout) => {
                    let stride = (pipeline.vertex_input.pulled.iter())
                        .find(|pulled| pulled.buffer_index == layout)
                        .map(|pulled| pulled.stride);
                    match stride {
                        Some(VertexStride::Static(stride)) => FieldValue::Word(stride),
                        Some(VertexStride::PerBind) if at == VERTEX => {
                            FieldValue::VertexStride(layout)
                        }
                        _ => return Err(draw_input(DrawInputCause::PushField)),
                    }
                }
                PushField::ZeroAddress => FieldValue::ZeroAddress,
                // The function's constant data, which its module holds none of
                // (`crate::constants`).
                PushField::ConstantDataAddress => {
                    let data = (pipeline.stages.iter())
                        .filter(|stage| FUNCTIONS.contains(&(stage.stage, at)))
                        .find_map(|stage| stage.constant_data.clone())
                        .ok_or_else(|| draw_input(DrawInputCause::PushField))?;
                    constant_data.push((at, Constants::new(data)));
                    FieldValue::ConstantData
                }
                PushField::TexelSwizzles => {
                    texel_swizzles[at] = true;
                    FieldValue::TexelSwizzles
                }
                PushField::HandleLevels => FieldValue::HandleLevels,
                PushField::HandleWords => FieldValue::HandleWords,
                PushField::TessellationFactorAddress => FieldValue::TessellationFactors,
                PushField::TessellationFactorInstanceStride => FieldValue::TessellationFactorStride,
                PushField::TessellationFactorScale => {
                    match pushes(pipeline, PushField::IndirectRange) {
                        true => FieldValue::CommandFactorScale,
                        false => FieldValue::TessellationFactorScale,
                    }
                }
                PushField::PatchControlPoints => FieldValue::PatchControlPoints,
                PushField::PatchIndexAddress => FieldValue::PatchIndices,
                PushField::ControlPointIndexAddress => FieldValue::ControlPointIndices,
                // The encoder's reference, which a fragment function under the private alpha test
                // compares its color 0's alpha with.
                PushField::AlphaTestReference => FieldValue::AlphaTestReference,
                // The encoder's blend color, by which a fragment function that blends an
                // attachment itself weighs a term.
                PushField::BlendColor if at == FRAGMENT => FieldValue::BlendColor,
                // What each face of a draw leaves of a stencil output at its colour location, which
                // the draw writes over the 0 here. One in the parameter block is not supplied.
                PushField::StencilFaces if at == FRAGMENT => match offset {
                    DrawPlace::Push(pushed) => {
                        stencil_faces = Some(pushed);
                        FieldValue::Word(0)
                    }
                    DrawPlace::Block(..) => return Err(draw_input(DrawInputCause::PushField)),
                },
                // The pass's sample positions, which a fragment function reads by index.
                PushField::SamplePositions if at == FRAGMENT => FieldValue::SamplePositions,
                // The element a fragment function reads a colour attachment through, which the
                // draw pushes for the pass's attachment there.
                PushField::FetchedColor { color, .. } if at == FRAGMENT => {
                    fetched.push(color);
                    FieldValue::FetchedColor(color)
                }
                // The second-plane element a fragment function reads a fetched attachment's alpha
                // plane through, which the draw pushes for the pass's attachment there.
                PushField::FetchedPlane { color } if at == FRAGMENT => {
                    planes_fetched.push(color);
                    FieldValue::FetchedPlane(color)
                }
                // The pass's length, below which the vertex or mesh function's index selects its
                // layer.
                PushField::RenderTargetArrayLength if at == VERTEX || at == MESH => {
                    FieldValue::RenderTargetArrayLength
                }
                // The encoder's viewport count, below which the vertex or mesh function's index
                // selects its viewport.
                PushField::ViewportCount if at == VERTEX || at == MESH => FieldValue::ViewportCount,
                // The viewport's depth range, which a depth range twin's vertex function folds
                // into its position.
                PushField::DepthRangeFold if at == VERTEX => FieldValue::DepthRangeFold,
                // The map of a viewport Vulkan takes no form of, which a viewport twin's folds.
                PushField::ViewportFold if at == VERTEX => FieldValue::ViewportFold,
                // Both of each viewport, for one that selects its viewport.
                PushField::ViewportFolds if at == VERTEX => FieldValue::ViewportFolds,
                // An object or mesh function's region: its draw's threadgroup size, and the object
                // function's threads per grid and partial flag where its draw states them.
                PushField::DispatchRegion if at == OBJECT || at == MESH => {
                    FieldValue::DispatchRegion
                }
                // The address of the draw's group counts, which the object function or the
                // launcher reads.
                PushField::GroupCountsAddress if at == OBJECT => FieldValue::GroupCounts,
                // The execution range and the command a vertex function of a state made for
                // indirect command buffers reads (`crate::indirect`).
                PushField::IndirectRange if at == VERTEX => FieldValue::IndirectRange,
                PushField::IndirectSequence if at == VERTEX => FieldValue::IndirectSequence,
                PushField::IndirectBase if at == VERTEX => FieldValue::IndirectBase,
                // The records of an execution's commands that such a state's functions read where
                // the device runs them as multi-draws.
                // As a mesh pipeline's do, whose record is their own command's, and a direct
                // draw's too.
                PushField::IndirectRecords => FieldValue::IndirectRecords,
                PushField::IndirectLayout => FieldValue::IndirectLayout,
                // Where such a vertex function finds the strides its command binds buffers with.
                PushField::CommandStrides if at == VERTEX => FieldValue::CommandStrides,
                // And, where the function's push window does not hold every slot's word, the words
                // past it.
                PushField::CommandHeader if at == VERTEX => FieldValue::CommandHeader,
                _ => return Err(draw_input(DrawInputCause::PushField)),
            };
            fields.push((offset, at, value));
        }
        // The block, where there is one, is in one ring chunk, and its address in the range. A
        // placement with none leaves its table's: the address form's control stage states its
        // fields as a second placement of the vertex stage's, after the vertex function's.
        match (placement.argument_table_size, address) {
            (0, None) => {}
            (len @ 1.., Some(_)) if u64::from(len) > CHUNK => {
                return Err(draw_input(DrawInputCause::ArgumentBlock));
            }
            (len @ 1.., Some(address)) if blocks[at].is_none() => blocks[at] = Some((len, address)),
            _ => return Err(draw_input(DrawInputCause::ArgumentBlockAddress)),
        }
    }
    if push_len > window {
        return Err(draw_input(DrawInputCause::PushBytes));
    }
    let bindings = (pipeline.vertex_input.bindings.iter())
        .map(|binding| {
            let (alignment, end) = attributes(pipeline, binding.binding);
            DrawBinding {
                binding: binding.binding,
                index: binding.buffer_index,
                stride: match binding.stride {
                    VertexStride::Static(stride) => BindingStride::Static(stride),
                    VertexStride::PerBind => BindingStride::PerBind { alignment, end },
                },
                mask: u64::from(alignment) - 1,
                end,
                per_vertex: binding.input_rate == metal2vulkan::vk::VertexInputRate::VERTEX,
            }
        })
        .collect::<Vec<_>>();
    let pulled = pulled(pipeline);
    let divided = (pipeline.vertex_input.bindings.iter()).any(|binding| binding.divisor != 1);
    // Only a fragment stage states them.
    let mut own_pixel: Vec<u32> = (pipeline.stages.iter())
        .flat_map(|stage| stage.own_pixel_textures.iter().copied())
        .collect();
    own_pixel.sort_unstable();
    own_pixel.dedup();
    let sorted = |of: fn(&metal2vulkan::pipeline::StageModule) -> &Vec<u32>| {
        let mut all: Vec<u32> = (pipeline.stages.iter()).flat_map(of).copied().collect();
        all.sort_unstable();
        all.dedup();
        all
    };
    let in_place_colors = sorted(|stage| &stage.in_place_colors);
    let in_place_textures = sorted(|stage| &stage.in_place_textures);
    queried.sort_unstable();
    fetched.sort_unstable();
    fetched.dedup();
    planes_fetched.sort_unstable();
    planes_fetched.dedup();
    for (table, slot, asked) in &mut usages {
        let of = (fields.iter()).filter(|(_, of, _)| *of == *table);
        *asked |= crate::pipeline::updates(of.map(|&(_, _, value)| value), *slot);
    }
    let read = |&(table, slot, access): &(usize, u32, Access)| {
        let asked = (usages.iter()).find(|&&(of, at, _)| (of, at) == (table, slot));
        access == Access::Read
            && !storage_reads.contains(&(table, slot))
            && asked.is_some_and(|&(.., asked)| asked == TextureUsage::SHADER_READ)
    };
    let stored = (textures.iter())
        .filter(|used| !read(used))
        .copied()
        .collect();
    let pushes_levels = (fields.iter()).any(|&(_, _, value)| {
        matches!(
            value,
            FieldValue::TextureLevels(_)
                | FieldValue::TextureLevelBase(_)
                | FieldValue::TextureWordBase(_)
        )
    });
    let addresses = Addresses::of(&fields);
    let mesh_records = mesh
        && (fields.iter()).all(|&(_, table, value)| match value {
            FieldValue::DispatchRegion => false,
            FieldValue::BufferAddress { .. } => (fields.iter())
                .any(|&(_, of, value)| of == table && matches!(value, FieldValue::IndirectRecords)),
            _ => true,
        });
    let pushed = blocks == [None; TABLES];
    let offsets =
        pushed.then(|| Box::new(OffsetLayout::new(&fields, &bindings, &pulled, &buffers)));
    let ids = pushed.then(|| Box::new(IdLayout::new(&fields, &usages, &in_place_textures)));
    let writes = pipeline.graphics.vertex_writes_memory || mesh && translated.writes_memory;
    let addresses_early =
        (translated.unbound_reading_stages.iter()).any(|stage| *stage != Stage::Fragment);
    let early = match textures.iter().any(|(at, ..)| *at != FRAGMENT) {
        true => Some(Early::VertexTexture),
        false if writes => Some(Early::VertexWrite),
        false => addresses_early.then_some(Early::VertexAddress),
    };
    let mut draws = Draws {
        constant_data,
        buffers,
        textures,
        queried,
        texel_buffers,
        usages,
        stored,
        extended_slots,
        storage_reads,
        formatless,
        own_pixel,
        fetched,
        planes_fetched,
        in_place_colors,
        in_place_textures,
        bicubic,
        levels,
        bindings,
        pulled,
        strides: per_bind_strides(pipeline),
        reads_unbound: translated.reads_unbound_resources,
        blend_color_order: pipeline.graphics.blend_color_order,
        pushes_blend_color: pushes(pipeline, PushField::BlendColor),
        early,
        copies_commands: (pipeline.dependencies.iter())
            .any(|dependency| dependency.fact == RuntimeFact::CommandCopies),
        encodes,
        reaches_commands: false,
        handle_float_images: translated.handle_float_images,
        handle_float_writes: translated.handle_float_writes,
        handle_texel_reads: translated.handle_texel_reads,
        handle_samplers: translated.handle_samplers,
        texel_swizzles,
        planes: reads_second_planes(&pipeline.layout.sets),
        inputs: reads_input_attachments(&pipeline.layout.sets),
        writes_unbound: translated.writes_unbound_resources,
        unbound_storage: translated.unbound_storage_textures,
        writes_handles: translated.writes_unbound_textures,
        reaches_unbound: translated.reaches_unbound_handles,
        writes_memory: translated.writes_memory,
        slots_alone: false,
        texture_slots: [0; TABLES],
        push_len,
        fields,
        addresses,
        offsets,
        pushes_levels,
        ids,
        taken: None,
        blocks,
        spills: !pushed,
        first_instance_zero: divided && !nonzero_first_instance,
        patches: pipeline.graphics.tessellation.is_some(),
        factor_stride: pushes(pipeline, PushField::TessellationFactorInstanceStride),
        factor_scale: pushes(pipeline, PushField::TessellationFactorScale)
            && !pushes(pipeline, PushField::IndirectRange),
        control_point_index_type: (pipeline.graphics.tessellation.as_ref())
            .map_or(TessellationControlPointIndexType::None, |t| {
                t.control_point_index_type
            }),
        records: pushes(pipeline, PushField::IndirectRecords),
        mesh_records,
        patch_records: pushes(pipeline, PushField::IndirectRecords)
            && pipeline.graphics.tessellation.is_some(),
        selects_viewport: pipeline.graphics.writes_viewport_index,
        stencil_values: (stencil_color.zip(stencil_faces)).map(|(color, at)| StencilOutput {
            color,
            at,
            // An object or mesh function runs as often as Metal says, a vertex function does not.
            again: !(mesh && translated.writes_memory)
                && (pipeline.stages.iter())
                    .any(|s| (s.precision_notes).contains(&PrecisionNote::StencilOutputOverlap)),
        }),
        asks_textures: false,
        lasts: false,
        plain: false,
    };
    draws.asks_textures = draws.unbound_storage
        || !draws.stored.is_empty()
        || !draws.storage_reads.is_empty()
        || !draws.bicubic.is_empty()
        || !draws.levels.is_empty();
    draws.reaches_commands = draws.copies_commands || !draws.encodes.is_empty();
    draws.slots_alone = draws.reaches_slots_alone();
    for &(table, slot, _) in &draws.textures {
        draws.texture_slots[table] |= 1 << slot;
    }
    draws.lasts = !(draws.patch_records
        || draws.first_instance_zero
        || draws.pushes_levels
        || draws.stencil_values.is_some());
    draws.plain = draws.lasts
        && draws.fetched.is_empty()
        && draws.offsets.is_some()
        && !(draws.writes_unbound || draws.unbound_storage || draws.writes_memory)
        && !(draws.planes || draws.inputs || draws.records || mesh)
        && !pipeline.graphics.rasterizer_discard;
    draws.taken = Bindings::of(&draws).map(Box::new);
    Ok((draws, (numbered, constexprs)))
}

/// The largest vertex alignment, 1 at least, of the attributes `pipeline`'s fixed-function vertex
/// binding `binding` holds, and where they end.
fn attributes(pipeline: &RenderPipeline, binding: u32) -> (u32, u32) {
    let (mut alignment, mut end) = (1, 0);
    for attribute in (pipeline.vertex_input.attributes.iter()).filter(|a| a.binding == binding) {
        // Every fixed-function format has a block and a vertex alignment: link takes no other.
        let block = attribute.format.block();
        let size = block.map_or(0, |block| block.size);
        let aligned = block
            .and_then(|block| block.vertex_alignment())
            .unwrap_or(1);
        alignment = alignment.max(aligned);
        end = end.max(attribute.offset.saturating_add(size));
    }
    (alignment, end)
}

/// [`Draws::pulled`] of `pipeline`.
fn pulled(pipeline: &RenderPipeline) -> Vec<PulledBuffer> {
    let alone = |index: u32| {
        let slot = SlotRef {
            stage: Stage::Vertex,
            class: SlotClass::Buffer,
            index,
        };
        matches!(
            pipeline.interface.slots.get(&slot),
            Some(SlotInterface::Buffer(buffer)) if buffer.attributes_alone
        )
    };
    let mut pulled = BTreeMap::new();
    for attribute in (pipeline.vertex_input.pulled.iter())
        .filter(|a| pipeline.graphics.tessellation.is_none() && alone(a.buffer_index))
    {
        let index = attribute.buffer_index;
        let constant = attribute.step_function == VertexStepFunction::Constant;
        // One layout steps every attribute of a buffer.
        let buffer = (pulled.entry(index)).or_insert(PulledBuffer {
            index,
            mask: 0,
            end: 0,
            stride: match attribute.stride {
                _ if constant => Some(0),
                VertexStride::Static(stride) => Some(stride),
                VertexStride::PerBind => None,
            },
            per_vertex: constant || attribute.step_function == VertexStepFunction::PerVertex,
        });
        // Every format the shader fetches has a component or a packed word, and a size: link takes
        // no other.
        let alignment = vertex_alignment(attribute.format).unwrap_or(1);
        let size = (vk_vertex_format(attribute.format).ok())
            .and_then(|format| format.block())
            .map_or(0, |block| block.size);
        buffer.mask = buffer.mask.max(u64::from(alignment) - 1);
        buffer.end = buffer.end.max(attribute.offset.saturating_add(size));
    }
    pulled.into_values().collect()
}

/// The table of `stage`'s slots in a state's draws, `None` for a stage no render state has.
fn table_of(stage: Stage) -> Option<usize> {
    match stage {
        Stage::Vertex => Some(VERTEX),
        Stage::Fragment => Some(FRAGMENT),
        Stage::Object => Some(OBJECT),
        Stage::Mesh => Some(MESH),
        _ => None,
    }
}

/// The slots of `masks`, a mask a table, of the functions that run before the fragment function (a
/// vertex function, or a mesh state's object and mesh functions) and of the fragment function.
fn before_the_fragments(masks: [u32; TABLES]) -> (u32, u32) {
    (masks[VERTEX] | masks[OBJECT] | masks[MESH], masks[FRAGMENT])
}

/// Whether `later`, the draws of another content of the state of `whole`, write no more than
/// `whole` ([`writes_no_more`]), in the slots of either kind.
fn draws_write_no_more(whole: &Draws, later: &Draws) -> bool {
    let slot = |&(table, index, access): &(usize, u32, Access)| ((table, index), access);
    let no_more = |held: &[(usize, u32, Access)], made: &[(usize, u32, Access)]| {
        writes_no_more(
            (whole.writes_unbound, held.iter().map(slot)),
            (later.writes_unbound, made.iter().map(slot)),
        )
    };
    no_more(&whole.buffers, &later.buffers) && no_more(&whole.textures, &later.textures)
}

/// What the descriptor asks that the runtime does not build. Its tessellation state is not
/// among them: Metal reads it only for a post-tessellation vertex function, and ignores it for any
/// other, as the translator does; the translation states such a function (`unbuilt`).
fn refuse(d: &RenderPipelineDescriptor) -> Result<(), Error> {
    let kind = if !(d.raster_sample_count.is_power_of_two() && d.raster_sample_count <= 64) {
        RenderPipelineKind::SampleCount
    } else if d.max_vertex_amplification_count != 1 {
        RenderPipelineKind::VertexAmplification
    } else {
        return Ok(());
    };
    Err(Error::Unsupported(Gap::RenderPipeline { kind }))
}

/// Whether a draw of `pipeline` pushes `field`.
fn pushes(pipeline: &RenderPipeline, field: PushField) -> bool {
    (pipeline.interface.push.iter()).any(|p| p.fields.iter().any(|f| f.field == field))
}

/// What the translator's pipeline states that the runtime does not build, where it states one;
/// `enabled` is what device creation enabled, `mesh` whether it is a mesh render pipeline, whose
/// stages are a task stage (the object function's or its launcher), the mesh stage and the
/// fragment stage, `indirect` whether the state is made for indirect command buffers
/// (`supportIndirectCommandBuffers`), and `scaled` whether its descriptor enables the encoder's
/// factor scale (`tessellationFactorScaleEnabled`).
fn unbuilt(
    pipeline: &RenderPipeline,
    enabled: &EnabledCaps,
    (mesh, indirect, scaled): (bool, bool, bool),
) -> Option<RenderPipelineKind> {
    use metal2vulkan::vk::ShaderStage;
    let g = &pipeline.graphics;
    let requirements = &pipeline.requirements;
    // What the control stage reads of the encoder's beside the factors' address, with which no
    // command of an indirect command buffer draws: the instance stride of a per-instance step
    // function, or the scale.
    let tessellated = indirect
        && (pushes(pipeline, PushField::TessellationFactorInstanceStride)
            || (scaled && g.tessellation.is_some()));
    // A post-tessellation function's pipeline: its synthesized vertex and control stages, and the
    // function's evaluation stage.
    let stages: &[ShaderStage] = match (g.tessellation, mesh) {
        (Some(_), _) => &[
            ShaderStage::VERTEX,
            ShaderStage::TESSELLATION_CONTROL,
            ShaderStage::TESSELLATION_EVALUATION,
            ShaderStage::FRAGMENT,
        ],
        (None, true) => &[
            ShaderStage::TASK_EXT,
            ShaderStage::MESH_EXT,
            ShaderStage::FRAGMENT,
        ],
        (None, false) => &[ShaderStage::VERTEX, ShaderStage::FRAGMENT],
    };
    // A function table, which no command of an indirect command buffer binds.
    let table = indirect
        && pipeline.interface.slots.values().any(|slot| {
            matches!(slot, SlotInterface::Buffer(buffer) if buffer.kind != BufferKind::Buffer)
        });
    let synthesized = (pipeline.stages.iter()).any(|stage| !stages.contains(&stage.stage));
    let unenabled = !(requirements.features).is_subset(&enabled.features)
        || !(requirements.extensions).is_subset(&enabled.extensions);
    let separate = matches!(
        (g.depth_format, g.stencil_format),
        (Some(depth), Some(stencil)) if depth != stencil
    );
    Some(if separate {
        RenderPipelineKind::DepthStencilFormats
    } else if tessellated {
        RenderPipelineKind::Tessellation
    } else if table {
        RenderPipelineKind::DrawInput {
            cause: DrawInputCause::Slot,
        }
    } else if synthesized {
        RenderPipelineKind::SynthesizedStages
    } else if !(g.dynamic_states.iter()).all(|state| {
        let state = dynamic(*state);
        DYNAMIC.contains(&state)
            || (state == vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                && per_bind_strides(pipeline))
    }) {
        RenderPipelineKind::DynamicState
    } else if unenabled {
        RenderPipelineKind::DeviceFeature
    } else {
        return None;
    })
}

/// Whether a fixed-function vertex binding of `pipeline` takes its stride per bind
/// (`MTLBufferLayoutStrideDynamic`): its pipelines take the binding strides as dynamic state.
fn per_bind_strides(pipeline: &RenderPipeline) -> bool {
    (pipeline.vertex_input.bindings.iter()).any(|binding| binding.stride == VertexStride::PerBind)
}

/// The ash form of a translator dynamic state, as the pipeline holds it: the viewport and the
/// scissor are the with-count states, which set them with their count, as a pipeline holds no
/// state in both forms (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-04132 and -04133).
fn dynamic(state: metal2vulkan::vk::DynamicState) -> vk::DynamicState {
    match vk::DynamicState::from_raw(state.as_raw()) {
        vk::DynamicState::VIEWPORT => vk::DynamicState::VIEWPORT_WITH_COUNT,
        vk::DynamicState::SCISSOR => vk::DynamicState::SCISSOR_WITH_COUNT,
        other => other,
    }
}

/// `Fixed::written` of `pipeline`, whose second planes are `planes`, each its Metal colour and its
/// Vulkan attachment. The translator gives an attachment no output of the fragment function names
/// no write mask.
fn written_colors(pipeline: &RenderPipeline, planes: &[(u32, u32)]) -> u8 {
    let g = &pipeline.graphics;
    if g.rasterizer_discard {
        return 0;
    }
    let color = |at: u32| (planes.iter().find(|&&(_, plane)| plane == at)).map_or(at, |p| p.0);
    (0..)
        .zip(&g.color_attachments)
        .fold(0, |written, (at, attachment)| {
            let writes = attachment
                .as_ref()
                .is_some_and(|a| !a.write_mask.is_empty());
            written | u8::from(writes).checked_shl(color(at)).unwrap_or(0)
        })
}

impl Fixed {
    /// Its attachments' formats and samples, which the render pass object its `VkPipeline`s are
    /// made against holds (`crate::render_pass`).
    fn form(&self) -> crate::render_pass::Form {
        crate::render_pass::Form {
            colors: self.rendered(),
            depth: self.depth,
            stencil: self.stencil,
            samples: self.samples,
        }
    }

    /// The colour formats its `VkPipeline`s render: its attachments', and that of its stencil
    /// values.
    fn rendered(&self) -> Vec<vk::Format> {
        let mut colors = self.colors.clone();
        if let Some(at) = self.values.map(|color| color as usize) {
            if colors.len() <= at {
                colors.resize(at + 1, vk::Format::UNDEFINED);
            }
            colors[at] = vk::Format::R8_UNORM;
        }
        colors
    }

    /// Whether the pass's attachment at colour `at`, of format `format`, takes the content's
    /// draws: one of the content's own format there, or, where the content has the stencil values
    /// in the place of an attachment it writes nothing to, any, which its renderings leave out.
    fn stands(&self, at: usize, format: vk::Format) -> bool {
        let own = self.colors.get(at).copied();
        own == Some(format)
            || self.values == Some(at as u32)
                && own.is_some_and(|own| own != vk::Format::UNDEFINED)
                && format != vk::Format::UNDEFINED
    }

    /// The same state for a content whose fragment function writes its stencil output to the colour
    /// location `values`, which is none of the pass's, or, where `attached`, the pass has an
    /// attachment of its own at.
    fn with_values(mut self, values: Option<u32>, attached: bool) -> Fixed {
        if let Some(at) = values.map(|color| color as usize) {
            self.written &= !(1 << at);
            if attached {
                // Its own format is `R8_UNORM` there, in the attachment's place.
            } else if at + 1 == self.colors.len() {
                self.colors.pop();
                while self.colors.last() == Some(&vk::Format::UNDEFINED) {
                    self.colors.pop();
                }
            } else {
                self.colors[at] = vk::Format::UNDEFINED;
            }
        }
        self.values = values;
        self
    }

    /// The fixed-function state the translator states for `pipeline`, whose vertex function folds
    /// the depth range where `fold`.
    fn of(pipeline: &RenderPipeline, fold: bool) -> Fixed {
        let g = &pipeline.graphics;
        let bindings = (pipeline.vertex_input.bindings.iter())
            .map(|binding| vk::VertexInputBindingDescription {
                binding: binding.binding,
                // A stride set per bind is dynamic state (`VERTEX_INPUT_BINDING_STRIDE`), which
                // ignores every binding's stride here.
                stride: match binding.stride {
                    VertexStride::Static(stride) => stride,
                    VertexStride::PerBind => 0,
                },
                input_rate: vk::VertexInputRate::from_raw(binding.input_rate.as_raw()),
            })
            .collect();
        let divisors = (pipeline.vertex_input.bindings.iter())
            .filter(|binding| binding.divisor != 1)
            .map(|binding| vk::VertexInputBindingDivisorDescriptionKHR {
                binding: binding.binding,
                divisor: binding.divisor,
            })
            .collect();
        let attributes = (pipeline.vertex_input.attributes.iter())
            .map(|attribute| vk::VertexInputAttributeDescription {
                location: attribute.location,
                binding: attribute.binding,
                format: vk::Format::from_raw(attribute.format.as_raw()),
                offset: attribute.offset,
            })
            .collect();
        let factor =
            |factor: metal2vulkan::vk::BlendFactor| vk::BlendFactor::from_raw(factor.as_raw());
        let op = |op: metal2vulkan::vk::BlendOp| vk::BlendOp::from_raw(op.as_raw());
        let logic_op = (g.logic_op).map(|op| vk::LogicOp::from_raw(op.as_raw()));
        // An absent attachment's element is the first present one's, its format with it, so equal
        // elements stay equal.
        let present = g.color_attachments.iter().flatten().next();
        let blends = (g.color_blend_attachments().into_iter())
            .zip(&g.color_attachments)
            .map(|((mask, blend), attachment)| {
                let state = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(mask.as_raw()));
                let state = match blend {
                    Some(blend) => state
                        .blend_enable(true)
                        .src_color_blend_factor(factor(blend.src_color))
                        .dst_color_blend_factor(factor(blend.dst_color))
                        .color_blend_op(op(blend.color_op))
                        .src_alpha_blend_factor(factor(blend.src_alpha))
                        .dst_alpha_blend_factor(factor(blend.dst_alpha))
                        .alpha_blend_op(op(blend.alpha_op)),
                    None => state,
                };
                match (attachment.as_ref().or(present), logic_op) {
                    (Some(attachment), None) => kept_alpha_unwritten(
                        state,
                        vk::Format::from_raw(attachment.format.as_raw()),
                    ),
                    _ => state,
                }
            })
            .collect::<Vec<_>>();
        let colors = (g.color_attachments.iter())
            .map(|attachment| {
                attachment
                    .as_ref()
                    .map_or(vk::Format::UNDEFINED, |attachment| {
                        vk::Format::from_raw(attachment.format.as_raw())
                    })
            })
            .collect();
        let format = |format: Option<metal2vulkan::vk::Format>| {
            format.map_or(vk::Format::UNDEFINED, |format| {
                vk::Format::from_raw(format.as_raw())
            })
        };
        let written = |state: &vk::PipelineColorBlendAttachmentState| {
            state.blend_enable == vk::TRUE && !state.color_write_mask.is_empty()
        };
        let blended = blends.iter().any(written);
        Fixed {
            bindings,
            divisors,
            attributes,
            patch_control_points: g.tessellation.map_or(0, |t| t.patch_control_points),
            discard: g.rasterizer_discard,
            samples: vk::SampleCountFlags::from_raw(g.rasterization_samples.as_raw()),
            alpha_to_coverage: g.alpha_to_coverage,
            alpha_to_one: g.alpha_to_one,
            sample_mask: g.sample_mask,
            blends,
            writes: Vec::new(),
            logic_op,
            colors,
            planes: 0,
            values: None,
            imageless: 0,
            written: 0,
            blended,
            depth: format(g.depth_format),
            stencil: format(g.stencil_format),
            fold,
        }
    }
}

impl Fixed {
    /// These states, on a driver of the row [`DriverBug::SecondOutputBesideColors`] with attachment
    /// 1's writes turned off by the pipeline (`VkPipelineColorWriteCreateInfoEXT`) under a full
    /// write mask, where attachment 0 blends by a second output of the fragment function and
    /// attachment 1 stands beside it with an empty mask: that driver takes such a mask for leave to
    /// drop the second output. Neither form writes attachment 1. Any other content's states, and
    /// every content's on another driver, are what they were.
    ///
    /// Err: [`RenderPipelineKind::SecondOutput`] for such a content on such a driver without the
    /// extension's feature.
    fn beside_a_second_output(mut self, core: &Core) -> Result<Fixed, Error> {
        let reads_second = |factor: vk::BlendFactor| {
            matches!(
                factor,
                vk::BlendFactor::SRC1_COLOR
                    | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
                    | vk::BlendFactor::SRC1_ALPHA
                    | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
            )
        };
        let stands = (self.colors.get(1)).is_some_and(|&color| color != vk::Format::UNDEFINED);
        let count = self.blends.len();
        let [first, second, ..] = &mut self.blends[..] else {
            return Ok(self);
        };
        let by_second = first.blend_enable == vk::TRUE
            && [
                first.src_color_blend_factor,
                first.dst_color_blend_factor,
                first.src_alpha_blend_factor,
                first.dst_alpha_blend_factor,
            ]
            .into_iter()
            .any(reads_second);
        if !(by_second
            && stands
            && second.color_write_mask.is_empty()
            && core.has_bug(DriverBug::SecondOutputBesideColors))
        {
            return Ok(self);
        }
        if core.capabilities.features.color_writes.color_write_enable != vk::TRUE {
            return Err(Error::Unsupported(Gap::RenderPipeline {
                kind: RenderPipelineKind::SecondOutput,
            }));
        }
        *second = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        self.writes = (0..count).map(|at| vk::Bool32::from(at != 1)).collect();
        Ok(self)
    }
}

/// `state` of an attachment of `format` in a pipeline without a logic operation, its alpha left
/// out of the write mask where the blend stores the alpha it read: alpha factors `ZERO` and `ONE`
/// under `ADD`, into a format of unsigned normalized alpha.
///
/// The two states store the same bits. Vulkan's result is `As0 * 0 + Ad * 1` with each value
/// clamped to `[0, 1]` before the blend, computed at no less than the format's precision, so it is
/// `Ad`; and without the bit "the value in memory is unmodified". What the clamp makes of a NaN is
/// the device's, and `Ad` one of its answers. An sRGB format's alpha is linear.
/// Alpha to coverage and alpha to one read the shader's alpha before the blend, and a second
/// output is no factor of this alpha. Every other state is `state`: a float format clamps
/// nothing, and an infinite alpha times 0 is no 0; a signed normalized one has two codes of -1, of
/// which a write may change one into the other; and a logic operation takes the blend's place.
///
/// A program that sets both states for one fragment function has it compiled once with it, where the
/// driver compiles the shader again for each write mask, as NVIDIA's does
/// (`tests::kept_alpha`).
pub(crate) fn kept_alpha_unwritten(
    state: vk::PipelineColorBlendAttachmentState,
    format: vk::Format,
) -> vk::PipelineColorBlendAttachmentState {
    use vk::Format as F;
    let normalized = matches!(
        format,
        F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_UNORM
            | F::B8G8R8A8_SRGB
            | F::A2R10G10B10_UNORM_PACK32
            | F::A2B10G10R10_UNORM_PACK32
            | F::R16G16B16A16_UNORM
    );
    let kept = state.blend_enable == vk::TRUE
        && state.alpha_blend_op == vk::BlendOp::ADD
        && state.src_alpha_blend_factor == vk::BlendFactor::ZERO
        && state.dst_alpha_blend_factor == vk::BlendFactor::ONE;
    match normalized && kept {
        true => state.color_write_mask(state.color_write_mask & !vk::ColorComponentFlags::A),
        false => state,
    }
}

/// `Fixed::imageless` of a content whose colour attachments' pixel formats are `colors`.
fn imageless_colors(colors: &[Option<metal2vulkan::metal::PixelFormat>; 8]) -> u8 {
    use metal2vulkan::metal::format::{footprint, Footprint};
    (colors.iter().enumerate())
        .filter(|(_, pf)| pf.and_then(footprint) == Some(Footprint::NoTexture))
        .fold(0, |bits, (at, _)| bits | 1 << at)
}

/// `descriptor` with each `Function` stage lowered under `stages` through the cache directory
/// ([`lower`]), and the keys of the lowerings, which the content's record keeps
/// ([`cache::keep_record`]).
fn lower_stages(
    core: &Core,
    descriptor: &RenderPipelineDescriptor,
    mut stages: RenderStageInputs,
    entries: &StageEntries,
) -> Result<(RenderPipelineDescriptor, Lowerings), Error> {
    let mut lowered = descriptor.clone();
    let mut lowerings = Lowerings {
        vertex: None,
        fragment: None,
        bare: None,
    };
    if let (StageSource::Function(function), Some(inputs)) = (&descriptor.vertex, &stages.vertex) {
        let of = TranslatorCall::Render;
        let function = lower(core, function, inputs, entries, of);
        let function = function.map_err(Error::translation)?;
        lowerings.vertex = Some(*function.key().digest());
        lowered.vertex = StageSource::Compiled(function);
    }
    // The fragment function's push fields start at the vertex function's end, in the floor's one
    // range, which the vertex function as lowered answers: it may push more for its content (a slot
    // declared as its texture's storage alias) than the descriptor's own would.
    if let (Some(StageSource::Function(function)), Some(inputs)) =
        (&descriptor.fragment, &mut stages.fragment)
    {
        if let StageSource::Compiled(vertex) = &lowered.vertex {
            inputs.push_base = vertex.fragment_push_base();
        }
        let of = TranslatorCall::FragmentLowering;
        let function = lower(core, function, inputs, entries, of);
        let function = function.map_err(Error::translation)?;
        lowerings.fragment = Some(*function.key().digest());
        lowered.fragment = Some(StageSource::Compiled(function));
    }
    Ok((lowered, lowerings))
}

/// Whether the functions of a state of `descriptor` read what an indirect command states in its
/// record (`VariantKey::indirect_records`): one made for indirect command buffers, on a device
/// that runs an execution as multi-draws (`crate::indirect::Form::Draws`).
fn reads_records(core: &Core, descriptor: &RenderPipelineDescriptor) -> bool {
    descriptor.support_indirect_command_buffers
        && (core.indirect.as_ref()).is_some_and(|indirect| indirect.reads_records())
}

/// `descriptor` with each `Function` stage lowered ([`lower_stages`]) under the translator's inputs
/// for it (`Device::render_stage_inputs`), and under what the content is made for beside it
/// ([`MadeFor`]): the colours of its `layered` fetched through 2D array or 3D views, its functions'
/// bindings ([`under_bindings`]), and the vertex function folding what its `fold` names of the
/// viewport into its position (`VariantKey::depth_range_fold`, `VariantKey::viewport_fold`,
/// [`RenderPipelineState::folded`]), the functions of a state made for
/// indirect command buffers reading their command's record where the device runs an execution as
/// multi-draws ([`reads_records`]); where `inputs`, on a device without the feedback loop, the
/// fragment function reading its colours in place through the input attachments of a render pass
/// object of the own inputs form (`VariantKey::input_attachments`, `crate::render_pass`), and
/// else not, for the no inputs form ([`RenderCompiled::bare`]); on a device with coherent
/// tile-image reads (`floor::Capabilities::tile_image_color_read`), every content's fragment function reading the
/// colours it fetches in place through their tile images (`VariantKey::tile_image_attachments`).
pub(crate) fn lowered_content(
    core: &Core,
    descriptor: &RenderPipelineDescriptor,
    made_for: &MadeFor,
    inputs: bool,
) -> Result<(RenderPipelineDescriptor, Lowerings), Error> {
    let entries = &core.entries;
    let (layered, fold) = (made_for.layered, made_for.fold);
    let mut variant = VariantKey::new();
    variant.depth_range_fold = fold.depth();
    variant.viewport_fold = fold.viewport();
    variant.pulled_attributes = fold.pulled();
    variant.indirect_records = reads_records(core, descriptor);
    if inputs && !core.capabilities.feedback_loop {
        variant.input_attachments = core.capabilities.in_place_colors as u8;
    }
    variant.tile_image_attachments = core.capabilities.tile_image_color_read;
    let mut stages = translating(core, TranslatorCall::Render, |budget| {
        (core.translator).render_stage_inputs(descriptor, &variant, budget, entries)
    })
    .map_err(Error::translation)?;
    if let Some(inputs) = stages.vertex.as_mut() {
        under_bindings(inputs, Stage::Vertex, made_for);
    }
    if let Some(inputs) = stages.fragment.as_mut() {
        inputs.arrayed_fetches = Layered::colors(layered.arrays).collect();
        inputs.volume_fetches = Layered::colors(layered.volumes).collect();
        inputs.placed_samples = made_for.placed;
        under_bindings(inputs, Stage::Fragment, made_for);
    }
    let lowered = lower_stages(core, descriptor, stages, entries);
    core.note_entries();
    lowered
}

/// The no inputs form ([`RenderCompiled::bare`]) of a content of `descriptor`, whose own form
/// [`lowered_content`] lowered as `lowered` under `made_for`: its fragment function lowered again
/// without the input attachments, behind the vertex function already lowered, which reads none
/// (`VariantKey::input_attachments` is the fragment stage's alone).
fn lowered_without_inputs(
    core: &Core,
    descriptor: &RenderPipelineDescriptor,
    lowered: &RenderPipelineDescriptor,
    made_for: &MadeFor,
) -> Result<(RenderPipelineDescriptor, Lowerings), Error> {
    let mut descriptor = descriptor.clone();
    descriptor.vertex = lowered.vertex.clone();
    lowered_content(core, &descriptor, made_for, false)
}

/// `descriptor` with each `Function` stage the lowering its content's record names, where the
/// cache directory holds the record of `content`, the descriptor's key and whether the content
/// holds the map of extended-range textures (`Kinds::maps`), and every lowering it
/// names (the key holds each stage's kind, so the record names a lowering for each `Function`
/// stage the compile lowered, as [`lower_stages`] kept them): read with no decode or
/// specialization of a function, counted
/// ([`Metrics::render_records_read`](crate::Metrics::render_records_read), each lowering in
/// `translations_loaded`); with it, the descriptor of the content's no inputs form, its fragment
/// stage the record's lowering of it, where the record names one ([`RenderCompiled::bare`]), and
/// the record's lowerings. None where it holds no record, and the content takes the path of a content with no
/// record; a record that names a lowering the directory no longer holds is counted
/// ([`Metrics::render_records_stale`](crate::Metrics::render_records_stale)).
fn recorded(
    core: &Core,
    descriptor: &RenderPipelineDescriptor,
    (content, extended): (&Hash256, bool),
) -> Option<(
    RenderPipelineDescriptor,
    Option<RenderPipelineDescriptor>,
    Lowerings,
)> {
    let lowerings = core.caches.record(content, extended)?;
    let read = |key: Option<Hash256>| {
        key.map(|key| match loaded(core, &FunctionCompileKey::new(key))? {
            Kept::Lowered(function) => Some(function),
            Kept::Refused(_) | Kept::Observes => None,
        })
    };
    let (vertex, fragment) = (read(lowerings.vertex), read(lowerings.fragment));
    let bare = read(lowerings.bare);
    if [&vertex, &fragment, &bare]
        .iter()
        .any(|s| matches!(s, Some(None)))
    {
        core.counters.count(Metric::RenderRecordsStale);
        return None;
    }
    let mut lowered = descriptor.clone();
    if let Some(Some(vertex)) = vertex {
        lowered.vertex = StageSource::Compiled(vertex);
        core.counters.count(Metric::TranslationsLoaded);
    }
    if let Some(Some(fragment)) = fragment {
        lowered.fragment = Some(StageSource::Compiled(fragment));
        core.counters.count(Metric::TranslationsLoaded);
    }
    let bare = bare.flatten().map(|fragment| {
        core.counters.count(Metric::TranslationsLoaded);
        let mut bare = lowered.clone();
        bare.fragment = Some(StageSource::Compiled(fragment));
        bare
    });
    core.counters.count(Metric::RenderRecordsRead);
    Some((lowered, bare, lowerings))
}

/// What a content's compile reads of its descriptor beside its translated pipeline
/// ([`RenderCompiled::compiled`]).
#[derive(Clone)]
struct Content {
    /// The descriptor's `rasterSampleCount`.
    samples: u32,
    /// Its colour attachments' pixel formats, by index.
    colors: [Option<metal2vulkan::metal::PixelFormat>; 8],
    /// Its `inputPrimitiveTopology`; `Unspecified` for a mesh descriptor, which has none.
    class: PrimitiveTopologyClass,
    /// Its `supportIndirectCommandBuffers`.
    indirect: bool,
    /// Its `tessellationFactorScaleEnabled`; false for a mesh descriptor, which has none.
    scaled: bool,
    /// What the content is made for beside its descriptor ([`RenderCompiled::content`]): the map of
    /// extended-range textures alone for a mesh descriptor's.
    made_for: MadeFor,
    /// Whether its fragment function may read `[[position]]`'s z or w
    /// ([`RenderCompiled::reads_position_depth`]).
    reads_position_depth: bool,
    /// Its descriptor's `openGLModeEnabled`.
    open_gl: bool,
    /// A mesh descriptor's threadgroups; `None` for a render pipeline descriptor's.
    mesh: Option<MeshThreads>,
    /// The lengths of its object function's threadgroup memory arguments, each by its index
    /// ([`ObjectMemory`]); empty where it has none.
    object_lengths: Vec<(u32, u32)>,
}

impl Content {
    /// What its shader modules are specialized on.
    fn specialized(&self) -> Specialized<'_> {
        (self.samples, self.mesh, &self.object_lengths)
    }
}

/// What a content specializes its shader modules on: the raster sample count, a mesh state's
/// threadgroups, and the lengths of its object function's threadgroup memory arguments, each by its
/// index.
type Specialized<'a> = (u32, Option<MeshThreads>, &'a [(u32, u32)]);

/// A blend implemented by the fragment function needs the value the previous fragment
/// stored at this pixel. Neither a shadow sampled between draws nor a bare pass suffices.
fn requires_ordered_input(pipeline: &RenderPipeline) -> bool {
    pipeline
        .requirements
        .features
        .contains(&metal2vulkan::device::VkFeature::RasterizationOrderColorAttachmentAccess)
}

impl RenderCompiled {
    /// Whether a mesh draw of an indirect command buffer runs with it: a mesh state made with
    /// `supportIndirectCommandBuffers`, whose functions read their command's record.
    pub(crate) fn reads_mesh_records(&self) -> bool {
        self.indirect && self.draws.mesh_records
    }

    /// The translation of `lowered`, a descriptor whose `Function` stages are lowered
    /// ([`lower_stages`], [`recorded`]) for `content` ([`content`](Self::content)), its fragment
    /// function fetching the colours of its first through elements holding 2D array views
    /// ([`RenderCompiled::layered`]), with its shader modules and no `VkPipeline` made. On a device without
    /// the feedback loop, where its fragment function reads an input attachment, with the
    /// translation of the descriptor `bare` lowers for the no inputs form too
    /// ([`RenderCompiled::bare`]), unless it requires an ordered input attachment or reads an alpha plane that needs its own
    /// input.
    fn of(
        core: &Arc<Core>,
        lowered: &RenderPipelineDescriptor,
        content: MadeFor,
        bare: impl FnOnce() -> Result<RenderPipelineDescriptor, Error>,
    ) -> Result<RenderCompiled, Error> {
        let translator = &core.translator;
        let of = TranslatorCall::Render;
        let pipeline = translating(core, of, |budget| {
            translator.compile_render_pipeline(lowered, budget)
        })
        .map_err(Error::translation)?;
        let colors = (lowered.color_attachments).map(|color| color.map(|c| c.pixel_format));
        let inputs =
            !core.capabilities.feedback_loop && reads_input_attachments(&pipeline.layout.sets);
        // A two-plane colour fetch reads its alpha at the plane's own input binding.
        // It has no sampled form without the loop. Keep the own-inputs form alone.
        let plane_input = inputs
            && metal2vulkan::metal::format::second_plane_attachments(&colors)
                .iter()
                .any(|&(_, plane)| {
                    pipeline.layout.sets.iter().any(|set| {
                        set.set == metal2vulkan::pipeline::INPUT_ATTACHMENT_SET
                            && set.bindings.iter().any(|binding| binding.binding == plane)
                    })
                });
        let bare = match inputs && !plane_input && !requires_ordered_input(&pipeline) {
            true => {
                let bare = bare()?;
                let compiled = translating(core, of, |budget| {
                    translator.compile_render_pipeline(&bare, budget)
                });
                Some(compiled.map_err(Error::translation)?)
            }
            false => None,
        };
        // Metal makes no pipeline of a vertex function that writes `[[point_size]]` under the line
        // or the triangle class.
        let class = lowered.input_primitive_topology;
        if pipeline.graphics.writes_point_size
            && matches!(
                class,
                PrimitiveTopologyClass::Line | PrimitiveTopologyClass::Triangle
            )
        {
            return Err(Error::Refused(Refusal::PointSizeTopology { class }));
        }
        let content = Content {
            samples: lowered.raster_sample_count,
            colors,
            class,
            indirect: lowered.support_indirect_command_buffers,
            scaled: (lowered.tessellation).is_some_and(|t| t.factor_scale_enabled),
            made_for: content,
            open_gl: lowered.private.open_gl_mode_enabled,
            // Lowered, the fragment function is compiled (`lower_stages`, `recorded`).
            reads_position_depth: match &lowered.fragment {
                None => false,
                Some(StageSource::Compiled(function)) => function.reads_position_depth(),
                Some(StageSource::Function(_)) => true,
            },
            mesh: None,
            object_lengths: Vec::new(),
        };
        Self::compiled(core, &pipeline, bare.as_ref(), plane_input, content)
    }

    /// The translation of mesh descriptor `d`, whose stages are lowered here, with its shader
    /// modules, their object and mesh stages specialized to the state's workgroups
    /// ([`MeshThreads`]), and no `VkPipeline` made; where `swizzled`, its functions look up the
    /// swizzle of each texture buffer they read (`VariantKey::texel_swizzles`).
    fn of_mesh(
        core: &Arc<Core>,
        d: &MeshPipelineDescriptor,
        swizzled: bool,
    ) -> Result<RenderCompiled, Error> {
        let translator = &core.translator;
        let of = TranslatorCall::Render;
        let mut variant = VariantKey::new();
        variant.texel_swizzles = swizzled;
        let pipeline = translating(core, of, |budget| {
            translator.compile_mesh_pipeline_variant(d, &variant, budget)
        })
        .map_err(Error::translation)?;
        let limits = &translator.profile().limits().mesh;
        let mesh = MeshThreads::of(&pipeline, d, limits)?;
        // The arguments, none of which an encoder has set.
        let object_lengths = match object_arena(&pipeline) {
            Some(_) => (pipeline.stages.iter())
                .flat_map(|stage| &stage.specialization.constants)
                .filter_map(|constant| match constant.key {
                    SpecKey::TgLength(index) => Some((index, 0)),
                    _ => None,
                })
                .collect(),
            None => Vec::new(),
        };
        let content = Content {
            samples: d.raster_sample_count,
            colors: (d.color_attachments).map(|color| color.map(|c| c.pixel_format)),
            class: PrimitiveTopologyClass::Unspecified,
            indirect: d.support_indirect_command_buffers,
            scaled: false,
            made_for: MadeFor::of(Chroma {
                kinds: Chroma::EXTENDED.kinds.texels(swizzled),
                ..Chroma::EXTENDED
            }),
            open_gl: false,
            // A mesh state lowers no function apart from its compile, so a fragment function of
            // its AIR is taken to read it.
            reads_position_depth: match &d.fragment {
                None => false,
                Some(StageSource::Compiled(function)) => function.reads_position_depth(),
                Some(StageSource::Function(_)) => true,
            },
            mesh: Some(mesh),
            object_lengths,
        };
        let mut compiled = Self::compiled(core, &pipeline, None, false, content.clone())?;
        compiled.object_memory = ObjectMemory::of(pipeline, content, limits);
        Ok(compiled)
    }

    /// The content of translated `pipeline`, of what its descriptor states beside it (`content`):
    /// its shader modules, and no `VkPipeline` made; on a device without the feedback loop, with
    /// its no inputs form ([`RenderCompiled::bare`]), of the modules of `bare`, its second
    /// translation, where it has one.
    ///
    /// Err: as [`of`](Self::of); [`DrawInputCause::DescriptorSet`] where the fragment function
    /// reads an input attachment and no second translation that reads none, of the same slots and
    /// push fields, is given. An ordered blend has only the own inputs form and requires
    /// its ordering at the draw.
    /// A read of an alpha plane through its own input (`plane_input`) has only the first
    /// translation and requires that form at the draw.
    fn compiled(
        core: &Arc<Core>,
        pipeline: &RenderPipeline,
        bare: Option<&RenderPipeline>,
        plane_input: bool,
        content: Content,
    ) -> Result<RenderCompiled, Error> {
        let translator = &core.translator;
        let mesh = content.mesh;
        let made = (mesh.is_some(), content.indirect, content.scaled);
        if let Some(kind) = unbuilt(pipeline, translator.profile().enabled(), made) {
            return Err(Error::Unsupported(Gap::RenderPipeline { kind }));
        }
        // No helper compiles a render stage: one past the kernels' bound compiles here, counted,
        // and one past the render stages' own bound is refused.
        let heaviest = (pipeline.stages.iter())
            .map(|stage| stage.stats.entry_weight)
            .max();
        if let Some(weight) = heaviest.filter(|&weight| weight > crate::stage::bound()) {
            core.counters.render_past_kernel_bound(weight);
        }
        if let Some(weight) = heaviest.filter(|&weight| weight > crate::stage::RENDER_STAGE_WEIGHT)
        {
            return Err(Error::Unsupported(Gap::StageSize {
                weight,
                cause: StageGap::RenderStage,
            }));
        }
        let nonzero_first_instance = translator
            .profile()
            .limits()
            .supports_non_zero_first_instance;
        let window = translator.profile().push_window();
        let window = (nonzero_first_instance, window);
        let (draws, (numbered, constexprs)) = draws(pipeline, window, mesh.is_some())?;
        // Set 2 is in a pipeline's layout only on a device that holds its layout, whose profile
        // makes such a texture.
        if draws.planes && core.planes_layout.is_none() {
            return Err(draw_input(DrawInputCause::DescriptorSet));
        }
        let modules = |words| Modules::of(core, &pipeline.stages, content.specialized(), words);
        let plain = Set::of(modules(false)?);
        let mut notes: Vec<_> = constexpr_notes(translator.profile(), &constexprs).collect();
        // Where a stage declares `SpecKey::TexelBufferWords`, whether one reaches a texture buffer
        // through a handle: the content's words twin is made beside it.
        let mut handles = None;
        for stage in &pipeline.stages {
            for constant in &stage.specialization.constants {
                if let SpecKey::TexelBufferWords { handles: h, .. } = constant.key {
                    handles = Some(handles.unwrap_or(false) | h);
                }
            }
            notes.extend(stage.precision_notes.iter().copied());
        }
        // The words twin's modules: each stage's specialized with the constant true.
        let words = match handles {
            Some(_) => {
                core.counters.count(Metric::WordContents);
                Some(Set::of(modules(true)?))
            }
            None => None,
        };
        notes.sort_unstable();
        notes.dedup();
        // A state whose fragment function reaches an imageblock is not made (`unbuilt`), so its
        // sample is its colors alone.
        let imageblock_sample =
            metal2vulkan::metal::format::imageblock_sample_length(&content.colors);
        // A descriptor that names the line or the point class (`inputPrimitiveTopology`) gives
        // that class's key: its `VkPipeline` is a main one too, made as the primary class's is.
        let named = match (draws.patches, content.class) {
            (false, PrimitiveTopologyClass::Line) => Some(vk::PrimitiveTopology::LINE_LIST),
            (false, PrimitiveTopologyClass::Point) => Some(vk::PrimitiveTopology::POINT_LIST),
            _ => None,
        };
        let planes = metal2vulkan::metal::format::second_plane_attachments(&content.colors);
        let folds = content.made_for.fold.depth()
            && draws.folds(|value| matches!(value, FieldValue::DepthRangeFold));
        // Whether the state's own attachments, or their second planes, reach the location its
        // stencil output takes.
        let values = draws.stencil_values.map(|output| output.color);
        let attached = values.is_some_and(|at| {
            (content.colors.get(at as usize)).is_some_and(Option::is_some)
                || planes.iter().any(|&(_, plane)| plane == at)
        });
        let fixed = Fixed {
            planes: planes.len(),
            imageless: imageless_colors(&content.colors),
            written: written_colors(pipeline, &planes),
            ..Fixed::of(pipeline, folds)
        }
        .with_values(values, attached);
        let mut own = FormSets {
            pass: None,
            plain,
            words,
        };
        let mut no_inputs = None;
        let fixed = fixed.beside_a_second_output(core)?;
        if !core.capabilities.feedback_loop {
            let passes = &core.render_passes;
            let pass = passes.compat(core, &fixed.form(), true)?;
            let ordered = requires_ordered_input(pipeline);
            if ordered && (!pass.ordered || !draws.inputs) {
                return Err(draw_input(DrawInputCause::DescriptorSet));
            }
            own.pass = Some(pass);
            if !ordered && !plane_input {
                let pass = passes.compat(core, &fixed.form(), false)?;
                let twin = own.words.is_some();
                no_inputs = Some(match (draws.inputs, bare) {
                    (false, _) => own.against(pass),
                    (true, Some(bare)) => {
                        FormSets::bare(core, pass, (bare, &draws), (window, twin), &content)?
                    }
                    (true, None) => return Err(draw_input(DrawInputCause::DescriptorSet)),
                });
            }
        }
        let past_slots = draws.through_handles().any()
            || handles == Some(true)
            || draws.reaches_unbound
            || draws.early.is_some();
        core.counters.rise(Gauge::RenderContents);
        if pipeline.graphics.interpolates_at_sample {
            core.counters.count(Metric::SampleInterpolatingStates);
        }
        Ok(RenderCompiled {
            core: Arc::clone(core),
            origin: Origin::unnamed(),
            own,
            bare: no_inputs,
            fixed,
            parts: Parts::default(),
            named,
            word_handles: handles.unwrap_or(false),
            past_slots,
            looks_again: past_slots || !draws.slots_alone,
            rasterizes_points: pipeline.graphics.writes_point_size
                || content.class == PrimitiveTopologyClass::Point,
            interpolates_at_sample: pipeline.graphics.interpolates_at_sample,
            usual: Raster {
                clip: DepthClip::of(
                    false,
                    content.open_gl && core.capabilities.depth_clip_control,
                ),
                ..Raster::default()
            },
            shows_vertex_order: pipeline.graphics.reads_flat_input
                || pipeline.graphics.reads_barycentric_coord,
            reads_position_depth: content.reads_position_depth,
            notes,
            digest: match mesh {
                Some(_) => pipeline.content_digest().into(),
                None => OnceLock::new(),
            },
            allocated_size: (pipeline.stages.iter())
                .map(|stage| size_of_val(&*stage.spirv) as u64)
                .sum(),
            draws,
            early_after: false.into(),
            numbered,
            constexprs,
            imageblock_sample,
            indirect: content.indirect,
            mesh,
            object_memory: None,
            id: crate::pipeline::CONTENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            content: content.made_for,
            form_key: None,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            meeting: Meeting::default(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            passes: Mutex::default(),
        })
    }

    /// Whether the content has both forms and either may be its draws', as a pass's attachments
    /// decide and no state tells: where a pass may start without inputs until a draw reads a colour
    /// in place (`Begun::deferred_inputs`). Elsewhere nearly every pass is of the own inputs form.
    fn takes_either(&self) -> bool {
        let separate = (self.own.pass.as_ref()).is_some_and(|pass| pass.separate);
        separate && self.bare.is_some()
    }

    /// Makes the content's main `VkPipeline`s where they are neither made nor being made
    /// ([`RenderPipelineState::finish_pipeline`]): the primary class's, then the named class's,
    /// each counted as made, both tried where the first fails. Of the own inputs form, on the
    /// calling thread, and of the no inputs form too where the content's draws take either
    /// ([`takes_either`](Self::takes_either)) or the cache directory says that one once made a main
    /// one of it ([`Caches::other_form`](cache::Caches::other_form)), on one helper thread that
    /// lives only for this call: the two share nothing but the device's pipeline cache, which
    /// creating threads share, so the call takes as long as the longer of them. Err: the first
    /// make's error, the own inputs form's before the other's, the call counted as failed.
    fn finish(&self) -> Result<(), Error> {
        // The state a draw goes through holds the lengths its encoder set, which none has yet.
        if self.object_memory.is_some() {
            return Ok(());
        }
        let makes = |inputs: bool| {
            let cells = &self.of_form(inputs).plain.cells;
            let primary = (
                self.class(vk::PrimitiveTopology::TRIANGLE_LIST),
                &cells.primary,
            );
            let named = self.named.map(|list| (list, &cells.named));
            let mut failed = None;
            for (class, main) in std::iter::once(primary).chain(named) {
                let make = || self.formed(|| self.make_twinned(class, self.usual, inputs));
                match main.make_ahead(make) {
                    Ok(Some(nanos)) => self.core.counters.finished(nanos),
                    Ok(None) => {}
                    Err(error) => failed = failed.or(Some(error)),
                }
            }
            failed.map_or(Ok(()), Err)
        };
        let drawn = |key: &Hash256| self.core.caches.other_form(key);
        let made = match self.takes_either() || self.form_key.as_ref().is_some_and(drawn) {
            true => std::thread::scope(|scope| {
                let helper = std::thread::Builder::new()
                    .name("m2v-form".into())
                    .stack_size(crate::device::COMPILE_STACK)
                    .spawn_scoped(scope, || makes(false));
                let made = makes(true);
                let other = match helper {
                    Ok(helper) => {
                        (helper.join()).unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    }
                    // No helper started: the calling thread makes the other form after its own.
                    Err(_) => makes(false),
                };
                made.and(other)
            }),
            false => makes(true),
        };
        if made.is_err() {
            self.core.counters.count(Metric::FailedFinishes);
        }
        made
    }

    /// The list topology of `topology`'s class, which its `VkPipeline` is made with: a
    /// post-tessellation vertex function's content draws the patch class alone.
    fn class(&self, topology: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
        use vk::PrimitiveTopology as T;
        match (self.draws.patches, topology) {
            (true, _) => T::PATCH_LIST,
            (false, T::LINE_LIST | T::LINE_STRIP) => T::LINE_LIST,
            (false, T::POINT_LIST) => T::POINT_LIST,
            (false, _) => T::TRIANGLE_LIST,
        }
    }

    /// The list topology of the primitives a draw of `class` rasterizes: a mesh function's own.
    fn drawn(&self, class: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
        self.mesh.map_or(class, |mesh| mesh.drawn())
    }

    /// What a draw of `class` under the encoder's `mode` draws of its primitives: `mode` for
    /// triangles and patches, a mesh function's among them, and `Fill` for lines and points, which
    /// have none. `Vertices` draws one pixel at each, Metal's size. A vertex function of the
    /// triangle class stores that size (`SpecKey::PolygonPoints`, [`stage_module`]); the module of
    /// a mesh function or of a post-tessellation one stores none, which is 1 under `maintenance5`'s
    /// feature alone, so on a device without it those fill, as on one without `POINT`.
    fn polygon(&self, class: vk::PrimitiveTopology, mode: Polygon) -> Polygon {
        use vk::PrimitiveTopology as T;
        let sizes = || {
            let features = &self.core.capabilities.features;
            self.mesh.is_none() && class == T::TRIANGLE_LIST
                || features.maintenance5.maintenance5 == vk::TRUE
        };
        match self.drawn(class) {
            T::TRIANGLE_LIST | T::PATCH_LIST if mode != Polygon::Vertices || sizes() => mode,
            _ => Polygon::Fill,
        }
    }

    /// Whether the content's `VkPipeline` for draws of `topology` under `raster` takes the line
    /// width as dynamic state (`VK_DYNAMIC_STATE_LINE_WIDTH`), which its draws then record: on a
    /// device with `wideLines` (`floor::Capabilities::wide_lines`), one that rasterizes and draws
    /// lines, of the line class, of a mesh function that emits them, or of the edges of triangles
    /// or patches in fill mode `Lines`. Each is known as the pipeline is made: the class and the
    /// fill mode are part of what it is made for.
    pub(crate) fn takes_line_width(&self, topology: vk::PrimitiveTopology, raster: Raster) -> bool {
        self.core.capabilities.wide_lines
            && !self.fixed.discard
            && self.draws_lines(topology, raster)
    }

    /// Whether the content's `VkPipeline` for draws of `topology` under `raster` draws lines: of
    /// the line class, of a mesh function that emits them, or of the edges of triangles or patches
    /// in fill mode `Lines`.
    fn draws_lines(&self, topology: vk::PrimitiveTopology, raster: Raster) -> bool {
        use vk::PrimitiveTopology as T;
        let drawn = self.drawn(self.class(topology));
        drawn == T::LINE_LIST || raster.polygon == Polygon::Edges && drawn != T::POINT_LIST
    }

    /// Whether a draw of the content reaches one of `viewports`, bit `i` viewport `i`: the first, or
    /// any where the vertex function selects one.
    pub(crate) fn reaches(&self, viewports: u16) -> bool {
        match self.draws.selects_viewport {
            true => viewports != 0,
            false => viewports & 1 != 0,
        }
    }

    /// Whether the fragment function may read `[[position]]`'s z or w (`reads_position_depth`),
    /// where a viewport's depth range past `[0, 1]` shows
    /// ([`RenderCommandEncoder::set_viewport`](crate::RenderCommandEncoder::set_viewport)).
    pub(crate) fn reads_position_depth(&self) -> bool {
        self.reads_position_depth
    }

    /// Whether a draw of points rasterizes them (`rasterizes_points`): else the encoder draws them
    /// behind an empty scissor, its vertex function run.
    pub(crate) fn rasterizes_points(&self) -> bool {
        self.rasterizes_points
    }

    /// Whether the content's `VkPipeline`s discard every primitive (Metal's rasterization
    /// disabled): a dynamic state each bind sets.
    pub(crate) fn discards(&self) -> bool {
        self.fixed.discard
    }

    /// An ordered blend or an alpha plane needs the pass's input attachments.
    pub(crate) fn needs_inputs(&self) -> bool {
        self.own.pass.is_some() && self.bare.is_none()
    }

    /// Whether a draw of the content blends a colour it writes.
    pub(crate) fn blends(&self) -> bool {
        self.fixed.blended
    }

    /// Bit `c` for each Metal colour `c` a draw of the content writes (`Fixed::written`).
    pub(crate) fn written_colors(&self) -> u8 {
        self.fixed.written
    }

    /// The `VkPipeline` of the content for draws of `topology`'s class, a point, line or triangle
    /// one, or for a post-tessellation vertex function's content the patch one, which the encoder
    /// draws alone with it, under `raster`, whose fill mode a line or point class does not take:
    /// one not made yet is made by its first draw, which waits for it, and a draw that meets
    /// another thread's make of it in flight waits for that make, each a first-use wait
    /// ([`Metrics::first_use_waits`](crate::Metrics::first_use_waits)), counted as a main
    /// pipeline's before its `finish_pipeline` made it, as the line or point class's at the
    /// default raster state, and as a raster state's otherwise. A draw making one waits for no
    /// make of another. On a device without the feedback loop, of the own inputs form where
    /// `inputs`, else of the no inputs form (`crate::render_pass`): a draw makes the one it takes
    /// alone.
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::SamplePositions`](crate::DrawKind::SamplePositions)
    /// where `raster` sets sample positions and the fragment module interpolates at a sample by its
    /// number (a mesh state's, or a function the consumer compiled),
    /// or [`DrawKind::FetchedAttachment`](crate::DrawKind::FetchedAttachment) where an ordered
    /// blend or an alpha plane needs an input attachment and the pass provides none.
    /// [`Error::Vulkan`] where the pipeline cannot be made.
    pub(crate) fn pipeline(
        &self,
        topology: vk::PrimitiveTopology,
        raster: Raster,
        words: bool,
        inputs: bool,
    ) -> Result<vk::Pipeline, Error> {
        use vk::PrimitiveTopology as T;
        if raster.positions && self.interpolates_at_sample {
            return Err(Error::Unsupported(Gap::Draw {
                kind: crate::DrawKind::SamplePositions,
            }));
        }
        let class = self.class(topology);
        // The default state, which nearly every draw has, is every class's own.
        let raster = match raster == Raster::default() {
            true => raster,
            false => Raster {
                clip: raster.clip,
                polygon: self.polygon(class, raster.polygon),
                positions: raster.positions,
                last: raster.last && self.shows_vertex_order && self.drawn(class) != T::POINT_LIST,
            },
        };
        // A pass with no input attachments cannot run a shader reading the alpha plane
        // through one. Both direct and indirect draws select their pipeline here.
        if !inputs && self.needs_inputs() {
            return Err(Error::Unsupported(Gap::Draw {
                kind: crate::DrawKind::FetchedAttachment,
            }));
        }
        let inputs = inputs || self.bare.is_none();
        let sets = self.of_form(inputs);
        let plain = self.found(&sets.plain.cells, (class, raster), || {
            self.make_drawn(class, raster, inputs)
        })?;
        match &sets.words {
            Some(twin) if words => self.found(&twin.cells, (class, raster), || {
                self.make_twin(class, raster, inputs)
            }),
            _ => Ok(plain),
        }
    }

    /// The `VkPipeline` nearly every draw takes, and what [`pipeline`](Self::pipeline) answers of
    /// it: the main one's of the plain modules, of triangles or patches at the raster state it is
    /// made for, already made. It takes no line width
    /// ([`takes_line_width`](Self::takes_line_width)). None for a draw that takes another or is to
    /// make it, and for a mesh function's.
    #[inline]
    pub(crate) fn main_made(
        &self,
        (topology, words, inputs): (vk::PrimitiveTopology, bool, bool),
        raster: Raster,
    ) -> Option<vk::Pipeline> {
        use vk::PrimitiveTopology as T;
        let lines = matches!(topology, T::POINT_LIST | T::LINE_LIST | T::LINE_STRIP);
        let usual = raster.word() == self.usual.word() && self.mesh.is_none();
        if words || !usual || lines && !self.draws.patches || !inputs && self.needs_inputs() {
            return None;
        }
        self.of_form(inputs).plain.cells.primary.get()
    }

    /// Whether its main pipeline is made, of either form, or none is made ahead of a draw
    /// ([`finish`](Self::finish)).
    fn is_finished(&self) -> bool {
        let mut forms = std::iter::once(&self.own).chain(&self.bare);
        self.object_memory.is_some() || forms.any(|form| form.plain.cells.primary.get().is_some())
    }

    /// The content's sets of the own inputs form where `inputs` or where it has no other, else of
    /// the no inputs form.
    fn of_form(&self, inputs: bool) -> &FormSets {
        match &self.bare {
            Some(bare) if !inputs => bare,
            _ => &self.own,
        }
    }

    /// The stage modules of the own inputs form where `inputs`, else of the no inputs form, and of
    /// the words twin where `words`.
    fn stages_of(&self, inputs: bool, words: bool) -> &[Module] {
        &self.of_form(inputs).set(words).modules.each
    }

    /// Whether a draw with `tables` bound runs the words twin, and why: where a stage declares
    /// `SpecKey::TexelBufferWords`, a texture buffer held as words bound at a texture buffer slot
    /// a function declares, or, where one reaches a texture buffer through a handle, a live texture
    /// buffer held as words in `program`, the draw's queue's, or a heap the encoder
    /// declared (`heaps`), in whose memory one may be made before the draw runs, as for a dispatch
    /// (`Kernel::binds_words`). `held` answers whether a function's slot holds such a texture.
    pub(crate) fn binds_words(
        &self,
        program: &Program,
        heaps: bool,
        held: impl Fn(usize, u32) -> bool,
    ) -> WordsRun {
        if self.own.words.is_none() {
            return WordsRun::Plain;
        }
        let bound = (self.draws.texel_buffers.iter()).any(|&(table, slot)| held(table, slot));
        WordsRun::of(program, bound, self.word_handles, heaps)
    }

    /// Whether a draw through handles still runs this content, of the kinds `held`, and its plain
    /// `VkPipeline`: what lives now in `program`, the draw's queue's, and a heap declared
    /// (`heaps`) ask nothing else, with `border` as the encoder last found it ([`Handles::borders`]).
    pub(crate) fn stands(
        &self,
        program: &Program,
        (held, border): (Kinds, bool),
        heaps: bool,
    ) -> bool {
        let through = self.draws.through_handles().at_border(border);
        let words = self.word_handles && self.own.words.is_some();
        Kinds::reached(program, through, false).reads_under(held, false)
            && WordsRun::of(program, false, words, heaps) == WordsRun::Plain
    }

    /// The `VkPipeline` of `cells` for `class` under `raster`, made by `make` where it is not, by
    /// [`Main::pipeline`]: a main one's cell, or another's ([`Cells::later`]), made by the first
    /// draw that takes it, a first-use wait, as [`RenderCompiled::pipeline`] counts them.
    fn found(
        &self,
        cells: &Cells,
        (class, raster): (vk::PrimitiveTopology, Raster),
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<vk::Pipeline, Error> {
        use vk::PrimitiveTopology as T;
        let polygons = matches!(class, T::TRIANGLE_LIST | T::PATCH_LIST);
        let counters = (&self.core.counters, &self.origin);
        let usual = raster.word() == self.usual.word();
        if polygons && usual {
            return (cells.primary).pipeline(counters, FirstUse::Unfinished, make);
        }
        if self.named == Some(class) && usual {
            return (cells.named).pipeline(counters, FirstUse::Unfinished, make);
        }
        let site = match (class, usual) {
            (T::LINE_LIST, true) => FirstUse::Lines,
            (T::POINT_LIST, true) => FirstUse::Points,
            _ => FirstUse::Raster,
        };
        cells
            .later_cell(class, raster)
            .pipeline(counters, site, make)
    }

    /// A draw's make of the plain `VkPipeline` it takes ([`make_twinned`](Self::make_twinned)).
    /// Where it is a main one of the no inputs form, which [`finish`](Self::finish) did not make,
    /// the cache directory keeps that a draw made it, and `finish` makes it from the next device
    /// on.
    fn make_drawn(
        &self,
        class: vk::PrimitiveTopology,
        raster: Raster,
        inputs: bool,
    ) -> Result<vk::Pipeline, Error> {
        use vk::PrimitiveTopology as T;
        let made = self.make_twinned(class, raster, inputs)?;
        let main = matches!(class, T::TRIANGLE_LIST | T::PATCH_LIST) || self.named == Some(class);
        if let Some(key) = &self.form_key {
            if main && raster.word() == self.usual.word() && !inputs {
                cache::keep_other_form(&self.core, key);
            }
        }
        Ok(made)
    }

    /// For the device tests: [`pipeline`](Self::pipeline) for a draw of `topology` at the default
    /// raster state that binds no texture buffer held as words, in a pass of the own inputs form
    /// where `inputs`, else of the no inputs form, which runs `during` in its make, where it makes
    /// one, before the driver's create.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn pipeline_during(
        &self,
        topology: vk::PrimitiveTopology,
        inputs: bool,
        during: impl FnOnce(),
    ) -> Result<vk::Pipeline, Error> {
        let (class, raster) = (self.class(topology), Raster::default());
        self.found(&self.of_form(inputs).plain.cells, (class, raster), || {
            during();
            self.make_drawn(class, raster, inputs)
        })
    }

    /// The plain `VkPipeline` of `class` under `raster`, and, where the content has a words twin,
    /// the twin's of the same class and raster state in the same make, kept in its cells: a draw
    /// that binds a texture buffer held as words then makes nothing its plain pipeline's draw
    /// would not. The twin's make is counted
    /// ([`Metrics::word_pipelines_created`](crate::Metrics::word_pipelines_created)); where it
    /// fails, the plain one is given back and the error answered.
    fn make_twinned(
        &self,
        class: vk::PrimitiveTopology,
        raster: Raster,
        inputs: bool,
    ) -> Result<vk::Pipeline, Error> {
        let plain = self.make(false, class, raster, inputs)?;
        let Some(twin) = &self.of_form(inputs).words else {
            return Ok(plain);
        };
        let make = || self.make_twin(class, raster, inputs);
        match self.ahead(&twin.cells, (class, raster), make) {
            Ok(()) => Ok(plain),
            Err(error) => {
                (self.core.reaper).give(Job::Free(Free::Pipeline(plain)));
                Err(error)
            }
        }
    }

    /// `make`, one form's make of a [`finish`](Self::finish), for the device tests met by the other
    /// form's where the content's `Meeting` is held.
    fn formed<T>(&self, make: impl FnOnce() -> T) -> T {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meeting.arrive();
        let made = make();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meeting.leave();
        made
    }

    /// Makes the `VkPipeline` of `cells` for `class` under `raster` with `make` where it is
    /// neither made nor being made ([`Main::make_ahead`]): a main one's cell, or another's
    /// ([`Cells::later`]).
    fn ahead(
        &self,
        cells: &Cells,
        (class, raster): (vk::PrimitiveTopology, Raster),
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<(), Error> {
        match (class, raster.word() == self.usual.word()) {
            (vk::PrimitiveTopology::TRIANGLE_LIST | vk::PrimitiveTopology::PATCH_LIST, true) => {
                cells.primary.make_ahead(make).map(drop)
            }
            (class, true) if self.named == Some(class) => cells.named.make_ahead(make).map(drop),
            _ => cells.later_cell(class, raster).make_ahead(make).map(drop),
        }
    }

    /// Whether the content's `VkPipeline`s render into `pass`'s attachments: its colour formats are
    /// the pass's colour attachments', by index, an absent one where the pass has none, and its
    /// second planes' the pass's (`Pass::planes`), its depth and stencil formats the pass's depth
    /// and stencil attachments', or none without one, and its raster sample count the
    /// attachments'. Its colours and second planes are one slice of the pass's
    /// (`Pass::formats`), compared whole, as each set of a state asks.
    pub(crate) fn renders_into(&self, pass: &Pass) -> bool {
        let fixed = &self.fixed;
        let format = |t: Option<&crate::pass::Target>| {
            t.map_or(vk::Format::UNDEFINED, |t| t.attachment.format)
        };
        let formats = pass.formats.as_slice();
        let stand = || {
            fixed.values.is_some()
                && fixed.colors.len() == formats.len()
                && (formats.iter().enumerate()).all(|(at, &format)| fixed.stands(at, format))
        };
        fixed.imageless == 0
            && (fixed.colors.as_slice() == formats || stand())
            && fixed.depth == format(pass.depth.as_ref())
            && fixed.stencil == format(pass.stencil.as_ref())
            && fixed.samples == pass.samples
    }

    /// The colours of the content `pass` has no attachment for, one bit an index, where the
    /// content renders into the pass but for them and each lies past the pass's last colour
    /// attachment: its colour formats up to the pass's last colour attachment are the pass's, its
    /// depth and stencil formats and its raster sample count too, and it names a colour past
    /// them. `None` otherwise, a colour it names before the pass's last colour attachment that the
    /// pass leaves unset among them: there plain Metal writes the next colour's value into the
    /// attachment after the unset one (`pass-pipeline-color-unattached-between`, an Apple M3 Max
    /// under macOS 27.0.1), a draw [`DrawKind::AttachmentFormats`] refuses.
    ///
    /// [`DrawKind::AttachmentFormats`]: crate::DrawKind::AttachmentFormats
    pub(crate) fn lacked_past(&self, pass: &Pass) -> Option<u8> {
        let fixed = &self.fixed;
        let format = |t: Option<&crate::pass::Target>| {
            t.map_or(vk::Format::UNDEFINED, |t| t.attachment.format)
        };
        // Its second planes lie past its colours, as the pass's do: the content of the lacked
        // colours unset places its own (`RenderPipelineState::for_pass`), which `renders_into`
        // checks.
        let colors = &fixed.colors[..fixed.colors.len() - fixed.planes];
        let (within, past) = colors.split_at_checked(pass.colors.len())?;
        let imageless = u32::from(fixed.imageless) & ((1 << within.len()) - 1);
        let renders = imageless == 0
            && (pass.colors.iter().enumerate()).all(|(at, t)| fixed.stands(at, format(t.as_ref())))
            && fixed.depth == format(pass.depth.as_ref())
            && fixed.stencil == format(pass.stencil.as_ref())
            && fixed.samples == pass.samples;
        let lacked = (past.iter().enumerate())
            .filter(|(_, &f)| f != vk::Format::UNDEFINED)
            .fold(0u8, |bits, (at, _)| bits | 1 << (pass.colors.len() + at));
        (renders && lacked != 0).then_some(lacked)
    }

    /// The colours the content's fragment function fetches (`[[color(n)]]`) whose attachment in
    /// `pass` is a 2D array texture, a multisampled one included, or a cube of which the pass renders
    /// more than one face, and those whose attachment is of a 3D texture: those its content for the
    /// pass fetches through elements holding 2D array and 3D views
    /// ([`RenderPipelineState::for_pass`]). None is one that is read `in_place`: an input
    /// attachment and a tile image are read at the fragment's own layer as they are.
    pub(crate) fn layered_fetches(
        &self,
        pass: &Pass,
        in_place: impl Fn(u32, &crate::pass::Target) -> bool,
    ) -> Layered {
        let mut layered = Layered::NONE;
        // A colour the function blends over its input alone is in the second list alone.
        for &color in self.draws.fetched.iter().chain(&self.draws.in_place_colors) {
            let Some(target) = (pass.colors.get(color as usize)).and_then(Option::as_ref) else {
                continue;
            };
            let (arrayed, volume) = (
                target.texture.fetched_arrayed(target.attachment.layers),
                target.attachment.volume,
            );
            if (arrayed || volume) && !in_place(color, target) {
                layered.arrays |= u8::from(arrayed) << color;
                layered.volumes |= u8::from(volume) << color;
            }
        }
        layered
    }

    /// The colours of [`Draws::fetched`] the fragment function reads through an element holding a
    /// 2D array view, at the fragment's own layer, or a 3D one, past the pass's first plane: a
    /// content's for a pass whose fetched attachments are such textures
    /// ([`RenderPipelineState::for_pass`]), none for every other content.
    pub(crate) fn layered(&self) -> Layered {
        self.content.layered
    }

    /// The words twin's `VkPipeline` of `class` under `raster`, counted live and made
    /// ([`Metrics::word_pipelines_created`](crate::Metrics::word_pipelines_created)).
    fn make_twin(
        &self,
        class: vk::PrimitiveTopology,
        raster: Raster,
        inputs: bool,
    ) -> Result<vk::Pipeline, Error> {
        let began = host_time();
        let made = self.make(true, class, raster, inputs)?;
        self.core
            .counters
            .word_pipeline(host_time().saturating_sub(began));
        self.core.counters.rise(Gauge::WordPipelines);
        Ok(made)
    }

    /// A `VkPipeline` of the content's plain or words twin's modules (`words`) of the own inputs
    /// form where `inputs`, else of the no inputs form ([`stages_of`](Self::stages_of)), for
    /// draws of the class of `topology`, a list topology, under `raster`. On a device with
    /// graphics pipeline libraries (`floor::Capabilities::pipeline_libraries`) it is a link of the content's
    /// front and back libraries of what it takes ([`Part`]), with no link-time optimization,
    /// counted ([`Metrics::pipelines_linked`](crate::Metrics::pipelines_linked)): each library
    /// is made by the first make that takes it, and waited for where another thread's make of it
    /// is in flight, and one made before the other's make or the link failed is kept for the
    /// next make. So the first draw of another class makes that class's front, which compiles the
    /// vertex stage alone, and a link. Elsewhere it is one whole `VkPipeline`.
    fn make(
        &self,
        words: bool,
        topology: vk::PrimitiveTopology,
        raster: Raster,
        inputs: bool,
    ) -> Result<vk::Pipeline, Error> {
        use vk::GraphicsPipelineLibraryFlagsEXT as L;
        self.clears_ahead();
        let stages = self.stages_of(inputs, words);
        if !self.core.capabilities.pipeline_libraries {
            return self.create(stages, topology, raster, inputs, L::empty());
        }
        let fragment = self.fragment();
        let front = Part::Front {
            words,
            inputs,
            topology,
            raster: Raster {
                positions: raster.positions && !fragment,
                ..raster
            },
        };
        let back = Part::Back {
            words: words && fragment,
            inputs,
            positions: raster.positions,
        };
        let mut libraries = [vk::Pipeline::null(); 2];
        for (library, part) in libraries.iter_mut().zip([front, back]) {
            let mut made = false;
            *library = (self.parts.cell(part)).waited(|| {
                made = true;
                self.library(part)
            })?;
            if !made {
                self.core.counters.library_found(part.counted());
            }
        }
        self.link(&libraries, inputs)
    }

    /// Makes the draws that clear the colours the content blends into, for the passes it draws in
    /// ([`crate::drawn_clears`]).
    fn clears_ahead(&self) {
        let fixed = &self.fixed;
        let plain = fixed.samples == vk::SampleCountFlags::TYPE_1
            && fixed.planes == 0
            && fixed.values.is_none();
        if !fixed.blended || !plain {
            return;
        }
        let others = [fixed.depth, fixed.stencil];
        for (color, blend) in (0..).zip(&fixed.blends) {
            if blend.blend_enable == vk::TRUE && !blend.color_write_mask.is_empty() {
                drawn_clears::make(&self.core, &fixed.colors, others, color);
            }
        }
    }

    /// Whether the content has a fragment function's stage.
    fn fragment(&self) -> bool {
        (self.stages_of(true, false).iter())
            .any(|stage| stage.stage == vk::ShaderStageFlags::FRAGMENT)
    }

    /// The library of `part`, counted made, by its part with its time, and live
    /// ([`Metrics::libraries_made`](crate::Metrics::libraries_made),
    /// [`Metrics::front_libraries_made`](crate::Metrics::front_libraries_made),
    /// [`Metrics::back_libraries_made`](crate::Metrics::back_libraries_made),
    /// [`Gauges::libraries`](crate::Gauges::libraries)).
    fn library(&self, part: Part) -> Result<vk::Pipeline, Error> {
        use vk::GraphicsPipelineLibraryFlagsEXT as L;
        let fragment = self.fragment();
        let (words, inputs, topology, raster, subset) = match part {
            Part::Front {
                words,
                inputs,
                topology,
                raster,
            } => {
                let input = match self.mesh {
                    Some(_) => L::empty(),
                    None => L::VERTEX_INPUT_INTERFACE,
                };
                let shaders = match fragment {
                    true => L::PRE_RASTERIZATION_SHADERS,
                    false => L::PRE_RASTERIZATION_SHADERS | L::FRAGMENT_SHADER,
                };
                (words, inputs, topology, raster, input | shaders)
            }
            Part::Back {
                words,
                inputs,
                positions,
            } => {
                let subset = match fragment {
                    true => L::FRAGMENT_SHADER | L::FRAGMENT_OUTPUT_INTERFACE,
                    false => L::FRAGMENT_OUTPUT_INTERFACE,
                };
                let raster = Raster {
                    positions,
                    ..Raster::default()
                };
                // A back takes no input assembly: the class is any.
                let class = vk::PrimitiveTopology::TRIANGLE_LIST;
                (words, inputs, class, raster, subset)
            }
        };
        let stages = self.stages_of(inputs, words);
        let began = host_time();
        let library = self.create(stages, topology, raster, inputs, subset)?;
        let counters = &self.core.counters;
        counters.library_made(part.counted(), host_time().saturating_sub(began));
        counters.rise(Gauge::Libraries);
        Ok(library)
    }

    /// The `VkPipeline` linked from `libraries`, a front and a back of the form (`inputs`), with
    /// no link-time optimization: a fast link where the device answers
    /// `graphicsPipelineLibraryFastLinking`, which the form requires
    /// (`floor::Capabilities::pipeline_libraries`). On a device without the feedback loop it
    /// names the render pass object and subpass its libraries were made against, the environment
    /// it is used in. A link sets no state subset of its own, so the matching rules of a
    /// pipeline that sets one (`VUID-VkGraphicsPipelineCreateInfo-renderpass-06624`, `-06625`) do
    /// not bind it; named, its create is valid also where
    /// `VUID-VkGraphicsPipelineCreateInfo-renderPass-09652` is read to bind a link with a null
    /// render pass whose libraries' fragment shader reads an input attachment.
    fn link(&self, libraries: &[vk::Pipeline], inputs: bool) -> Result<vk::Pipeline, Error> {
        let core = &self.core;
        let mut linked = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut linked)
            .layout(self.layout(inputs));
        if let (Some(pass), _) = self.form(inputs) {
            info = info.render_pass(pass.handle()).subpass(0);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        lock(&self.passes).push(PipelineCall {
            inputs,
            linked: true,
            stages: 0,
            pass: info.render_pass,
            ordered: self.form(inputs).0.is_some_and(|pass| pass.ordered),
            ordered_blend: false,
            line_width: false,
            last_vertex: false,
            masks: 0,
            writes_off: false,
        });
        let began = host_time();
        // The libraries hold what the driver compiled: a link has nothing of its own to list.
        let pipeline = made_through_cache(core, &self.origin, None, CREATE, |cache, feedback| {
            let info = info.push_next(feedback);
            // SAFETY: the libraries are the content's, live, of one form, its layout and render
            // pass, and together hold every state subset once; the feedback is Vulkan 1.3's.
            unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
        })?;
        core.counters.link(host_time().saturating_sub(began));
        core.counters.count(Metric::PipelinesLinked);
        Ok(pipeline)
    }

    /// The render pass object a `VkPipeline` of the own inputs form (`inputs`) or of the no inputs
    /// form is made against, `None` for dynamic rendering, and whether its layout reads input
    /// attachments.
    fn form(&self, inputs: bool) -> (Option<&Arc<crate::render_pass::Object>>, bool) {
        let own = inputs || self.bare.is_none();
        (self.of_form(inputs).pass.as_ref(), own && self.draws.inputs)
    }

    /// The pipeline layout of a `VkPipeline` of the form (`inputs`).
    fn layout(&self, inputs: bool) -> vk::PipelineLayout {
        let (_, reads_inputs) = self.form(inputs);
        self.core.pipeline_layout((self.draws.planes, reads_inputs))
    }

    /// The key in the device's pipeline cache of what [`create`](Self::create) makes of the same.
    fn key(
        &self,
        stages: &[Module],
        topology: vk::PrimitiveTopology,
        raster: Raster,
        inputs: bool,
        subset: vk::GraphicsPipelineLibraryFlagsEXT,
    ) -> Key {
        use vk::GraphicsPipelineLibraryFlagsEXT as L;
        let Raster {
            clip,
            polygon,
            positions,
            last,
        } = raster;
        let lines = polygon == Polygon::Edges;
        let bits = [clip.clamps(), lines, positions, inputs];
        let bits = (bits.iter()).fold(0, |all, &bit| all << 1 | u64::from(bit));
        let whole = subset.is_empty();
        let front = whole || subset.contains(L::PRE_RASTERIZATION_SHADERS);
        let back = whole || subset.contains(L::FRAGMENT_OUTPUT_INTERFACE);
        // Set for a pipeline that takes the line width alone, so any other keeps the key it has
        // on a device without `wideLines`, for one of the last vertex alone, so one of the
        // first keeps the key it has on a device without that mode, for one of `Points`, for one
        // of a pass in OpenGL mode, and for one that draws its lines by the device's rule, which
        // the states past the rasterizer decide (`lines_by_device_rule`): its front is not that of
        // a state of Bresenham's.
        let line_width = front && self.takes_line_width(topology, raster);
        let device_lines =
            front && lines_by_device_rule(&self.fixed) && self.draws_lines(topology, raster);
        let points = polygon == Polygon::Vertices;
        let bits = bits | u64::from(line_width) << 4 | u64::from(last) << 5;
        let bits = bits | u64::from(points) << 6 | u64::from(clip.open_gl()) << 7;
        let bits = bits | u64::from(device_lines) << 8;
        let mut taken = (stages.iter())
            .filter(|module| takes(subset, module.stage))
            .peekable();
        let stageless = taken.peek().is_none();
        let key = taken.fold(self.fixed.key(front, back), |key, stage| {
            key.with(stage.key)
        });
        key.and(topology.as_raw() as u64)
            .and(u64::from(subset.as_raw()) << 32 | bits)
            .silent(stageless)
    }

    /// A `VkPipeline` of `stages` for draws of the class of `topology`, a list topology, under
    /// `raster`, made through the device's pipeline data, rendering dynamically into the
    /// descriptor's attachment formats, or, on a device without the feedback loop, against the
    /// render pass object of the own inputs form where `inputs`, else of the no inputs form:
    /// whole where `subset` is empty, counted as made, and otherwise the library of `subset`, of
    /// the stages it takes, with every state the content's `VkPipeline`s take, each library
    /// reading its own subset's. A draw sets its own topology within the class as dynamic state.
    /// A patch list takes the translator's control points per patch.
    fn create(
        &self,
        stages: &[Module],
        topology: vk::PrimitiveTopology,
        raster: Raster,
        inputs: bool,
        subset: vk::GraphicsPipelineLibraryFlagsEXT,
    ) -> Result<vk::Pipeline, Error> {
        let core = &self.core;
        let fixed = &self.fixed;
        let key = Some(self.key(stages, topology, raster, inputs, subset));
        // A stage at the subgroup size the translator pins, as a kernel's is: one it pins none for
        // runs at the device's own size.
        let mut subgroups = subgroup_sizes(stages);
        let alpha = alpha_said(fixed.alpha_to_coverage, fixed.alpha_to_one);
        let alpha = (alpha.as_ref()).map(|said| {
            vk::SpecializationInfo::default()
                .map_entries(&ALPHA_SAID)
                .data(said)
        });
        // A library takes the stages of its subset alone.
        let points = topology == vk::PrimitiveTopology::POINT_LIST;
        let stages = stage_infos(stages, &mut subgroups, points, alpha.as_ref());
        let stages: Vec<_> = (stages.into_iter())
            .filter(|info| takes(subset, info.stage))
            .collect();
        let mut divided = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&fixed.divisors);
        let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&fixed.bindings)
            .vertex_attribute_descriptions(&fixed.attributes);
        // The divisor structure has at least one divisor where it is chained.
        if !fixed.divisors.is_empty() {
            vertex_input = vertex_input.push_next(&mut divided);
        }
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let tessellation = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(fixed.patch_control_points);
        // The draw sets its viewports and scissors with their count (`VIEWPORT_WITH_COUNT`).
        let mut viewport = vk::PipelineViewportStateCreateInfo::default();
        let mut depth_clip =
            vk::PipelineViewportDepthClipControlCreateInfoEXT::default().negative_one_to_one(true);
        if raster.clip.open_gl() {
            viewport = viewport.push_next(&mut depth_clip);
        }
        // `Clamp` keeps what lies past the near and far planes and clamps its depth to the
        // viewport's range, as Vulkan's depth clamp does (`depthClamp`, Floor); `Lines` draws each
        // triangle's edges as lines and `Points` its vertices as points (`fillModeNonSolid`, which
        // the encoder asks of the device before it sets the mode).
        // A content that folds the depth range clips by its clip distances, and clamps its depth
        // to the viewport's `[0, 1]` (`Fixed::fold`), under the `Clip` mode alone (the encoder).
        let mut rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(raster.clip.clamps() || fixed.fold)
            .polygon_mode(raster.polygon.mode())
            .rasterizer_discard_enable(fixed.discard)
            .line_width(1.0);
        // Lines, of the line class or a mesh function that emits them, or a triangle's edges under
        // `Lines`, draw by Bresenham's rule, Metal's at one sample a pixel (`bresenhamLines`,
        // Floor), except at more, whose samples Metal covers one by one, and under alpha to
        // coverage or alpha to one, which Vulkan's Bresenham mode does not take
        // (`VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766`; the runtime enables no
        // sample shading, the third it names): such a state draws its lines by the device's default
        // rule (`lines_by_device_rule`). Either way a draw of lines records
        // `RenderCommandEncoder::LINE_NOTE`.
        let mut line = vk::PipelineRasterizationLineStateCreateInfoEXT::default()
            .line_rasterization_mode(vk::LineRasterizationModeEXT::BRESENHAM);
        let drawn = self.drawn(topology);
        let edges = raster.polygon == Polygon::Edges;
        let draws_lines = edges || drawn == vk::PrimitiveTopology::LINE_LIST;
        if draws_lines && !lines_by_device_rule(fixed) {
            rasterization = rasterization.push_next(&mut line);
        }
        let mut provoking = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
            .provoking_vertex_mode(vk::ProvokingVertexModeEXT::LAST_VERTEX);
        if raster.last {
            rasterization = rasterization.push_next(&mut provoking);
        }
        // The private sample mask, which the translator states (`GraphicsState::sample_mask`)
        // where Vulkan's mask keeps the samples Metal's keeps. Its one word is the first 32
        // samples'; Vulkan's
        // `pSampleMask` "has a length equal to ⌈rasterizationSamples / 32⌉ words", and a second
        // keeps every sample past them.
        let words = fixed.sample_mask.map(|mask| [mask, u32::MAX]);
        let count = fixed.samples.as_raw().div_ceil(32) as usize;
        let mut multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(fixed.samples)
            .alpha_to_coverage_enable(fixed.alpha_to_coverage)
            .alpha_to_one_enable(fixed.alpha_to_one);
        if let Some(words) = &words {
            multisample = multisample.sample_mask(&words[..count.min(words.len())]);
        }
        // A pass's own positions: the locations are dynamic state, so the ones given here, each
        // sample at the pixel's centre, are ignored, and the structure is valid all the same (the
        // pass's count is one of the device's `sampleLocationSampleCounts`, `crate::positions`).
        let centre = vk::SampleLocationEXT { x: 0.5, y: 0.5 };
        let centres = vec![centre; fixed.samples.as_raw() as usize];
        let mut locations = vk::PipelineSampleLocationsStateCreateInfoEXT::default()
            .sample_locations_enable(true)
            .sample_locations_info(
                vk::SampleLocationsInfoEXT::default()
                    .sample_locations_per_pixel(fixed.samples)
                    .sample_location_grid_size(vk::Extent2D {
                        width: 1,
                        height: 1,
                    })
                    .sample_locations(&centres),
            );
        if raster.positions {
            multisample = multisample.push_next(&mut locations);
        }
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&fixed.blends);
        if let Some(op) = fixed.logic_op {
            blend = blend.logic_op_enable(true).logic_op(op);
        }
        let mut writes =
            vk::PipelineColorWriteCreateInfoEXT::default().color_write_enables(&fixed.writes);
        if !fixed.writes.is_empty() {
            blend = blend.push_next(&mut writes);
        }
        // A state without rasterization takes its discard as dynamic state, which the encoder sets
        // at each bind: a static discard would leave the fragment shader and output state out of
        // the pipeline, its attachment formats and the dynamic depth, stencil and blend state above
        // with them, which every draw records and its pass renders into.
        // A mesh pipeline has no primitive topology or restart to set: its mesh stage states its
        // primitives (`VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065` and `-07066`).
        let mesh = self.mesh.is_some();
        let assembled = |state: &vk::DynamicState| {
            !(mesh
                && matches!(
                    *state,
                    vk::DynamicState::PRIMITIVE_TOPOLOGY
                        | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                ))
        };
        // A pipeline that draws lines takes their width as dynamic state where device creation
        // enabled `wideLines`; the state is the pre-rasterization stages', so a back library names
        // none. Any other pipeline's create info is what it is on a device without the feature.
        let front = subset.is_empty()
            || subset.contains(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let line_width = front && self.takes_line_width(topology, raster);
        // Where device creation enabled the attachment feedback loop, its enable: each draw sets
        // the colour aspect where it reads an attachment through the loop, none elsewhere
        // (`crate::render_encoder`), so a pipeline takes no create flag of the loop's.
        let states: Vec<vk::DynamicState> = (DYNAMIC.iter().copied().filter(assembled))
            .chain(
                fixed
                    .discard
                    .then_some(vk::DynamicState::RASTERIZER_DISCARD_ENABLE),
            )
            .chain(
                core.capabilities
                    .feedback_loop
                    .then_some(vk::DynamicState::ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT),
            )
            .chain(
                raster
                    .positions
                    .then_some(vk::DynamicState::SAMPLE_LOCATIONS_EXT),
            )
            .chain(
                (self.draws)
                    .strides
                    .then_some(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE),
            )
            .chain(line_width.then_some(vk::DynamicState::LINE_WIDTH))
            .collect();
        let dynamic_states = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let colors = fixed.rendered();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&colors)
            .depth_attachment_format(fixed.depth)
            .stencil_attachment_format(fixed.stencil);
        let mut info = vk::GraphicsPipelineCreateInfo::default();
        // Against the render pass object of its formats where the device renders through them, else
        // for dynamic rendering of its formats.
        let (pass, reads_inputs) = self.form(inputs);
        info = match pass {
            Some(pass) => {
                // A pipeline that reads input attachments, in a subpass that orders their reads
                // within a draw (`render_pass::Object::ordered`), takes the blend flag that orders
                // its reads after the colour writes of every earlier fragment at its pixel, its own
                // draw's included. Any other takes none, in an ordered subpass too: the flag needs
                // the subpass's flag (`VUID-VkGraphicsPipelineCreateInfo-renderPass-09527`), the
                // feature
                // (`VUID-VkPipelineColorBlendStateCreateInfo-rasterizationOrderColorAttachmentAccess-06465`)
                // and a render pass object (`VUID-VkGraphicsPipelineCreateInfo-flags-06482`), but
                // the subpass's flag needs no pipeline's (the subpass "supports pipelines created
                // with" it); and the second scope of the flag's dependency is the input attachment
                // reads of its own pipeline's fragments, so a pipeline that reads none gains
                // nothing by it.
                if pass.ordered && reads_inputs {
                    blend = blend.flags(
                        vk::PipelineColorBlendStateCreateFlags::RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXT,
                    );
                }
                info.render_pass(pass.handle()).subpass(0)
            }
            None => info.push_next(&mut rendering),
        };
        let mut info = info
            .stages(&stages)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic_states)
            .layout(self.layout(inputs));
        // A mesh pipeline takes neither: Vulkan ignores both for one with a mesh stage.
        if !mesh {
            info = (info.vertex_input_state(&vertex_input)).input_assembly_state(&input_assembly);
        }
        if topology == vk::PrimitiveTopology::PATCH_LIST {
            info = info.tessellation_state(&tessellation);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        lock(&self.passes).push(PipelineCall {
            inputs,
            linked: false,
            stages: (stages.iter()).fold(0, |all, info| all | info.stage.as_raw()),
            pass: info.render_pass,
            ordered: pass.is_some_and(|pass| pass.ordered),
            ordered_blend: (blend.flags).contains(
                vk::PipelineColorBlendStateCreateFlags::RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXT,
            ),
            line_width: states.contains(&vk::DynamicState::LINE_WIDTH),
            last_vertex: raster.last,
            masks: (fixed.blends.iter().rev())
                .fold(0, |all, blend| all << 4 | blend.color_write_mask.as_raw()),
            writes_off: fixed.writes.contains(&vk::FALSE),
        });
        if subset.is_empty() {
            return made_through_cache(core, &self.origin, key, CREATE, |cache, feedback| {
                let info = info.push_next(feedback);
                // SAFETY: the modules, the layout and the cache are the device's; each module
                // holds its constants fixed; the formats are the attachments' the translator maps
                // for the device, for the features device creation enabled; the feedback is
                // Vulkan 1.3's.
                unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
            });
        }
        let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(subset);
        let info = (info.flags(vk::PipelineCreateFlags::LIBRARY_KHR)).push_next(&mut library);
        let of = (&self.origin, PipelinePart::Library);
        created_through_cache(core, of, key, CREATE, |cache, feedback| {
            let info = info.push_next(feedback);
            // SAFETY: as for a whole pipeline; device creation enabled graphics pipeline
            // libraries (`floor::Capabilities::pipeline_libraries`), whose subset this is.
            unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
        })
    }
}

/// The module of `stage`, its specialization constants fixed at the content's values: the
/// descriptor's raster `samples`, `SpecKey::TexelBufferWords` true for the words twin
/// (`words`), and a mesh state's object and mesh workgroups (`mesh`): each that many threads in
/// one row (`ObjectLocalSize` and `ObjectFlatLocalSize`, `LocalSize` and `FlatLocalSize`), the
/// object function's grid read from its region (`ObjectMultiRegion` 1) and the mesh function's
/// from the grid its task stage launches (`MultiRegion` 0), so the driver is handed no
/// specialization, as a kernel's module is. A stage that declares `SpecKey::PointClass` or
/// `SpecKey::PolygonPoints` has a second module for draws of points ([`Module::points`]), the first
/// true and the second false; the module of every other draw takes the opposite of each, so a
/// triangle's vertices drawn as points are one pixel wide.
///
/// Err: [`RenderPipelineKind::Specialization`] for a constant a draw does not set, a
/// threadgroup memory length of a mesh function among them; the translator's error of the specialization; [`Error::Vulkan`] where the module's create fails.
fn stage_module(
    core: &Core,
    stage: &metal2vulkan::pipeline::StageModule,
    (samples, mesh, object_lengths): Specialized<'_>,
    words: bool,
) -> Result<Module, Error> {
    let [object, threads] = mesh.map_or([0; 2], |mesh| mesh.workgroups);
    let mut values = Vec::new();
    let mut points = Vec::new();
    for constant in &stage.specialization.constants {
        let value: u32 = match (constant.key, constant.size) {
            (SpecKey::SampleCount, 4) => samples,
            (SpecKey::AmplificationCount, 4) => 1,
            (SpecKey::TexelBufferWords { .. }, 4) => u32::from(words),
            (key @ (SpecKey::PointClass | SpecKey::PolygonPoints), 4) => {
                points.push(values.len());
                u32::from(key == SpecKey::PolygonPoints)
            }
            (SpecKey::ObjectLocalSize(Axis::X) | SpecKey::ObjectFlatLocalSize, 4) if object > 0 => {
                object
            }
            (SpecKey::ObjectLocalSize(_), 4) if object > 0 => 1,
            (SpecKey::ObjectMultiRegion, 4) if object > 0 => 1,
            (SpecKey::LocalSize(Axis::X) | SpecKey::FlatLocalSize, 4) if threads > 0 => threads,
            (SpecKey::LocalSize(_), 4) if threads > 0 => 1,
            (SpecKey::MultiRegion, 4) if threads > 0 => 0,
            // An object function's threadgroup memory argument. Metal has no call that sets a mesh
            // function's.
            (SpecKey::TgLength(index), 4) if object > 0 && threads_of_objects(stage) => {
                threadgroup_length(object_lengths, index)
            }
            _ => {
                return Err(Error::Unsupported(Gap::RenderPipeline {
                    kind: RenderPipelineKind::Specialization,
                }));
            }
        };
        values.push((constant.id, u64::from(value)));
    }
    let flags = vk::PipelineShaderStageCreateFlags::from_raw(stage.stage_flags.as_raw());
    let kind = vk::ShaderStageFlags::from_raw(stage.stage.as_raw());
    let mut key = None;
    let mut make = |values: &[(u32, u64)]| {
        let words = specialize(&stage.spirv, values).map_err(Error::translation)?;
        let by_pixel = kind == vk::ShaderStageFlags::FRAGMENT
            && core.has_bug(DriverBug::UnblendedBetweenBlends);
        let words = if by_pixel { each_pixel(words) } else { words };
        // The module for draws of points differs from the other in those constants alone, and a
        // pipeline's key holds the draws' class.
        key.get_or_insert_with(|| Key::of(&words));
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the words are the translator's SPIR-V with its constants fixed, valid where the
        // translator's are, for the features device creation enabled.
        unsafe { core.device.create_shader_module(&info, None) }
            .map_err(Error::vulkan("vkCreateShaderModule"))
    };
    let module = make(&values)?;
    let states = u64::from(flags.as_raw()) << 32;
    let states = states | u64::from(stage.required_subgroup_size.unwrap_or(0));
    let mut made = Module {
        module,
        key: Key::of(&[]),
        points: None,
        entry: stage.entry_point,
        stage: kind,
        flags,
        subgroup_size: stage.required_subgroup_size,
    };
    if !points.is_empty() {
        for at in points {
            if let Some((_, value)) = values.get_mut(at) {
                *value = 1 - *value;
            }
        }
        match make(&values) {
            Ok(module) => made.points = Some(module),
            Err(error) => {
                (core.reaper).give(Job::Free(Free::ShaderModule(made.module)));
                return Err(error);
            }
        }
    }
    made.key = key.map_or(made.key, |key| key.and(states));
    Ok(made)
}

/// Whether `stage` runs a mesh state's object threadgroups.
fn threads_of_objects(stage: &metal2vulkan::pipeline::StageModule) -> bool {
    stage.stage == metal2vulkan::vk::ShaderStage::TASK_EXT
}

#[cfg(test)]
thread_local! {
    /// The calls of [`RenderPipelineState::for_pass`] on this thread, each of which takes the
    /// translator's key of a descriptor and a lookup of the device's map of contents, which a test
    /// reads.
    pub(crate) static FOR_PASS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl RenderPipelineState {
    /// Whether its rasterization is disabled and it keeps the descriptor
    /// [`unrasterized`](Self::unrasterized) makes its content for another pass from, as every state
    /// but a mesh state does.
    pub(crate) fn draws_unrasterized(&self) -> bool {
        self.inner.compiled.discards() && self.inner.descriptor.is_some()
    }

    /// The state this state, whose rasterization is disabled, draws through in `pass`, whose
    /// attachments' formats or samples its descriptor does not name: Metal runs its vertex function
    /// in any pass, and nothing of the draw reaches an attachment. Vulkan holds the pipeline a draw
    /// binds to its rendering's formats and samples all the same
    /// (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08910` and its kin,
    /// `VUID-vkCmdDraw-multisampledRenderToSingleSampled-07285`), with no exception for rasterizer
    /// discard. So this is the state of its descriptor with the pass's formats and samples, no
    /// fragment function and nothing of what a fragment writes. A content of its own, kept and
    /// found as [`for_pass`](Self::for_pass)'s are: one a pass shape, among the last two the state
    /// took, its `VkPipeline` made by its first draw. Its samplers, the vertex function's, are at
    /// this state's indices.
    ///
    /// Err: as [`for_pass`](Self::for_pass), for a mesh state too, which keeps no descriptor.
    pub(crate) fn unrasterized(&self, pass: &Pass) -> Result<RenderPipelineState, Error> {
        let refused = || {
            Error::Unsupported(Gap::Draw {
                kind: crate::DrawKind::AttachmentFormats,
            })
        };
        let Some(descriptor) = &self.inner.descriptor else {
            return Err(refused());
        };
        let taken = Taken::Unrasterized(crate::render_pass::Form::of(pass));
        let found = lock(&self.inner.taken).find(|key| *key == taken);
        if let Some(state) = found {
            return Ok(state);
        }
        let format = |target: &crate::pass::Target| target.texture.descriptor().pixel_format;
        let mut descriptor = descriptor.clone();
        descriptor.fragment = None;
        descriptor.color_attachments = std::array::from_fn(|at| {
            let target = pass.colors.get(at)?.as_ref()?;
            Some(crate::ColorAttachmentDescriptor::new(format(target)))
        });
        descriptor.depth_format = pass.depth.as_ref().map(format);
        descriptor.stencil_format = pass.stencil.as_ref().map(format);
        descriptor.raster_sample_count = pass.samples.as_raw();
        descriptor.alpha_to_coverage = false;
        descriptor.alpha_to_one = false;
        descriptor.private = Default::default();
        let (numbered, ids) = (&self.inner.compiled.numbered, &self.inner.numbered.ids);
        let asked = Asked {
            encode: true,
            ..Asked::default()
        };
        let state = render_pipeline_state(
            self.inner.maker(),
            &descriptor,
            MadeFor::of(Chroma::own(self.extended())),
            asked,
            |samplers| {
                (samplers.iter())
                    .map(|sampler| {
                        let at = numbered.iter().position(|own| own == sampler);
                        at.and_then(|at| ids.get(at).copied()).ok_or_else(refused)
                    })
                    .collect()
            },
        )?;
        if !state.inner.compiled.renders_into(pass) {
            return Err(refused());
        }
        let (state, _gone) = lock(&self.inner.taken).keep(taken, state);
        Ok(state)
    }

    /// The state of this state's content for `pass`: of its descriptor with the colours of
    /// `lacked` (one bit an index) unset, for a pass that has no attachment for them
    /// ([`RenderCompiled::lacked_past`]), the fragment function storing those colours nowhere as
    /// for any descriptor that leaves them unset; and with the colours of `layered` fetched through
    /// elements holding 2D array or 3D views, for a pass whose attachments of those colours are
    /// such textures ([`RenderCompiled::layered_fetches`]), as `LoweringInputs::arrayed_fetches`
    /// and `LoweringInputs::volume_fetches` lower them; and, where `placed`, for a pass that sets
    /// its sample positions, its fragment function's interpolations at a sample made at the
    /// position the pass gives the sample, as `LoweringInputs::placed_samples` lowers them. A
    /// content of its own, which this state keeps among the last two it took (`taken`), taking it
    /// again with no key of the descriptor and no lookup; else the device's map of contents holds
    /// it as any content, and the calling thread makes it where the device holds none, its
    /// functions lowered again. Its samplers are numbered at this state's indices; its `VkPipeline`
    /// is made by the first draw (a first-use wait, `Metrics::first_use_unfinished_waits`).
    ///
    /// Err: as [`new_render_pipeline_state`](crate::Device::new_render_pipeline_state);
    /// [`DrawKind::AttachmentFormats`](crate::DrawKind::AttachmentFormats) where that content
    /// numbers other samplers or does not render into `pass`.
    pub(crate) fn for_pass(
        &self,
        (lacked, layered, placed): (u8, Layered, bool),
        pass: &Pass,
    ) -> Result<RenderPipelineState, Error> {
        #[cfg(test)]
        FOR_PASS.with(|calls| calls.set(calls.get() + 1));
        let refused = || {
            Error::Unsupported(Gap::Draw {
                kind: crate::DrawKind::AttachmentFormats,
            })
        };
        // A mesh state's content draws only the pass its attachments are.
        let Some(descriptor) = &self.inner.descriptor else {
            return Err(refused());
        };
        let taken = Taken::Pass(lacked, layered, placed);
        let found = lock(&self.inner.taken).find(|k| *k == taken);
        let state = match found {
            Some(state) => state,
            None => {
                let mut descriptor = descriptor.clone();
                for (at, color) in descriptor.color_attachments.iter_mut().enumerate() {
                    if lacked & 1 << at != 0 {
                        *color = None;
                    }
                }
                let numbered = (&self.inner.compiled.numbered, &self.inner.numbered.ids);
                // With the map of extended-range textures where the state's own content holds it.
                let made_for = MadeFor {
                    layered,
                    placed,
                    ..MadeFor::of(Chroma::own(self.extended()))
                };
                let asked = Asked {
                    encode: true,
                    ..Asked::default()
                };
                let state = render_pipeline_state(
                    self.inner.maker(),
                    &descriptor,
                    made_for,
                    asked,
                    |samplers| match samplers == numbered.0.as_slice() {
                        true => Ok(numbered.1.clone()),
                        false => Err(refused()),
                    },
                )?;
                let (state, _gone) = lock(&self.inner.taken).keep(taken, state);
                state
            }
        };
        match state.inner.compiled.renders_into(pass) {
            true => Ok(state),
            false => Err(refused()),
        }
    }

    /// The state a draw goes through under the object threadgroup memory lengths `set`, each by
    /// its index: this one where its object function takes none, else the state of its translation
    /// with those lengths in its modules, one of the last [`MEMORY_ENTRIES`] it drew with or made
    /// now, its `VkPipeline` by the draw. Its samplers are numbered as this state's.
    ///
    /// Err: [`Limit::ThreadgroupMemory`] for lengths past what the device's object stage takes;
    /// [`Error::Vulkan`] where a shader module cannot be made.
    pub(crate) fn with_object_memory(
        &self,
        set: &[(u32, u32)],
    ) -> Result<RenderPipelineState, Error> {
        let compiled = &self.inner.compiled;
        let Some(memory) = &compiled.object_memory else {
            return Ok(self.clone());
        };
        let lengths = memory.lengths(set)?;
        let found = lock(&memory.made).find(|held| *held == lengths);
        if let Some(state) = found {
            return Ok(state);
        }
        let content = Content {
            object_lengths: lengths.clone(),
            ..memory.content.clone()
        };
        let made = RenderCompiled::compiled(&compiled.core, &memory.pipeline, None, false, content);
        let state = state_of(self.inner.maker(), Arc::new(made?), (None, None), |_| {
            Ok(self.inner.numbered.ids.clone())
        })?;
        let (state, _gone) = lock(&memory.made).keep(lengths, state);
        Ok(state)
    }

    /// The state of this state's content for draws that need `fold`
    /// (`RenderCommandEncoder::route`), its content's twin of it: the content lowered again for what
    /// it is made for, with its vertex function folding what `fold` names.
    ///
    /// Under a viewport depth range past `[0, 1]` that reads the depth, a depth attachment's or
    /// the fragment function's `[[position]]`, the twin's vertex function stores Metal's depth for
    /// the range the draw pushes (`PushField::DepthRangeFold`) as its position's z, and its clip
    /// space's z bounds as two clip distances after its own, so that every `VkPipeline` of it
    /// clips what Metal clips and clamps the depth to the viewport's
    /// (`depthClampEnable`), `[0, 1]` or under the `Clamp` depth clip mode the range's part in it,
    /// as Metal stores it. Through a viewport Vulkan takes no form of, it
    /// stores its position's x and y in the clip space of the viewport the draw records in its
    /// place, through the map the draw pushes (`PushField::ViewportFold`). At a stride a bind set
    /// that Vulkan's vertex input does not fetch at, it fetches every attribute in the shader, at
    /// the stride the draw pushes (`PushField::VertexBufferStride`).
    ///
    /// The state takes it at its first such draw and holds it from then on: from the device's map
    /// of contents, which every state of the content shares, or made there, its lowering and its
    /// `VkPipeline`'s compile a stall of that draw. Another first such draw meanwhile waits for that
    /// make. Its samplers are numbered at this state's indices.
    ///
    /// Err: [`DrawKind::Viewport`](crate::DrawKind::Viewport), or
    /// [`DrawKind::VertexStride`](crate::DrawKind::VertexStride) for one that fetches its
    /// attributes, for a mesh state or a vertex function the consumer compiled, which have no
    /// vertex function to lower again, or a twin that stores no fold or numbers other samplers; as
    /// [`new_render_pipeline_state`](crate::Device::new_render_pipeline_state), the translator's
    /// refusal ([`Error::Translation`]) where the function's clip distances and the fold's two pass
    /// the device's `maxClipDistances` or `maxCombinedClipAndCullDistances`, kept with the state,
    /// so its later draws answer it again with no lowering. An error that passes
    /// (`pipeline::passes`: the translator's deadline, an allocation the host refused) is not kept:
    /// the next draw makes the twin.
    pub(crate) fn folded(&self, fold: Fold) -> Result<RenderPipelineState, Error> {
        let kept = |state: &Result<RenderPipelineState, metal2vulkan::error::Error>| {
            (state.clone()).map_err(Error::translation)
        };
        let folded = &self.inner.folded[fold.at()];
        if let Some(state) = folded.get() {
            return kept(state);
        }
        let refused = || {
            let kind = match fold.pulled() {
                true => crate::DrawKind::VertexStride,
                false => crate::DrawKind::Viewport,
            };
            Error::Unsupported(Gap::Draw { kind })
        };
        let Some(descriptor) = &self.inner.descriptor else {
            return Err(refused());
        };
        if !self.lowered_stages()[VERTEX] {
            return Err(refused());
        }
        let compiled = &self.inner.compiled;
        let made_for = MadeFor {
            fold,
            ..compiled.content.clone()
        };
        let asked = Asked {
            encode: true,
            ..Asked::default()
        };
        let state = folded.ensure(|| {
            let numbered =
                |samplers: &[NumberedSampler]| match samplers == compiled.numbered.as_slice() {
                    true => Ok(self.inner.numbered.ids.clone()),
                    false => Err(refused()),
                };
            let made =
                render_pipeline_state(self.inner.maker(), descriptor, made_for, asked, numbered);
            let state = match made {
                Ok(state) => state,
                Err(Error::Translation { error, .. }) if !passes(&error) => {
                    return Ok(Err(error));
                }
                Err(error) => return Err(error),
            };
            let twin = &state.inner.compiled;
            let mapped = fold.viewport()
                && (twin.draws).folds(|value| matches!(value, FieldValue::ViewportFold));
            // A function that stores no position rasterizes nothing: it has nothing to fold.
            if (twin.fixed.fold, mapped) != (fold.depth(), fold.viewport()) && !twin.fixed.discard {
                return Err(refused());
            }
            Ok(Ok(state))
        });
        kept(state?)
    }

    /// Whether the state lowers every function it has from its AIR again for a content of its
    /// draws ([`for_draws`](Self::for_draws)): a render pipeline descriptor's, none of whose
    /// functions the consumer compiled. Not a mesh state's.
    pub(crate) fn lowers_every_stage(&self) -> bool {
        self.inner.descriptor.as_ref().is_some_and(|d| {
            matches!(d.vertex, StageSource::Function(_))
                && !matches!(d.fragment, Some(StageSource::Compiled(_)))
        })
    }

    /// Whether the state lowers each function from its AIR again for a content of its draws
    /// ([`for_draws`](Self::for_draws)), by table: the vertex function and the fragment function
    /// of a render pipeline descriptor, not a function the consumer compiled, which has no
    /// function to lower again, nor a fragment function the descriptor does not set. None of a
    /// mesh state's, whose content is its own alone: a bind its functions' slots take only
    /// through such a content is the draw's checks' to refuse.
    pub(crate) fn lowered_stages(&self) -> [bool; TABLES] {
        match &self.inner.descriptor {
            Some(d) => [
                matches!(d.vertex, StageSource::Function(_)),
                matches!(d.fragment, Some(StageSource::Function(_))),
                false,
                false,
            ],
            None => [false; TABLES],
        }
    }

    /// Whether the state's fragment function interpolates at a sample by its number, and is lowered
    /// again to read at the position a pass gives the sample ([`for_pass`](Self::for_pass)).
    pub(crate) fn reads_placed_samples(&self) -> bool {
        self.inner.compiled.interpolates_at_sample && self.lowered_stages()[FRAGMENT]
    }

    /// Whether the state compiles each function from its AIR again for a content that looks up the
    /// swizzle of a texture buffer ([`for_draws`](Self::for_draws)), by table: those it lowers for
    /// any content ([`lowered_stages`](Self::lowered_stages)), and a mesh state's, none of which the
    /// consumer compiled.
    pub(crate) fn lowers_for_swizzles(&self) -> [bool; TABLES] {
        let function =
            |stage: Option<&StageSource>| matches!(stage, Some(StageSource::Function(_)));
        match self.inner.mesh.as_deref() {
            None => self.lowered_stages(),
            Some(d) => [
                false,
                function(d.fragment.as_ref()),
                function(d.object.as_ref()),
                function(Some(&d.mesh)),
            ],
        }
    }

    /// Whether every function that reads a texture buffer through a handle is one the state
    /// compiles again for its swizzle: each stage of it that is not looks up none.
    pub(crate) fn lowers_every_swizzle(&self) -> bool {
        match self.inner.mesh.as_deref() {
            None => self.lowers_every_stage(),
            Some(d) => (d.object.iter().chain([&d.mesh]).chain(&d.fragment))
                .all(|stage| matches!(stage, StageSource::Function(_))),
        }
    }

    /// The state of this state's content for draws whose buffer slots of `words` (bit `i` the
    /// vertex function's slot `i`, bit `32 + i` the fragment function's) are bound at a multiple
    /// of 4 below their argument's alignment, 8 or 16, and whose texture slots of `aliases` (its
    /// first the vertex function's, its second the fragment function's), each written or read as
    /// storage there, are bound to a texture written through its storage alias: its functions lowered
    /// again with those buffer slots held to what their accesses need, 4, or 8 where a 64-bit
    /// atomic may reach one (`LoweringInputs::word_bound_buffers`), each element read and written
    /// at its own address, as plain Metal draws (Metal's API validation stops the bind), and with
    /// each of those texture slots declared as its texture's storage alias and converted there
    /// (`LoweringInputs::storage_images`), as Metal stores and reads the texture's format; and with its reads of the 4:2:2 textures `chroma` reaches decoded
    /// (`LoweringInputs::chroma_pairs`, `LoweringInputs::chroma_handles`), of those held in two
    /// planes (`LoweringInputs::two_plane_slots`, `LoweringInputs::two_plane_handles`), and of those
    /// of `BGR10_XR_sRGB` (`LoweringInputs::xr_srgb_slots`, `LoweringInputs::xr_srgb_handles`), its
    /// other slots and handles mapping an extended-range texture's codes where `chroma` holds the
    /// map (`LoweringInputs::no_extended_slots`, `LoweringInputs::no_extended_handles`; the content
    /// of that map alone is the state's [`extended_content`](Self::extended_content)). A content of
    /// its own, which this state keeps among the last two it took (`taken`), taking it again with
    /// no key of the descriptor and no lookup; else the device's map of contents holds it as any
    /// content, and the calling thread makes it where the device holds none. Its samplers are
    /// numbered at this state's indices; its `VkPipeline` is made by its first draw (a first-use
    /// wait, `Metrics::first_use_unfinished_waits`).
    ///
    /// Err: as [`new_render_pipeline_state`](crate::Device::new_render_pipeline_state);
    /// [`Gap::KernelInput`] of a constexpr sampler where that content numbers other samplers.
    pub(crate) fn for_draws(
        &self,
        (words, aliases, chroma): (u64, &Aliases, Chroma),
    ) -> Result<RenderPipelineState, Error> {
        if (words, aliases.any(), chroma) == (0, false, Chroma::EXTENDED) {
            return self.extended_content(true);
        }
        if (words, aliases.any()) == (0, false) && chroma.of_handles() {
            if let Some(state) = self.asked_content(chroma.kinds, true)? {
                return Ok(state);
            }
        }
        // Every one the state took has the state's own layered colours and sample reads, and no
        // fold.
        let found = lock(&self.inner.taken).find(|taken| match taken {
            Taken::Draws(made) => {
                (made.words, made.chroma) == (words, chroma) && made.aliases == *aliases
            }
            Taken::Pass(..) | Taken::Unrasterized(_) => false,
        });
        if let Some(state) = found {
            return Ok(state);
        }
        let made_for = MadeFor {
            words,
            aliases: aliases.clone(),
            ..self.made_for(chroma)
        };
        let state = self.content(made_for.clone(), true)?;
        let (state, _gone) = lock(&self.inner.taken).keep(Taken::Draws(made_for), state);
        Ok(state)
    }

    /// Whether the state's own content maps an extended-range texture's codes (`Kinds::maps`): it
    /// was made while such a texture lived, or cannot be lowered again for one
    /// ([`Program::extended`]).
    pub(crate) fn extended(&self) -> bool {
        self.inner.compiled.content.chroma.kinds.maps()
    }

    /// The state of this state's content with that map, where its own has none: made here, an
    /// encoder's where `encode`, where neither a draw nor a
    /// [`finish_pipeline`](Self::finish_pipeline) made it yet, a caller that finds another thread
    /// making it waiting for that one. The state holds it from then on.
    ///
    /// Err: as [`for_draws`](Self::for_draws); the next caller then makes it again.
    fn extended_content(&self, encode: bool) -> Result<RenderPipelineState, Error> {
        let state = self
            .inner
            .extended
            .ensure(|| self.content(self.made_for(Chroma::EXTENDED), encode));
        state.cloned()
    }

    /// What a content of this state for `chroma` is made for, with its own layered colours and sample
    /// reads.
    fn made_for(&self, chroma: Chroma) -> MadeFor {
        MadeFor {
            layered: self.inner.compiled.layered(),
            placed: self.inner.compiled.content.placed,
            ..MadeFor::of(chroma)
        }
    }

    /// The state of this state's first content for what its functions reach through a handle alone,
    /// made here for `kinds` where it has none, an encoder's where `encode`, a caller that finds
    /// another thread making it waiting for that one; `None` where it is for others, and for a mesh
    /// state, whose functions are compiled again for a swizzle alone.
    ///
    /// Err: as [`for_draws`](Self::for_draws); the next caller then makes it again.
    fn asked_content(
        &self,
        kinds: Kinds,
        encode: bool,
    ) -> Result<Option<RenderPipelineState>, Error> {
        if self.inner.descriptor.is_none() {
            return Ok(None);
        }
        let (held, state) = self.inner.asked.ensure(|| {
            let made = self.content(self.made_for(Chroma::handles(kinds)), encode)?;
            Ok::<_, Error>((kinds, made))
        })?;
        Ok((*held == kinds).then(|| state.clone()))
    }

    /// The state of the content that what lives in the state's program now asks of its functions,
    /// which reach it through a handle, and what it is for: none where the state's own reads it, and
    /// for a state one of whose functions is not lowered again, whose draws refuse such a texture.
    ///
    /// Err: as [`for_draws`](Self::for_draws).
    fn asked_now(&self) -> Result<Option<(Kinds, RenderPipelineState)>, Error> {
        let compiled = &self.inner.compiled;
        let profile = compiled.core.translator.profile();
        let border = crate::sampler::constexprs_read_a_border(profile, &compiled.constexprs);
        let through = compiled.draws.through_handles().at_border(border);
        let reached = Kinds::reached(&self.inner.program, through, false);
        let own = Chroma::own(self.extended());
        if !self.lowers_every_stage() || reached.reads_under(own.kinds, false) {
            return Ok(None);
        }
        let kinds = reached.extended(reached.maps() || self.extended());
        let state = match Chroma::handles(kinds) == Chroma::EXTENDED {
            true => self.extended_content(false)?,
            false => match self.asked_content(kinds, false)? {
                Some(state) => state,
                None => self.content(self.made_for(Chroma::handles(kinds)), false)?,
            },
        };
        Ok(Some((kinds, state)))
    }

    /// The state of this state's first content for what its functions reach through a handle alone,
    /// where it is made for `wanted`.
    pub(crate) fn asked_for(&self, wanted: Chroma) -> Option<&RenderPipelineState> {
        let (kinds, state) = self.inner.asked.get()?;
        (*kinds == wanted.kinds && wanted.of_handles()).then_some(state)
    }

    /// What the content is for that a draw runs in place of the one for `wanted`, made for what the
    /// functions reach through a handle alone: one the state holds that reads the same textures as
    /// Metal does, if for others too. In place of the state's own, only while that one's main
    /// pipeline is not made, which the draw would else wait for.
    pub(crate) fn serving(&self, wanted: Chroma) -> Option<Chroma> {
        let asked = self.inner.asked.get();
        let asked = asked.map(|&(kinds, _)| Chroma::handles(kinds));
        let extended = (self.inner.extended.get()).map(|_| Chroma::EXTENDED);
        if asked.is_none() && extended.is_none() {
            return None;
        }
        let own = wanted == Chroma::own(self.extended());
        if !(own || wanted.of_handles()) || own && self.inner.compiled.is_finished() {
            return None;
        }
        (extended.into_iter().chain(asked)).find(|held| wanted.kinds.reads_under(held.kinds, true))
    }

    /// The state of this state's descriptor for `made_for` ([`for_draws`](Self::for_draws)), its
    /// samplers numbered at this state's indices.
    fn content(&self, made_for: MadeFor, encode: bool) -> Result<RenderPipelineState, Error> {
        let compiled = &self.inner.compiled;
        let numbered = |samplers: &[NumberedSampler]| match samplers == compiled.numbered.as_slice()
        {
            true => Ok(self.inner.numbered.ids.clone()),
            false => Err(crate::pipeline::gap(
                crate::error::KernelInputKind::ConstexprSampler,
            )),
        };
        // A mesh state compiles its functions again for a texture buffer's swizzle alone
        // (`lowers_for_swizzles`): its draws hold nothing for any other content.
        let Some(descriptor) = &self.inner.descriptor else {
            let of = (self.inner.mesh.as_deref()).filter(|_| made_for.chroma.kinds.has_texels());
            let Some(descriptor) = of else {
                return Ok(self.clone());
            };
            let core = &compiled.core;
            let began = host_time();
            let made = RenderCompiled::of_mesh(core, descriptor, true);
            let nanos = host_time().saturating_sub(began);
            core.counters.render_content_made(nanos);
            if encode {
                core.counters.translation_at_encode(nanos);
            }
            let mut made = made?;
            made.origin = Origin::mesh(descriptor, began);
            return state_of(self.inner.maker(), Arc::new(made), (None, None), numbered);
        };
        let asked = Asked {
            encode,
            extends: made_for.chroma.kinds.maps() && !self.extended(),
        };
        let state =
            render_pipeline_state(self.inner.maker(), descriptor, made_for, asked, numbered)?;
        debug_assert!(
            draws_write_no_more(&compiled.draws, &state.inner.compiled.draws),
            "a content writes more than its state answers"
        );
        Ok(state)
    }

    /// No Metal counterpart: makes the state's main `VkPipeline`s on the calling thread, through
    /// the device's pipeline cache, once the state's creation has answered. Metal compiles a
    /// render state when the state is made. Here the creation does everything up to the driver's
    /// create (the lowerings, every refusal and Metal's own errors, the shader modules and the
    /// samplers' numbering) and answers, and this call runs the driver's create, so a consumer
    /// can answer the program before the driver's compile ends and let that compile overlap the
    /// program's own work. The runtime starts no standing thread for it: the consumer calls it on a
    /// thread of its own after it has answered. On a device without the attachment feedback loop a
    /// pipeline is made against one of two render pass object forms: this call makes the one most
    /// passes take, and the first draw in a pass of the other makes that one and waits for it, a
    /// first-use wait. Where the device keeps a cache directory
    /// ([`DeviceOptions::pipeline_cache_dir`](crate::DeviceOptions::pipeline_cache_dir)), this call
    /// makes the other one too from the next device on, on one helper thread that lives only for
    /// the call.
    ///
    /// The main pipelines are the triangle class's (a post-tessellation vertex function's patch
    /// class's, its only class) and, where the descriptor's `inputPrimitiveTopology` names the
    /// line or the point class, that class's, each at the default depth clip and fill modes. Each
    /// is made where it is neither made nor being made, so a second call makes none of them again.
    ///
    /// A call while a texture of a kind that asks a content of its own of a function that reaches it
    /// through a handle (held in two planes, `GBGR422`, extended-range) lives in the state's program
    /// ([`Device::for_program`](crate::Device::for_program)), of a state whose functions do, makes
    /// that content and its main pipelines and not the state's own, which no draw of the program
    /// runs while the texture lives. Once it is gone the draws stay with the content made
    /// ([`Metrics::kept_asking_runs`](crate::Metrics::kept_asking_runs)) until a later call makes the
    /// state's own.
    ///
    /// A later call has one thing more to make. A state's content does not read a texture of
    /// `BGRA10_XR` or `BGR10_XR`, or a view of `RGB10A8_2P_XR10` without its second plane, unless
    /// such a texture or view that shaders may read lives as the state is made. A state made while
    /// none lives gets a second content that does, once, at its first draw that binds one, or,
    /// where its functions may reach a `float` colour texture through a handle, at its first draw
    /// while one lives; that draw's thread waits for the translation and the driver. A call made
    /// while one lives makes that content and its main pipelines ahead of that draw, of a state
    /// whose functions sample or read a `float` texture at a slot or through a handle, and returns
    /// at once for every other state and for one that has it. So a consumer that calls this again
    /// for its live states when it makes such a texture where none lived spares their draws the
    /// wait. It may be called from any thread while draws use the state: they keep the content they
    /// have, a draw that needs the second one while this makes it waits for it, and a call that
    /// finds a draw or another call making it waits for that one. Counted as
    /// [`Metrics::extended_contents`](crate::Metrics::extended_contents), with its time.
    ///
    /// A draw that needs a main pipeline first waits for the make in flight, or makes it itself
    /// where none is: a first-use wait
    /// ([`Metrics::first_use_unfinished_waits`](crate::Metrics::first_use_unfinished_waits)),
    /// after which it records what it records with the pipeline made here. So a state this is
    /// never called for draws as one it was called for, its first draw making the pipeline.
    ///
    /// A mesh state whose object function takes threadgroup memory from the encoder has none to
    /// make: its `VkPipeline`s hold the lengths, each made at the first draw with it
    /// ([`set_object_threadgroup_memory_length`](crate::RenderCommandEncoder::set_object_threadgroup_memory_length)).
    ///
    /// Counted as [`Metrics::finished_pipelines`](crate::Metrics::finished_pipelines), with their
    /// time.
    ///
    /// Err: [`Error::Vulkan`] where a driver's create failed, which Metal would have answered at
    /// the creation (Vulkan lets it fail for exhausted host or device memory, or with
    /// `VK_ERROR_UNKNOWN` or `VK_ERROR_VALIDATION_FAILED`), counted in
    /// [`Metrics::failed_finishes`](crate::Metrics::failed_finishes), the other main pipeline
    /// still made: the failed one is not kept, the first draw that needs it makes it again, and
    /// that draw answers the driver's error where that make fails too.
    pub fn finish_pipeline(&self) -> Result<(), Error> {
        let compiled = &self.inner.compiled;
        let asked = self.asked_now()?;
        if let Some((_, state)) = &asked {
            state.inner.compiled.finish()?;
        }
        // The commands of an indirect command buffer run the state's own content alone.
        if asked.is_none() || compiled.indirect {
            compiled.finish()?;
        }
        let slots = compiled.draws.extended_slots.iter();
        let reads = compiled.draws.handle_float_images
            || (slots.zip(self.lowered_stages())).any(|(&slots, lowered)| lowered && slots != 0);
        let maps = self.extended() || asked.is_some_and(|(kinds, _)| kinds.maps());
        if maps || !reads || !self.inner.program.extended(true) {
            return Ok(());
        }
        self.extended_content(false)?.inner.compiled.finish()
    }

    /// No Metal counterpart: the consumer's tag for the state, which a lost device's fault report
    /// names it by among the states a command buffer set
    /// ([`RecentCommandBuffer`](crate::RecentCommandBuffer)), read as an encoder sets the state;
    /// 0 until given. Metal's nearest is the state's `label`, a string its descriptor gives, which
    /// names it to tools. A tag changes no behaviour: it is only reported. Clones share it.
    pub fn set_tag(&self, tag: u64) {
        self.inner.tag.store(tag, Relaxed);
    }

    /// No Metal counterpart: the tag [`RenderPipelineState::set_tag`] last gave the state, or any
    /// of its clones, 0 until given. Metal's nearest is reading the state's `label`. A read
    /// changes nothing.
    pub fn tag(&self) -> u64 {
        self.inner.tag.load(Relaxed)
    }

    /// No Metal counterpart: the translator's notes of where this pipeline's answers may differ
    /// from Metal's, of its modules ([`PrecisionNote`]), and
    /// [`PrecisionNote::SwizzledOpaqueBlackBorder`] where a function samples through a constexpr
    /// sampler whose address mode reads an opaque-black border (decided by the sampler's own
    /// constants, as [`SamplerState::precision_note`](crate::SamplerState::precision_note) is by
    /// its descriptor); [`PrecisionNote::DevicePackConversion`] where a function the state lowers
    /// from its AIR writes a texture slot (`access::write` or `access::read_write`): an 8-bit sRGB
    /// texture, or a `BGR10_XR` or `BGRA10_XR` one, bound there is written through its storage
    /// alias by the state's variant, which encodes by the device's conversion. The note is fixed
    /// at creation, from its functions' slots, and never decided at a draw. Empty
    /// where they match. A draw's lines carry their own note
    /// ([`RenderCommandEncoder::LINE_NOTE`](crate::RenderCommandEncoder::LINE_NOTE)).
    pub fn precision_notes(&self) -> Vec<PrecisionNote> {
        let compiled = &self.inner.compiled;
        let mut notes = compiled.notes.clone();
        let draws = &compiled.draws;
        let lowered = self.lowered_stages();
        let written =
            (draws.textures.iter()).any(|&(table, _, access)| lowered[table] && access.writes());
        if written {
            notes.push(PrecisionNote::DevicePackConversion);
            notes.sort_unstable();
            notes.dedup();
        }
        notes
    }

    /// No Metal counterpart: the translator's content digest of the state's pipeline
    /// ([`RenderPipeline::content_digest`]). It covers each stage's module (its SPIR-V words and
    /// everything else the translator states of it), the layout, the vertex input, the
    /// fixed-function state, the interface, the runtime dependencies and the requirements, and no
    /// version of either crate: two builds that translate the state's content
    /// to the same pipeline answer one digest, and one SPIR-V word changed answers another. The
    /// states of one content answer one digest; the samplers' numbering, each state's own, is not
    /// in it. The first call for a content translates it again to take the digest, on the calling
    /// thread, and every later one answers that; a mesh state's is taken as it is made.
    ///
    /// Err: [`Error::Translation`] where the content is not translated again: the translator's
    /// deadline, or an allocation the host refused.
    pub fn content_digest(&self) -> Result<Hash256, Error> {
        let compiled = &self.inner.compiled;
        if let (None, Some(descriptor)) = (compiled.digest.get(), &self.inner.descriptor) {
            let core = &compiled.core;
            let (lowered, _) = lowered_content(core, descriptor, &compiled.content, true)?;
            let pipeline = translating(core, TranslatorCall::Render, |budget| {
                (core.translator).compile_render_pipeline(&lowered, budget)
            })
            .map_err(Error::translation)?;
            compiled.digest.get_or_init(|| pipeline.content_digest());
        }
        let taken = compiled.digest.get();
        Ok(*taken.expect("a state keeps its descriptor or its digest"))
    }

    /// For the device tests: whether the content's digest has been taken.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn digest_taken(&self) -> bool {
        self.inner.compiled.digest.get().is_some()
    }

    /// `allocatedSize` (`MTLAllocation`, which Metal's render pipeline state adopts): the bytes of
    /// the translated SPIR-V of the state's stages, summed, taken as a number when the state's
    /// content is made. It is our code's size, not the driver's compiled binary, which the
    /// runtime does not measure, so it differs from Metal's answer. A content the runtime makes
    /// later for a draw's pass, one that lacks some of the state's colours or fetches a 2D array
    /// attachment, does not count, so the answer never changes once a state is made, and the
    /// states of one content answer one size.
    pub fn allocated_size(&self) -> u64 {
        self.inner.compiled.allocated_size
    }

    /// No Metal counterpart as such: each texture slot `stage`'s function uses
    /// ([`Stage::Vertex`], [`Stage::Fragment`], or a mesh state's [`Stage::Object`] and
    /// [`Stage::Mesh`]; none for another stage), by index, ascending,
    /// with the access a draw of the state marks in its encoder's hazards for the texture bound
    /// there, read from the same interface, as
    /// [`ComputePipelineState::texture_accesses`](crate::ComputePipelineState::texture_accesses)
    /// answers a kernel's: what the function's operations do, not the argument's `access::`
    /// qualifier. Metal's counterpart is reflection's `MTLBinding.access` of a texture binding in
    /// `vertexBindings` or `fragmentBindings`, the declared access; the consumer builds
    /// reflection itself.
    pub fn texture_accesses(&self, stage: Stage) -> Vec<(u32, BindingAccess)> {
        let Some(table) = table_of(stage) else {
            return Vec::new();
        };
        (self.inner.compiled.draws.textures.iter())
            .filter(|&&(at, _, _)| at == table)
            .map(|&(_, slot, access)| (slot, access.binding()))
            .collect()
    }

    /// No Metal counterpart as such: each buffer slot `stage`'s function uses
    /// ([`Stage::Vertex`], [`Stage::Fragment`], or a mesh state's [`Stage::Object`] and
    /// [`Stage::Mesh`]; none for another stage), by index, ascending, with the access a draw of the
    /// state marks in its encoder's hazards for the buffer bound there, read from the same
    /// interface, as
    /// [`ComputePipelineState::buffer_accesses`](crate::ComputePipelineState::buffer_accesses)
    /// answers a kernel's: what the function's operations do, not the argument's declaration. A
    /// vertex function's answers hold the buffers its vertex descriptor's layouts fetch from
    /// (`[[stage_in]]`, a patch's control points and inputs), each `ReadOnly`, or `ReadWrite` where
    /// the function writes it through an argument too. The draw's own buffers (indices, indirect
    /// arguments, tessellation factors) are in no slot. A slot not answered as written is written
    /// by no draw of the state. Metal's counterpart is reflection's `MTLBinding.access` of a buffer
    /// binding in `vertexBindings`, `fragmentBindings`, `objectBindings` or `meshBindings`, the
    /// declared access; the consumer builds reflection itself.
    pub fn buffer_accesses(&self, stage: Stage) -> Vec<(u32, BindingAccess)> {
        let Some(table) = table_of(stage) else {
            return Vec::new();
        };
        let draws = &self.inner.compiled.draws;
        let mut accesses: BTreeMap<u32, BindingAccess> = (draws.bindings.iter())
            .filter(|_| table == VERTEX)
            .map(|binding| (binding.index, BindingAccess::ReadOnly))
            .collect();
        for &(_, slot, access) in draws.buffers.iter().filter(|&&(at, _, _)| at == table) {
            let access = match accesses.contains_key(&slot) && access.writes() {
                true => BindingAccess::ReadWrite,
                false => access.binding(),
            };
            accesses.insert(slot, access);
        }
        accesses.into_iter().collect()
    }

    /// No Metal counterpart: whether a function of the state, of any stage, may write memory
    /// through something other than its bound slots, as
    /// [`ComputePipelineState::writes_unbound`](crate::ComputePipelineState::writes_unbound) says
    /// of a kernel. False is proven, for every draw of the state. A draw of a state that answers
    /// true makes [`CommandBuffer::writes_unbound`](crate::CommandBuffer::writes_unbound) true, by
    /// this same fact; an execution of an indirect command buffer's commands makes it true
    /// whatever their states answer. A color, depth or stencil attachment's write is the pass's,
    /// not the function's, and counts for nothing here.
    pub fn writes_unbound(&self) -> bool {
        self.inner.compiled.draws.writes_unbound
    }

    /// No Metal counterpart: the buffer slots whose address `stage`'s function may keep past a
    /// draw, a bit a slot, as
    /// [`ComputePipelineState::kept_addresses`](crate::ComputePipelineState::kept_addresses)
    /// answers a kernel's, with the same cost at each stage's first call. A buffer only the vertex
    /// descriptor's layouts fetch from (`[[stage_in]]`, a patch's control points and inputs) is
    /// clear, as no function sees its address, and so are the draw's own buffers (indices, indirect
    /// arguments, tessellation factors), which are in no slot. A render state's stage with no
    /// function answers 0.
    ///
    /// `u32::MAX` where it is not proven: for a function the consumer compiled, where the
    /// translator does not analyze the function, and for every stage of a mesh state, which keeps
    /// none of its functions.
    pub fn kept_addresses(&self, stage: Stage) -> u32 {
        let Some(descriptor) = &self.inner.descriptor else {
            return u32::MAX;
        };
        let (function, depth, table) = match stage {
            Stage::Vertex => {
                let depth = descriptor.max_vertex_call_stack_depth;
                (Some(&descriptor.vertex), depth, VERTEX)
            }
            Stage::Fragment => {
                let depth = descriptor.max_fragment_call_stack_depth;
                (descriptor.fragment.as_ref(), depth, FRAGMENT)
            }
            _ => (None, 1, VERTEX),
        };
        let Some(function) = function else {
            return 0;
        };
        let mut inputs = LoweringInputs::new();
        inputs.max_call_stack_depth = (depth > 1).then_some(depth);
        kept_addresses(
            &self.inner.kept_addresses[table],
            self.inner.core(),
            (function, &inputs),
            TranslatorCall::Render,
        )
    }

    /// `imageblockSampleLength`: the bytes of one sample of the state's imageblock, its color
    /// attachments' texels as Metal packs them, each set format's in index order at its
    /// component's alignment, depth and stencil excluded
    /// (`metal2vulkan::metal::format::imageblock_sample_length`, measured on an M3 Max and an M4).
    /// A state whose fragment function reaches an imageblock is not made
    /// ([`Gap::RenderPipeline`] of kind `Imageblock`), so no explicit imageblock adds to it.
    ///
    /// Err: [`Gap::ImageblockLength`] for a color format that has no measured place in Metal's
    /// record (no direct Vulkan format, or no whole-byte component or packed word).
    pub fn imageblock_sample_length(&self) -> Result<u32, Error> {
        (self.inner.compiled.imageblock_sample).ok_or(Error::Unsupported(Gap::ImageblockLength))
    }

    /// `imageblockMemoryLengthForDimensions:`: the sample length
    /// ([`RenderPipelineState::imageblock_sample_length`]) times the dimensions' width and height
    /// and the state's raster sample count, the depth ignored, none rounded (measured on an M3 Max
    /// and an M4).
    ///
    /// Err: as [`RenderPipelineState::imageblock_sample_length`].
    pub fn imageblock_memory_length_for_dimensions(
        &self,
        dimensions: [u32; 3],
    ) -> Result<u64, Error> {
        let [width, height, _] = dimensions.map(u64::from);
        let samples = u64::from(self.inner.compiled.fixed.samples.as_raw());
        let sample = u64::from(self.imageblock_sample_length()?);
        Ok(sample
            .saturating_mul(width)
            .saturating_mul(height)
            .saturating_mul(samples))
    }

    /// `supportIndirectCommandBuffers`: the descriptor's. A state made with it pulls every vertex
    /// attribute its vertex function reads, and its vertex function tests its command against an
    /// execution's range, which a direct draw pushes as every command
    /// ([`RenderCommandEncoder::execute_commands_in_buffer`](crate::RenderCommandEncoder::execute_commands_in_buffer)).
    pub fn support_indirect_command_buffers(&self) -> bool {
        self.inner.compiled.indirect
    }

    /// `gpuResourceID`: what a program writes into an argument buffer's `render_pipeline_state`
    /// member for a function to give commands of an indirect command buffer
    /// (`render_command::set_render_pipeline_state`). A number that no other state made for indirect
    /// command buffers has in the process, a [`ComputePipelineState`](crate::ComputePipelineState)
    /// among them; 0 for a state made without `supportIndirectCommandBuffers`, which no command
    /// takes. As with Metal, the program keeps the state until the command buffers that run the
    /// command have completed. A state made again in a later process has another ID, unless the
    /// consumer gives it the one it had ([`set_gpu_resource_id`](Self::set_gpu_resource_id)).
    pub fn gpu_resource_id(&self) -> u64 {
        self.named();
        u64::from(self.command_word())
    }

    /// No Metal counterpart: gives the state `id` as its
    /// [`gpu_resource_id`](Self::gpu_resource_id), as
    /// [`ComputePipelineState::set_gpu_resource_id`](crate::ComputePipelineState::set_gpu_resource_id)
    /// gives a compute state one.
    ///
    /// Err: [`Refusal::PipelineStateId`] of
    /// [`PipelineStateIdCause::Unflagged`](crate::PipelineStateIdCause::Unflagged) for a state made
    /// without `supportIndirectCommandBuffers`, whose ID is 0, and of
    /// [`PipelineStateIdCause::Numbered`](crate::PipelineStateIdCause::Numbered) for one that was
    /// given one or whose ID was asked for. The state is as it was, and the answer holds `id`, still
    /// granted.
    pub fn set_gpu_resource_id(&self, id: PipelineStateId) -> Result<(), PipelineStateIdRefused> {
        state_ids::give(self.inner.command.as_ref(), id)?;
        self.named();
        Ok(())
    }

    /// A command may name the state from here on.
    pub(crate) fn named(&self) {
        let inner = &self.inner;
        if let (Some(_), Some(indirect)) = (&inner.command, &inner.core().indirect) {
            inner.named.get_or_init(|| indirect.named_draws.add(inner));
        }
    }

    /// The word a command's record names it by (`IndirectDrawLayout::state`).
    pub(crate) fn command_word(&self) -> u32 {
        self.inner.command.as_ref().map_or(0, StateId::word)
    }

    /// No Metal counterpart: bitmasks `(vertex, fragment)` of buffer slots (`0..31`) that draws
    /// with this pipeline may read or write (including fixed-function and pulled vertex inputs).
    /// A mesh state's first mask holds its object and mesh functions' slots together: a set bit
    /// says that one of the two uses its own slot of that index, not which.
    /// [`buffer_accesses`](Self::buffer_accesses) answers each of them alone.
    /// Returns `(u32::MAX, u32::MAX)` if any shader reads or writes through an unbound address
    /// (`reads_unbound || writes_unbound`).
    pub fn used_buffer_masks(&self) -> (u32, u32) {
        let draws = &self.inner.compiled.draws;
        if draws.reads_unbound || draws.writes_unbound {
            return (u32::MAX, u32::MAX);
        }
        let mut masks = [0u32; TABLES];
        for &(table, slot, _) in &draws.buffers {
            if slot < BUFFER_SLOTS {
                masks[table] |= 1 << slot;
            }
        }
        for binding in &draws.bindings {
            if binding.index < BUFFER_SLOTS {
                masks[VERTEX] |= 1 << binding.index;
            }
        }
        for &(_, table, value) in &draws.fields {
            match value {
                FieldValue::BufferAddress { slot, .. } | FieldValue::BufferBounds(slot)
                    if slot < BUFFER_SLOTS =>
                {
                    masks[table] |= 1 << slot;
                }
                _ => {}
            }
        }
        before_the_fragments(masks)
    }

    /// No Metal counterpart: bitmasks `(vertex, fragment)` of buffer slots (`0..31`) that draws
    /// with this pipeline may write. A mesh state's first mask holds its object and mesh functions'
    /// slots together, as [`used_buffer_masks`](Self::used_buffer_masks) does. Returns
    /// `(u32::MAX, u32::MAX)` if any shader writes through an unbound address (`writes_unbound`).
    pub fn writable_buffer_masks(&self) -> (u32, u32) {
        let draws = &self.inner.compiled.draws;
        if draws.writes_unbound {
            return (u32::MAX, u32::MAX);
        }
        let masks = draws.offsets.as_ref().map_or_else(
            || {
                let mut masks = [0u32; TABLES];
                for &(table, slot, access) in &draws.buffers {
                    if access.writes() && slot < BUFFER_SLOTS {
                        masks[table] |= 1 << slot;
                    }
                }
                masks
            },
            |layout| layout.writable,
        );
        before_the_fragments(masks)
    }

    /// `maxTotalThreadsPerObjectThreadgroup`: a mesh state's object stage's maximum by Metal's
    /// rule (the threads of the descriptor's required size, else its maximum, else the object
    /// function's `[[max_total_threads_per_threadgroup(n)]]`, else 1024, as an M3 recorded them;
    /// Metal's headers state no default), capped by the device's `maxTaskWorkGroupInvocations`
    /// and `maxTaskWorkGroupSize[0]` where those are below it, so a device of 128 task
    /// invocations answers 128 where Metal answers 1024. 0 for a mesh state without an object
    /// function, where an M3 Max answers 3 (docs/ACCEPTED-DIFFERENCES.md), and for a vertex
    /// function's state.
    pub fn max_total_threads_per_object_threadgroup(&self) -> u32 {
        (self.inner.compiled.mesh).map_or(0, |mesh| mesh.object.unwrap_or(0))
    }

    /// `maxTotalThreadsPerMeshThreadgroup`: as
    /// [`max_total_threads_per_object_threadgroup`](Self::max_total_threads_per_object_threadgroup),
    /// of the mesh stage, capped by `maxMeshWorkGroupInvocations` and `maxMeshWorkGroupSize[0]`.
    /// 0 for a vertex function's state.
    pub fn max_total_threads_per_mesh_threadgroup(&self) -> u32 {
        (self.inner.compiled.mesh).map_or(0, |mesh| mesh.mesh)
    }

    /// `objectThreadExecutionWidth`: 32, Metal's answer on Apple's GPUs, for a mesh state with an
    /// object function, as a compute state's
    /// [`thread_execution_width`](crate::ComputePipelineState::thread_execution_width) is: an
    /// object function that observes its SIMD group runs it 32 wide. 0 for a mesh state without
    /// an object function, where an M3 Max answers 32 (docs/ACCEPTED-DIFFERENCES.md), and for a
    /// vertex function's state.
    pub fn object_thread_execution_width(&self) -> u32 {
        match self.inner.compiled.mesh {
            Some(MeshThreads {
                object: Some(_), ..
            }) => EXECUTION_WIDTH,
            _ => 0,
        }
    }

    /// `meshThreadExecutionWidth`: 32 for a mesh state, as
    /// [`object_thread_execution_width`](Self::object_thread_execution_width); 0 for a vertex
    /// function's state.
    pub fn mesh_thread_execution_width(&self) -> u32 {
        (self.inner.compiled.mesh).map_or(0, |_| EXECUTION_WIDTH)
    }

    /// `maxTotalThreadgroupsPerMeshGrid`: a mesh state's descriptor's, or 1,048,576 where it
    /// states 0, as an M3 Max answers both (an object function's
    /// `[[max_total_threadgroups_per_mesh_grid(n)]]` changes neither). 0 for a vertex function's
    /// state.
    pub fn max_total_threadgroups_per_mesh_grid(&self) -> u32 {
        (self.inner.compiled.mesh).map_or(0, |mesh| mesh.grid)
    }

    /// `requiredThreadsPerObjectThreadgroup`: a mesh state's descriptor's size, as Metal answers
    /// it, zeros where it states none and for a vertex function's state.
    pub fn required_threads_per_object_threadgroup(&self) -> [u32; 3] {
        (self.inner.compiled.mesh).map_or([0; 3], |mesh| mesh.required[0])
    }

    /// `requiredThreadsPerMeshThreadgroup`: as
    /// [`required_threads_per_object_threadgroup`](Self::required_threads_per_object_threadgroup),
    /// of the mesh stage.
    pub fn required_threads_per_mesh_threadgroup(&self) -> [u32; 3] {
        (self.inner.compiled.mesh).map_or([0; 3], |mesh| mesh.required[1])
    }

    /// For the device tests: the state, held by nothing here.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn watched(&self) -> std::sync::Weak<impl Sized + use<>> {
        Arc::downgrade(&self.inner)
    }

    /// Whether `self` and `other` are one state object: the pointer equality of two
    /// `MTLRenderPipelineState` objects. Clones are one state; two states made of one descriptor are
    /// two. A number a program keeps for a state may name another once the state is freed; this
    /// compares two states that live, so its answer cannot be wrong that way.
    ///
    /// What [`CommandRecord`](crate::CommandRecord) gives back of a command is the state object
    /// the command was set.
    pub fn is(&self, other: &RenderPipelineState) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Whether `core` is the device this state was made on.
    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.inner.compiled.core, core)
    }
}

impl RenderInner {
    /// The device and the program of a state made from this one.
    pub(crate) fn maker(&self) -> (&Arc<Core>, &Arc<Program>) {
        (&self.compiled.core, &self.program)
    }

    /// The device core the state was made on.
    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.compiled.core
    }

    /// The descriptor the state was made of; none for a mesh state.
    pub(crate) fn descriptor(&self) -> Option<&RenderPipelineDescriptor> {
        self.descriptor.as_ref()
    }

    /// The functions the state's function of `stage` links; none for a stage it has none of.
    pub(crate) fn linked(&self, stage: Stage) -> Option<&LinkedFunctions> {
        if let Some(mesh) = &self.mesh {
            let source = match stage {
                Stage::Object => mesh.object.as_ref(),
                Stage::Mesh => Some(&mesh.mesh),
                Stage::Fragment => mesh.fragment.as_ref(),
                _ => None,
            };
            return match source {
                Some(StageSource::Function(f)) => Some(&f.linked),
                _ => None,
            };
        }
        let descriptor = self.descriptor.as_ref()?;
        match (stage, &descriptor.vertex, &descriptor.fragment) {
            (Stage::Vertex, StageSource::Function(f), _)
            | (Stage::Fragment, _, Some(StageSource::Function(f))) => Some(&f.linked),
            _ => None,
        }
    }
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        self.numbered.release(&self.compiled.core);
    }
}

impl RenderCompiled {
    /// The content's functions, and the last driver calls that made its pipelines and their
    /// libraries, for a loss ([`crate::HeldPipeline`]).
    pub(crate) fn held(&self) -> Held {
        (self.origin.functions, None, self.origin.creations())
    }
}

impl Drop for RenderCompiled {
    fn drop(&mut self) {
        // No state holds it, so no command buffer that used it is left: each kept its state until
        // it retired.
        self.core.counters.fall(Gauge::RenderContents);
        // Only what was made: a main pipeline no call or draw made, or whose make failed, is none.
        let core = &self.core;
        let forms = std::iter::once(&mut self.own).chain(&mut self.bare);
        for (set, words) in forms.flat_map(FormSets::sets) {
            for pipeline in set.cells.made() {
                if words {
                    core.counters.fall(Gauge::WordPipelines);
                }
                (core.reaper).give(Job::Free(Free::Pipeline(pipeline)));
            }
        }
        for (_, constants) in &mut self.draws.constant_data {
            constants.release(&self.core);
        }
        // The libraries after every pipeline linked from them: the reaper frees in order
        // (Vulkan: "The application must maintain the lifetime of a pipeline library based on
        // the pipelines that link with it").
        for library in self.parts.made() {
            (self.core.reaper).give(Job::Free(Free::Library(library)));
        }
    }
}

impl crate::kept::Uncount for RenderPipelineState {
    unsafe fn uncounted(&self) -> std::mem::ManuallyDrop<RenderPipelineState> {
        // SAFETY: the caller keeps the state alive past the copy's last use.
        let inner = unsafe { crate::kept::Uncount::uncounted(&self.inner) };
        std::mem::ManuallyDrop::new(RenderPipelineState {
            inner: std::mem::ManuallyDrop::into_inner(inner),
        })
    }
}

impl crate::kept::Handle for RenderPipelineState {
    /// The state itself: it holds no handle of the device.
    type Kept = RenderPipelineState;

    fn object(&self) -> &RenderPipelineState {
        self
    }

    fn address_of(object: &RenderPipelineState) -> usize {
        Arc::as_ptr(&object.inner) as *const () as usize
    }

    fn kept_by(object: &RenderPipelineState) -> Option<&crate::kept::KeptBy> {
        Some(&object.inner.kept_by)
    }
}
