//! The public compile API on [`Device`].
//!
//! - [`Device::compile_function`] compiles one function into the opaque [`CompiledFunction`] the
//!   caller caches under [`Device::function_compile_key`]; the key needs no decode.
//! - [`Device::compile_compute_pipeline`] and [`Device::compile_render_pipeline`] compile each
//!   `StageSource::Function` stage, take each `StageSource::Compiled` stage as it is (link and
//!   relocate only: no decode, no lowering), link the stages, and relocate each module.
//! - [`Device::compute_pipeline_key`] needs no decode. [`Device::render_pipeline_key`] decodes and
//!   specializes each `Function` stage and selects a vertex stage's lowering, for the push bytes
//!   its fragment stage's follow; it emits no module but a fragment function's where the
//!   pipeline's private masks drop a sample. The vertex stage's key
//!   includes the vertex-fetch projection over the attributes it reads, and [`RenderPipelineKeys`]
//!   hands those inputs out so the stage can be compiled on its own; the fragment stage's includes
//!   the signed-integer attachments it writes, the colors it writes that the pipeline has no
//!   attachment for, and the indices it reads of its vertex function's.
//!
//! Every entry point runs under `catch_unwind`: a panic is `Internal(Panic)`. A compute pipeline's
//! kernel compiles under its stage-input descriptor (`LoweringInputs::stage_input`), which a
//! `Compiled` kernel's `[[stage_in]]` fetches must match. A render pipeline whose vertex function
//! is post-tessellation has four stages: link plans the control stage, whose synthesized vertex and
//! control modules come first. A stage's linked functions resolve its visible-function references
//! and are part of its `FunctionCompileKey`. A render pipeline whose `maxVertexAmplificationCount`
//! is above 1 is a multiview pipeline: link checks it, and its requirements add `multiview` and
//! `maxMultiviewViewCount` (and `multiviewTessellationShader` with tessellation stages).
//! [`Device::compile_mesh_pipeline`] compiles a mesh render pipeline: its object and mesh functions
//! as they compile alone, and its fragment function for the mesh function's primitive outputs.

use crate::budget::{Budget, Meter};
use crate::cache::VariantKey;
use crate::device::requirements::{Requirements, VkExtension, VkFeature, VkLimit};
use crate::device::{mechanism, Device, DeviceProfile};
use crate::error::{
    Attachment, ComputePipelineProblem, DescriptorError, Error, Feature, InternalError,
    InternalKind, MeshPipelineProblem, MetalAnswer, RuntimeInput, Unsupported,
};
use crate::library::{CompiledFunction, FunctionArtifact, FunctionCompileKey, FunctionStage};
use crate::lower::select::LowerInputs;
use crate::lower::simd::workgroup::arena_bytes;
use crate::metal::PixelFormat;
use crate::pipeline::artifact::{
    ComputePipeline, ComputePipelineMetalInfo, PrecisionNote, RenderPipeline, RuntimeDependency,
    StageModule,
};
use crate::pipeline::compile::key::{function_key, pipeline_key, queried_render_descriptor_key};
use crate::pipeline::compile::{
    compile_stage, compile_stage_from, dynamic_order, guarded, kernel_observes_partition,
    linked_keys, primitive_id_varying_on, reads_primitive_id_varying, stage_inputs,
    vertex_push_end, widened_varyings, FragmentPass, InputsFrom, RawIndices, StageEntries,
    StageInputs, NO_PRIMITIVE_VARYINGS, NO_WIDENED_VARYINGS,
};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, FunctionDescriptor,
    MeshPipelineDescriptor, RenderPipelineDescriptor, StageSource, TileRenderPipelineDescriptor,
};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::graphics::GraphicsState;
use crate::pipeline::link::tessellation::{note_evaluation_stage, synthesized_stages};
use crate::pipeline::link::{link, LinkInputs, Linked, RenderLinkInputs};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::stage_io::{IoRole, StageBuiltin, StageInFetch};
use crate::pipeline::sym::{Stage, VaryingKey};
use crate::spirv::serialize::ENTRY_NAME;
use crate::vk;

/// What one compile cost against its [`Budget`] ([`DeviceProfile::compile_entry`]): the
/// two bounds the budget sets besides its deadline, as the compile's meter counted them up to its
/// end or its refusal.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompileReport {
    /// The deterministic work units the compile spent (the budget's work bound; the same input
    /// on the same device spends the same).
    pub work_units: u64,
    /// The peak of the byte ledger the compile's live data was charged to (the budget's memory
    /// bound).
    pub ledger_peak: u64,
}

impl CompileReport {
    /// What `m` counted.
    pub(crate) fn of(m: &Meter) -> CompileReport {
        CompileReport {
            work_units: m.work(),
            ledger_peak: m.ledger_peak(),
        }
    }
}

/// The keys of a render pipeline: the pipeline's, and each stage's `FunctionCompileKey`, so the
/// consumer can look up compiled functions before compiling, with the lowering inputs each
/// `Function` stage compiles under, so a miss compiles it with [`Device::compile_function`] and the
/// pipeline takes it as `StageSource::Compiled`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RenderPipelineKeys {
    pub pipeline: crate::cache::PipelineKey,
    pub vertex: FunctionCompileKey,
    pub fragment: Option<FunctionCompileKey>,
    /// The inputs a `Function` vertex stage compiles under: the variant's choices for the vertex
    /// stage and the vertex-fetch projection over the attributes it reads, which only a decode
    /// learns. `compile_function` under them produces [`vertex`](Self::vertex). `None` for a
    /// `Compiled` vertex stage.
    pub vertex_inputs: Option<LoweringInputs>,
    /// The inputs a `Function` fragment stage compiles under (`VariantKey::lowering_inputs` of
    /// the fragment stage, the signed-integer color attachments it writes, and whether the
    /// pipeline is multisampled). `None` for a `Compiled` fragment stage or none.
    pub fragment_inputs: Option<LoweringInputs>,
}

/// The lowering inputs of a render pipeline's `Function` stages alone, without its keys
/// ([`Device::render_stage_inputs`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RenderStageInputs {
    /// As [`RenderPipelineKeys::vertex_inputs`].
    pub vertex: Option<LoweringInputs>,
    /// As [`RenderPipelineKeys::fragment_inputs`], but for its
    /// [`push_base`](LoweringInputs::push_base), which is 0 behind a `Function` vertex stage, for
    /// the caller to set to the compiled one's ([`CompiledFunction::fragment_push_base`]).
    pub fragment: Option<LoweringInputs>,
}

/// A render pipeline's vertex stage as its keys and its fragment stage's inputs read it
/// (`Device::vertex_side`).
struct VertexSide {
    /// The stage's inputs (the defaults for a `Compiled` one, which states none) and what it
    /// writes.
    stage: StageInputs,
    /// Whether it writes the primitive ID's varying, and the varyings it declares wider than it
    /// writes them: a `Function` stage's inputs come from these (`vertex_inputs_from`).
    primitive_id: bool,
    widened: std::collections::BTreeMap<VaryingKey, u8>,
}

impl VertexSide {
    /// The stage's inputs, where `d`'s vertex stage is a `Function`.
    fn inputs_of(self, d: &RenderPipelineDescriptor) -> Option<LoweringInputs> {
        match &d.vertex {
            StageSource::Function(_) => Some(self.stage.inputs),
            StageSource::Compiled(_) => None,
        }
    }
}

/// What the lowering inputs of `d`'s `Function` vertex stage come from under variant `v`.
fn vertex_inputs_from<'a>(
    d: &'a RenderPipelineDescriptor,
    v: &'a VariantKey,
    primitive_id: bool,
    widened: &'a std::collections::BTreeMap<VaryingKey, u8>,
) -> InputsFrom<'a> {
    InputsFrom::Vertex(
        d.vertex_descriptor.as_ref(),
        v,
        d.max_vertex_call_stack_depth,
        primitive_id,
        d.support_indirect_command_buffers,
        widened,
    )
}

/// `keyed` of `d` as `Device::render_pipeline` compiles it under variant `v`: checked, the
/// descriptor OpenGL mode makes of a rasterizing `void` vertex function, its attachments as the
/// private logic operation draws them and with the variant's zeroed colors.
fn with_render_descriptor<T>(
    d: &RenderPipelineDescriptor,
    v: &VariantKey,
    p: &DeviceProfile,
    entries: &StageEntries,
    b: &Budget,
    keyed: impl FnOnce(&RenderPipelineDescriptor) -> Result<T, Error>,
) -> Result<T, Error> {
    use crate::pipeline::private_state;
    private_state::check_render(d)?;
    let unrasterized = private_state::unrasterized_void_vertex(d, entries, &mut Meter::new(b))?;
    let (operated, _) = private_state::logic_operation(unrasterized.as_ref(), p)?;
    let zeroed = with_zeroed_colors(operated.as_ref(), v)?;
    keyed(zeroed.as_ref())
}

impl Device {
    /// The key a compile of `f` under `inp` produces, without decoding: the function's AIR hash and
    /// entry name, its constant values as supplied, this device's profile fingerprint, the
    /// canonical lowering inputs, and its linked functions. An
    /// [`object_payload`](LoweringInputs::object_payload) no larger than the function's own is the
    /// compile's to drop, which only its decode shows: the key given with one is not the compile's,
    /// so give it only where it exceeds the payload the function declares.
    pub fn function_compile_key(
        &self,
        f: &FunctionDescriptor,
        inp: &LoweringInputs,
    ) -> FunctionCompileKey {
        let info = f.function.info();
        // What the compile settles by the stage alone (`given_inputs`).
        let mut given = inp.clone();
        given.open_cl_mode &= info.stage == FunctionStage::Kernel;
        let dynamic = dynamic_order(&f.function, &f.linked, &f.libraries);
        function_key(
            &info.air_hash,
            info.name,
            &f.constants,
            &self.profile_fingerprint(),
            &given,
            (&linked_keys(&f.linked), &dynamic.key()),
        )
    }

    /// The key of render pipeline descriptor `d` on this device for the runtime on
    /// [`Device::from_queries`], without decoding: every field of `d`, each `Function` stage by its
    /// [`Device::function_compile_key`] under the default lowering inputs (its AIR hash, entry
    /// name, constants, linked functions and dynamic libraries), each `Compiled` stage by its key,
    /// with this device's profile fingerprint and
    /// [`SEMANTICS_VERSION`](crate::cache::SEMANTICS_VERSION), the fields written as fixed-width
    /// words rather than in their `Debug` form, so a seen descriptor's key costs no formatting.
    /// Everything a creation asks of `d` before its compile on this device
    /// ([`Device::render_variant_key`] under one variant, the descriptor's linked-use answers, its
    /// reflection) is a function of this key: a consumer may keep those answers under it. The
    /// crate keeps no cache.
    pub fn queried_render_descriptor_key(
        &self,
        d: &RenderPipelineDescriptor,
    ) -> crate::cache::PipelineKey {
        let stage = |s: &StageSource| match s {
            StageSource::Function(f) => (
                0,
                *self
                    .function_compile_key(f, &LoweringInputs::default())
                    .digest(),
            ),
            StageSource::Compiled(c) => (1, *c.key().digest()),
        };
        queried_render_descriptor_key(&self.profile_fingerprint(), d, stage)
    }

    /// Compile `f` under `inp` for this device. The result is keyed by
    /// [`Device::function_compile_key`]; the crate keeps no cache.
    pub fn compile_function(
        &self,
        f: &FunctionDescriptor,
        inp: &LoweringInputs,
        b: &Budget,
    ) -> Result<CompiledFunction, Error> {
        let mut m = Meter::new(b);
        guarded(|| {
            compile_stage(
                &f.function,
                &f.constants,
                (&f.linked, &f.libraries),
                self.profile(),
                InputsFrom::Given(inp),
                &mut m,
            )
        })
    }

    /// [`Device::compile_function`], reading the stage's specialized entry from `entries`: the
    /// one a linked-use question or a key of the same creation made
    /// ([`RenderPipelineDescriptor::fragment_writes_depth_unattached`],
    /// [`Device::render_variant_key`]), else one made there now, so a creation decodes and
    /// specializes each stage once. It compiles and charges what `compile_function` compiles and
    /// charges: an entry the creation already made is charged to `b` what making it charged,
    /// though it is not made again, so a refusal at one of the budget's caps is
    /// `compile_function`'s too.
    pub fn compile_function_from_entries(
        &self,
        f: &FunctionDescriptor,
        inp: &LoweringInputs,
        b: &Budget,
        entries: &StageEntries,
    ) -> Result<CompiledFunction, Error> {
        let mut m = Meter::new(b);
        compile_stage_from(f, self.profile(), InputsFrom::Given(inp), entries, &mut m)
    }

    /// `inp` with its stage-input descriptor narrowed to the `[[stage_in]]` attributes the kernel
    /// `f` reads, which is the form a creation keys its kernel under and compiles it with.
    ///
    /// A kernel fetches one attribute at a time, from that attribute's own entries of the
    /// descriptor alone, so an attribute no instruction of its entry reads reaches no instruction
    /// of the module: a kernel that reads five attributes compiles to one module however a sixth
    /// it never reads is stated. Narrowing the inputs is what gives it one key as well as one
    /// module, so a consumer that keys compiled functions by
    /// [`Device::function_compile_key`] under these inputs compiles the kernel once for the whole
    /// family instead of once a state. The inputs it answers are the ones to give both
    /// [`Device::function_compile_key`] and the compile
    /// ([`Device::compile_function_from_entries`]), as a render creation gives
    /// [`RenderPipelineKeys::vertex_inputs`] to both.
    ///
    /// This narrows the kernel's **compile**, not the descriptor: what a creation reads of the
    /// stage-input descriptor past the fetch reads it whole, so
    /// [`Device::compile_compute_pipeline`] still refuses an attribute whose buffer has no
    /// layout, read or not, [`Device::compute_pipeline_key`] still states every field of it, and
    /// [`ComputePipelineDescriptor::reflection`] still lists a buffer for every set attribute.
    ///
    /// It decodes and specializes the kernel's AIR under `b`, reading the stage's specialized
    /// entry from `entries` (the one a key or check of the same creation made, charged to `b`
    /// what making it charged, else one made there now), so a sweep of states over one kernel
    /// decodes once. Inputs without a stage-input descriptor are their own answer, decoding
    /// nothing.
    ///
    /// Refused by the decode's and the specialization's own errors.
    pub fn kernel_inputs_read(
        &self,
        f: &FunctionDescriptor,
        inp: &LoweringInputs,
        b: &Budget,
        entries: &StageEntries,
    ) -> Result<LoweringInputs, Error> {
        let mut m = Meter::new(b);
        crate::pipeline::compile::kernel_inputs_read(f, inp, entries, &mut m)
    }

    /// Whether the kernel `f` observes its threadgroup partition under `inp`: the answer
    /// [`CompiledFunction::observes_threadgroup_partition`] gives for its compile under the same
    /// inputs, without lowering it. A kernel that does not observe it computes the same in every
    /// partition of its grid into threadgroups; on [`Device::from_queries`]' profile its
    /// partial-threadgroups variant runs its grid in tiles (`RuntimeFact::GridTiles`), while one
    /// that does runs a grid that is not a whole number of threadgroups on that variant at its own
    /// threadgroup size. So a consumer that asks first lowers only the module a creation needs.
    /// `true` for a function that is not a kernel.
    ///
    /// It decodes and specializes the kernel's AIR under `b`, reading the stage's specialized
    /// entry from `entries` (the one a key or check of the same creation made, charged to `b`
    /// what making it charged, else one made there now), and orders it for this device as the
    /// compile does, whose inserted barriers observe the partition.
    ///
    /// Refused by the decode's and the specialization's own errors.
    pub fn kernel_observes_partition(
        &self,
        f: &FunctionDescriptor,
        inp: &LoweringInputs,
        b: &Budget,
        entries: &StageEntries,
    ) -> Result<bool, Error> {
        let mut m = Meter::new(b);
        kernel_observes_partition(f, InputsFrom::Given(inp), entries, &mut m)
    }

    /// The key of the compute pipeline `d` (no decode).
    pub fn compute_pipeline_key(&self, d: &ComputePipelineDescriptor) -> crate::cache::PipelineKey {
        let stage = match &d.kernel {
            StageSource::Function(f) => self.function_compile_key(f, &d.lowering_inputs()),
            StageSource::Compiled(c) => *c.key(),
        };
        pipeline_key(
            b"compute",
            &self.profile_fingerprint(),
            &[stage],
            &compute_fields(d),
        )
    }

    /// Compile the compute pipeline `d` under budget `b`. A `Function` kernel compiles under
    /// `d`'s stage-input descriptor and `maxCallStackDepth`; a `Compiled` kernel whose recursion's
    /// call stack was sized for another depth (`RuntimeFact::CallStackDepth`) is
    /// `InvalidDescriptor(MaxCallStackDepth)`. A stage-input attribute whose buffer has no layout,
    /// read or not, is `InvalidDescriptor(StageInputLayout)`, where Metal stops at an assertion.
    pub fn compile_compute_pipeline(
        &self,
        d: &ComputePipelineDescriptor,
        b: &Budget,
    ) -> Result<ComputePipeline, Error> {
        guarded(|| {
            let inputs = d.lowering_inputs();
            self.compute_pipeline(d, &inputs, &mut Meter::new(b))
        })
    }

    /// Compile the tile render pipeline `d` under budget `b`: its tile function, compiled under the
    /// descriptor's color attachment formats (`LoweringInputs::tile_attachments`, the color index
    /// of each attachment whose format is set), as a compute pipeline that runs one threadgroup per
    /// tile of the render area and stages the attachments it reaches (`lower::access::tile`). The
    /// consumer dispatches it in place of `dispatchThreadsPerTile:` over the pass's tile size and
    /// render area, binding each attachment it reaches (`WriteSource::TileAttachment`). A
    /// `Compiled` tile function must have been compiled under the same formats: one compiled
    /// without tile inputs is `InvalidDescriptor(StageMismatch)`, and one that stages an attachment
    /// the descriptor gives another format, or none (`RuntimeFact::TileAttachmentFormat`), is
    /// `InvalidDescriptor(ColorAttachment)`. A multisampled pass (`raster_sample_count` above 1) is
    /// `Unsupported{TileShading, NotImplemented}`: what its imageblock's samples are is not read.
    /// The tile function's recursion is sized for `d`'s `maxCallStackDepth` as a compute kernel's
    /// is.
    pub fn compile_tile_pipeline(
        &self,
        d: &TileRenderPipelineDescriptor,
        b: &Budget,
    ) -> Result<ComputePipeline, Error> {
        guarded(|| {
            let inputs = tile_inputs(d);
            self.tile_pipeline(d, &inputs, &mut Meter::new(b))
        })
    }

    /// The keys of the render pipeline `d`, with the lowering inputs of each `Function` stage: the
    /// keys of [`Device::compile_render_pipeline`]'s compile. A `Function` vertex stage is decoded,
    /// specialized and selected under `b` (not emitted) to learn the attributes it reads and where
    /// its push fields end, from which the fragment function's start on the floor
    /// (`CompiledFunction::fragment_push_base`); a `Compiled` one states that end. A `Function`
    /// fragment stage is decoded and specialized to learn the colors it writes and reads.
    pub fn render_pipeline_key(
        &self,
        d: &RenderPipelineDescriptor,
        b: &Budget,
    ) -> Result<RenderPipelineKeys, Error> {
        self.render_variant_key(d, &VariantKey::new(), b, &StageEntries::new())
    }

    /// The keys of the render pipeline `d` compiled under variant `v`. Each `Function` stage's
    /// specialized entry is the one `entries` holds, or one made there now: a creation that gave
    /// the same object to its descriptor's checks specializes each stage once.
    pub fn render_variant_key(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        b: &Budget,
        entries: &StageEntries,
    ) -> Result<RenderPipelineKeys, Error> {
        guarded(|| {
            with_render_descriptor(d, v, self.profile(), entries, b, |d| {
                let vertex = self.vertex_side(d, v, b, entries)?;
                let (vertex_key, end) = self.placed_vertex(d, v, b, entries, &vertex)?;
                let fragment_inputs = self.fragment_inputs(d, v, b, entries, (&vertex, end))?;
                let fragment = match (&d.fragment, &fragment_inputs) {
                    (Some(StageSource::Function(f)), Some(inputs)) => {
                        Some(self.function_compile_key(f, inputs))
                    }
                    (Some(StageSource::Compiled(c)), _) => Some(*c.key()),
                    _ => None,
                };
                let stages: Vec<FunctionCompileKey> =
                    std::iter::once(vertex_key).chain(fragment).collect();
                Ok(RenderPipelineKeys {
                    pipeline: pipeline_key(
                        b"render",
                        &self.profile_fingerprint(),
                        &stages,
                        &(render_fields(d) + &variant_fields(v)),
                    ),
                    vertex: vertex_key,
                    fragment,
                    vertex_inputs: vertex.inputs_of(d),
                    fragment_inputs,
                })
            })
        })
    }

    /// The lowering inputs of the `Function` stages of the render pipeline `d` compiled under
    /// variant `v`: those [`Device::render_variant_key`] hands out, for a caller that compiles the
    /// vertex function before the fragment function and keys on neither. No key is made and the
    /// vertex function is not selected, so the fragment inputs'
    /// [`push_base`](LoweringInputs::push_base) is 0 behind a `Function` vertex stage and the
    /// caller sets it to the compiled one's
    /// ([`CompiledFunction::fragment_push_base`]); behind a `Compiled` one it is that stage's. Where
    /// the pipeline's private masks drop a sample the fragment function is compiled once to learn
    /// how they apply, and the vertex function selected for that compile, as the keys do: the base
    /// is then the selection's.
    pub fn render_stage_inputs(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        b: &Budget,
        entries: &StageEntries,
    ) -> Result<RenderStageInputs, Error> {
        guarded(|| {
            with_render_descriptor(d, v, self.profile(), entries, b, |d| {
                let vertex = self.vertex_side(d, v, b, entries)?;
                let masked = matches!(d.fragment, Some(StageSource::Function(_)))
                    && crate::pipeline::private_state::applied_masks(d).is_some();
                let end = match masked || matches!(d.vertex, StageSource::Compiled(_)) {
                    true => self.placed_vertex(d, v, b, entries, &vertex)?.1,
                    false => 0,
                };
                Ok(RenderStageInputs {
                    fragment: self.fragment_inputs(d, v, b, entries, (&vertex, end))?,
                    vertex: vertex.inputs_of(d),
                })
            })
        })
    }

    /// The vertex stage of `d`, a descriptor [`with_render_descriptor`] made, for its pipeline's
    /// keys and its fragment stage's inputs: a `Function` one decoded and specialized.
    fn vertex_side(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        b: &Budget,
        entries: &StageEntries,
    ) -> Result<VertexSide, Error> {
        let p = self.profile();
        let f = match &d.vertex {
            StageSource::Function(f) => f,
            StageSource::Compiled(c) => {
                return Ok(VertexSide {
                    stage: StageInputs {
                        inputs: LoweringInputs::default(),
                        writes: raw_indices_written(c.artifact()),
                        varyings: varyings_written(c.artifact()),
                        uniform: uniform_written(c.artifact()),
                    },
                    primitive_id: false,
                    widened: Default::default(),
                })
            }
        };
        // The vertex function writes the primitive ID a fragment function reads from its
        // varying, on a device without a fragment `PrimitiveId` and behind a
        // post-tessellation vertex function.
        let primitive_id = match primitive_id_varying_on(p) || post_tessellation(&d.vertex) {
            true => reads_primitive_id_varying(
                d.fragment.as_ref(),
                d.max_fragment_call_stack_depth,
                entries,
                &mut Meter::new(b),
            )?,
            false => false,
        };
        // The varyings the vertex function writes narrower than the fragment function reads
        // them, which it declares wider (`render_pipeline`).
        let widened = widened_for(d, entries, &mut Meter::new(b))?;
        let from = vertex_inputs_from(d, v, primitive_id, &widened);
        let stage = stage_inputs(f, p, from, entries, &mut Meter::new(b))?;
        Ok(VertexSide {
            stage,
            primitive_id,
            widened,
        })
    }

    /// The key of `d`'s vertex stage ([`vertex_side`](Self::vertex_side)), and where a fragment
    /// function's push fields start behind it: a `Function` one selected for it, once for its key
    /// in `entries`, a `Compiled` one's own.
    fn placed_vertex(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        b: &Budget,
        entries: &StageEntries,
        vertex: &VertexSide,
    ) -> Result<(FunctionCompileKey, u32), Error> {
        let f = match &d.vertex {
            StageSource::Function(f) => f,
            StageSource::Compiled(c) => return Ok((*c.key(), c.fragment_push_base())),
        };
        let inputs = &vertex.stage.inputs;
        let key = self.function_compile_key(f, inputs);
        // The fragment function's push fields follow the vertex function's on the
        // floor, as `render_pipeline` compiles them. Key on the pre-elision
        // fixed-function stepped attributes too so budget replay matches whichever
        // descriptor ran first without missing on unread or pulled attributes.
        let stepped: Vec<u32> = inputs
            .vertex_fetch
            .as_ref()
            .zip(d.vertex_descriptor.as_ref())
            .map(|(projection, vd)| {
                projection
                    .attributes
                    .iter()
                    .filter(|(_, f)| {
                        use crate::pipeline::lower_inputs::VertexFetch;
                        matches!(
                            f,
                            VertexFetch::FixedFunction | VertexFetch::SignedFixedFunction
                        )
                    })
                    .filter(|(idx, _)| {
                        vd.attributes
                            .get(idx)
                            .and_then(|attr| vd.layouts.get(&attr.buffer_index))
                            .is_some_and(|l| {
                                matches!(
                                    l.step_function,
                                    crate::metal::VertexStepFunction::PerInstance
                                        | crate::metal::VertexStepFunction::Constant
                                )
                            })
                    })
                    .map(|(&idx, _)| idx)
                    .collect()
            })
            .unwrap_or_default();
        let from = vertex_inputs_from(d, v, vertex.primitive_id, &vertex.widened);
        let end = entries.push_end(key, &stepped, &mut Meter::new(b), |m| {
            vertex_push_end(f, self.profile(), from, entries, m)
        })?;
        Ok((key, end))
    }

    /// The lowering inputs of `d`'s fragment stage behind `vertex` and its push end `push_base`;
    /// `None` for a `Compiled` one or none. Every fragment function is decoded, to learn which
    /// colors it writes that the pipeline has no attachment for, as `compile_render_pipeline` and a
    /// mesh pipeline's fragment learn them; and so which signed-integer attachments it writes, and
    /// whether it reads the `[[viewport_array_index]]` or `[[render_target_array_index]]` its
    /// vertex function writes.
    fn fragment_inputs(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        b: &Budget,
        entries: &StageEntries,
        (vertex, push_base): (&VertexSide, u32),
    ) -> Result<Option<LoweringInputs>, Error> {
        let Some(source @ StageSource::Function(f)) = &d.fragment else {
            return Ok(None);
        };
        let behind = |pass| {
            InputsFrom::Fragment(
                pass,
                v,
                vertex.stage.writes,
                &NO_PRIMITIVE_VARYINGS,
                Some(&vertex.stage.varyings),
                &vertex.stage.uniform,
            )
        };
        let mut pass: FragmentPass<'_> = d.into();
        pass.push_base = push_base;
        // Whether the function applies the private masks itself shows only in its
        // module, so a pipeline whose masks drop a sample lowers it once.
        if crate::pipeline::private_state::applied_masks(d).is_some() {
            let compiled =
                self.fragment_stage(source, behind(pass), Some(entries), &mut Meter::new(b))?;
            pass.sample_mask =
                crate::pipeline::private_state::shader_sample_mask(d, compiled.artifact());
        }
        stage_inputs(f, self.profile(), behind(pass), entries, &mut Meter::new(b))
            .map(|stage| Some(stage.inputs))
    }

    /// Compile the render pipeline `d` under budget `b`. A vertex attribute whose buffer has no
    /// layout, read by the vertex function or not, is `InvalidDescriptor(VertexLayout)`, where
    /// Metal stops at an assertion. Each stage's recursion is sized for `d`'s
    /// `maxVertexCallStackDepth` or `maxFragmentCallStackDepth`, as a compute kernel's is for its
    /// pipeline's; a `Compiled` stage sized for another depth is
    /// `InvalidDescriptor(MaxCallStackDepth)`. Under `PrivateRenderState::open_gl_mode_enabled`, a
    /// rasterizing pipeline whose vertex function returns `void` compiles as the descriptor with
    /// rasterization disabled and no fragment function, which Metal's state of it draws as: the
    /// vertex function runs and nothing rasterizes. Without the mode it is
    /// `InvalidDescriptor(RasterizedVoidVertex)`, as Metal refuses it.
    pub fn compile_render_pipeline(
        &self,
        d: &RenderPipelineDescriptor,
        b: &Budget,
    ) -> Result<RenderPipeline, Error> {
        guarded(|| self.render_pipeline(d, &VariantKey::new(), &mut Meter::new(b))).map_err(|e| {
            e.naming_attachment_format(|a| {
                attachment_format(&d.color_attachments, d.depth_format, d.stencil_format, a)
            })
        })
    }

    /// Compile the mesh render pipeline `d` under budget `b`: its object function (when it has one)
    /// as it compiles alone, its mesh function as it compiles alone but for a payload that holds
    /// at least the object function's (`LoweringInputs::object_payload`), and its fragment
    /// function for the mesh function's primitive outputs (`LoweringInputs::primitive_varyings`),
    /// its raw render target slice and viewport indices and the pipeline's attachments, as a
    /// render pipeline's. The
    /// result is a [`RenderPipeline`] whose stages are the object stage (`TASK_EXT`), the mesh
    /// stage (`MESH_EXT`) and the fragment stage, a pipeline without an object function's first
    /// stage the launcher link adds in its place (a task stage of one invocation that emits the
    /// grid whose counts its draw's `PushField::GroupCountsAddress` points at, within Metal's and
    /// the device's mesh limits; `link::mesh::Launcher`): it has no vertex input and no input assembly (its
    /// `GraphicsState::topology` is unused), and Metal's draws of it are `drawMeshThreadgroups` and
    /// `drawMeshThreads`. A device without `VK_EXT_mesh_shader`, `taskShader`, `meshShader` and
    /// `multiDrawIndirect`, all enabled together, refuses it, with or
    /// without an object function (`Unsupported{MeshShading}` naming the missing ones). A `Compiled`
    /// stage must
    /// have been compiled under the same inputs and Metal's call stack depth of 1.
    pub fn compile_mesh_pipeline(
        &self,
        d: &MeshPipelineDescriptor,
        b: &Budget,
    ) -> Result<RenderPipeline, Error> {
        guarded(|| self.mesh_pipeline(d, &VariantKey::new(), &mut Meter::new(b))).map_err(|e| {
            e.naming_attachment_format(|a| {
                attachment_format(&d.color_attachments, d.depth_format, d.stencil_format, a)
            })
        })
    }

    /// [`Device::compile_mesh_pipeline`] of `d` under the variant `v` (`VariantKey::new()` there),
    /// with the caller's meter.
    pub(crate) fn mesh_pipeline(
        &self,
        d: &MeshPipelineDescriptor,
        v: &VariantKey,
        m: &mut Meter,
    ) -> Result<RenderPipeline, Error> {
        // A mesh draw's plan zeroes and drops no color.
        if !v.zeroed_colors.is_empty() || !v.dropped_colors.is_empty() {
            return Err(invariant("a mesh variant zeroing or dropping colors"));
        }
        check_mesh_fields(d)?;
        let p = self.profile();
        // `payloadMemoryLength`: bytes past the object function's payload type widen its arena
        // (`LoweringInputs::object_payload`).
        let payload_length = d.payload_memory_length.filter(|&bytes| bytes > 0);
        let object = match &d.object {
            Some(o) => {
                let mut inputs = v.lowering_inputs(Stage::Object);
                inputs.object_payload = payload_length;
                Some(self.stage(o, InputsFrom::Given(&inputs), m)?)
            }
            None => None,
        };
        // The mesh function reads its payload within the object function's
        // (`LoweringInputs::object_payload`), or the descriptor's length without one.
        let mut mesh_inputs = v.lowering_inputs(Stage::Mesh);
        mesh_inputs.object_payload = match &object {
            Some(o) => o.artifact().interface.payload,
            None => payload_length,
        };
        let mesh = self.stage(&d.mesh, InputsFrom::Given(&mesh_inputs), m)?;
        check_function_maxima(d, object.as_ref(), &mesh)?;
        // A stage compiled on its own holds the descriptor's length only where it was compiled
        // under it.
        if let Some(bytes) = payload_length {
            let first = object.as_ref().unwrap_or(&mesh).artifact();
            let arena = crate::memory::arena::payload_bytes(u64::from(bytes));
            if first
                .interface
                .payload
                .is_some_and(|held| u64::from(held) < arena)
            {
                return Err(Error::NeedsInput(RuntimeInput::ObjectPayload));
            }
        }
        let written = raw_indices_written(mesh.artifact());
        let primitive = primitive_varyings_written(mesh.artifact());
        let varyings = varyings_written(mesh.artifact());
        let fragment = match &d.fragment {
            Some(f) => {
                let inputs = InputsFrom::Fragment(
                    d.into(),
                    v,
                    written,
                    &primitive,
                    Some(&varyings),
                    &NO_PRIMITIVE_VARYINGS,
                );
                Some(self.stage(f, inputs, m)?)
            }
            None => None,
        };
        refuse_stencil_bits(fragment.as_ref())?;
        let compiled: Vec<&CompiledFunction> = object
            .iter()
            .chain(std::iter::once(&mesh))
            .chain(&fragment)
            .collect();
        for c in &compiled {
            check_call_stack(c.artifact(), 1)?;
        }
        let artifacts: Vec<&FunctionArtifact> = compiled.iter().map(|c| c.artifact()).collect();
        let linked = link(&artifacts, &LinkInputs::mesh(d), p)?;
        let mut stages = Vec::with_capacity(compiled.len() + 1);
        for (i, c) in compiled.iter().enumerate() {
            stages.push(stage_module(c, &linked, i)?);
        }
        note_sample_position(d.into(), &artifacts, &mut stages);
        note_device_runs(d.into(), &artifacts, &mut stages);
        let keys: Vec<FunctionCompileKey> = artifacts.iter().map(|a| a.key).collect();
        let mut requirements = mesh.artifact().requirements.clone();
        for a in artifacts
            .iter()
            .filter(|a| a.interface.stage != Stage::Mesh)
        {
            requirements = p.union_requirements(&requirements, &a.requirements);
        }
        // A pipeline without an object function draws through its launcher, the first stage.
        if let Some(launcher) = &linked.launcher {
            let (module, r) = launcher.stage(&linked, p, m)?;
            requirements = p.union_requirements(&requirements, &r);
            stages.insert(0, module);
        }
        let dependencies = dependencies(&artifacts, self);
        let (mut graphics, requirements) =
            graphics_requirements(requirements, &linked, &artifacts, p)?;
        graphics.max_total_threads_per_object_threadgroup = object.as_ref().map(|o| {
            let required = d.required_threads_per_object_threadgroup;
            stated_threads(required, d.max_total_threads_per_object_threadgroup, o)
        });
        graphics.max_total_threads_per_mesh_threadgroup = Some(stated_threads(
            d.required_threads_per_mesh_threadgroup,
            d.max_total_threads_per_mesh_threadgroup,
            &mesh,
        ));
        let profile = self.profile_fingerprint();
        Ok(RenderPipeline {
            key: pipeline_key(
                b"mesh",
                &profile,
                &keys,
                &(mesh_fields(d) + &variant_fields(v)),
            ),
            profile,
            stages,
            layout: linked.layout,
            vertex_input: linked.vertex_input,
            graphics,
            dependencies,
            interface: linked.interface,
            requirements,
            variant_bits: artifacts.iter().fold(0, |bits, a| bits | a.variant_bits),
        })
    }

    /// [`Device::stage`] of a render pipeline's fragment stage `src`, reading a `Function`
    /// stage's specialized entry from `entries` where the pipeline made one there
    /// (`reads_primitive_id_varying`).
    fn fragment_stage(
        &self,
        src: &StageSource,
        inputs: InputsFrom<'_>,
        entries: Option<&StageEntries>,
        m: &mut Meter,
    ) -> Result<CompiledFunction, Error> {
        match (src, entries) {
            (StageSource::Function(fd), Some(e)) => {
                compile_stage_from(fd, self.profile(), inputs, e, m)
            }
            _ => self.stage(src, inputs, m),
        }
    }

    /// A stage from its source: compiled now under `inputs`, or taken as compiled (link and
    /// relocate only) when it was compiled for this device's profile.
    fn stage(
        &self,
        src: &StageSource,
        inputs: InputsFrom<'_>,
        m: &mut Meter,
    ) -> Result<CompiledFunction, Error> {
        match src {
            StageSource::Function(f) => compile_stage(
                &f.function,
                &f.constants,
                (&f.linked, &f.libraries),
                self.profile(),
                inputs,
                m,
            ),
            StageSource::Compiled(c) => {
                if c.artifact().profile != self.profile_fingerprint() {
                    return Err(Error::InvalidDescriptor(
                        DescriptorError::ForeignCompiledFunction,
                    ));
                }
                Ok(c.clone())
            }
        }
    }

    /// [`Device::compile_compute_pipeline`] with the caller's meter (tests count its work),
    /// a `Function` kernel compiled under `inputs` (`d`'s own, `kernel_inputs`).
    pub(crate) fn compute_pipeline(
        &self,
        d: &ComputePipelineDescriptor,
        inputs: &LoweringInputs,
        m: &mut Meter,
    ) -> Result<ComputePipeline, Error> {
        let p = self.profile();
        // Any attribute whose buffer has no layout, read or not, stops Metal.
        if let Some(stage_input) = &d.stage_input {
            stage_input.check_layouts()?;
        }
        let kernel = self.stage(&d.kernel, InputsFrom::Given(inputs), m)?;
        let a = kernel.artifact();
        check_compute_maxima(d, a)?;
        check_stage_in(a, d)?;
        check_call_stack(a, d.max_call_stack_depth)?;
        check_open_cl_mode(a, d.open_cl_mode_enabled)?;
        let linked = link(&[a], &LinkInputs::compute(), p)?;
        let stage = stage_module(&kernel, &linked, 0)?;
        let profile = self.profile_fingerprint();
        let key = pipeline_key(b"compute", &profile, &[a.key], &compute_fields(d));
        let metal_info = self.metal_info(
            &kernel,
            d.max_total_threads_per_threadgroup,
            d.support_indirect_command_buffers,
        );
        Ok(ComputePipeline {
            key,
            profile,
            stage,
            layout: linked.layout,
            dependencies: dependencies(&[a], self),
            interface: linked.interface,
            metal_info,
            requirements: a.requirements.clone(),
            variant_bits: a.variant_bits,
        })
    }

    /// [`Device::compile_tile_pipeline`] with the caller's meter, a `Function` tile function
    /// compiled under `inputs` (`d`'s own, `tile_inputs`).
    pub(crate) fn tile_pipeline(
        &self,
        d: &TileRenderPipelineDescriptor,
        inputs: &LoweringInputs,
        m: &mut Meter,
    ) -> Result<ComputePipeline, Error> {
        if d.raster_sample_count > 1 {
            return Err(Unsupported::not_implemented(Feature::TileShading).into());
        }
        let p = self.profile();
        let kernel = self.stage(&d.tile, InputsFrom::Given(inputs), m)?;
        let a = kernel.artifact();
        if a.interface.stage != Stage::Kernel || !a.facts.contains(&RuntimeFact::TileFunction) {
            return Err(Error::InvalidDescriptor(DescriptorError::StageMismatch {
                expected: Stage::Kernel,
                found: a.interface.stage,
            }));
        }
        check_tile_formats(a, d)?;
        check_tile_threadgroup(a, d)?;
        check_call_stack(a, d.max_call_stack_depth)?;
        let linked = link(&[a], &LinkInputs::compute(), p)?;
        let stage = stage_module(&kernel, &linked, 0)?;
        let profile = self.profile_fingerprint();
        let key = pipeline_key(b"tile", &profile, &[a.key], &tile_fields(d));
        let max_threads = d
            .max_total_threads_per_threadgroup
            .filter(|&n| n > 0)
            .map_or(TILE_MAX_THREADS, |n| n.min(TILE_MAX_THREADS));
        let mut metal_info = self.metal_info(&kernel, Some(max_threads), false);
        metal_info.max_total_threads_per_threadgroup =
            tile_threads_within(metal_info.max_total_threads_per_threadgroup);
        metal_info.metal_max_total_threads_per_threadgroup =
            tile_threads_within(metal_info.metal_max_total_threads_per_threadgroup);
        Ok(ComputePipeline {
            key,
            profile,
            stage,
            layout: linked.layout,
            dependencies: dependencies(&[a], self),
            interface: linked.interface,
            metal_info,
            requirements: a.requirements.clone(),
            variant_bits: a.variant_bits,
        })
    }

    /// Compile the render pipeline `d` under the variant `v` and budget `b`: the crate's tests'
    /// compile of a variant ([`Device::compile_render_pipeline`] compiles under `VariantKey::new()`).
    #[cfg(test)]
    pub(crate) fn compile_render_variant(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        b: &Budget,
    ) -> Result<RenderPipeline, Error> {
        guarded(|| self.render_pipeline(d, v, &mut Meter::new(b)))
    }

    /// The render pipeline `d` compiled under the variant `v` with the caller's meter
    /// ([`Device::compile_render_pipeline`] under `VariantKey::new()`).
    pub(crate) fn render_pipeline(
        &self,
        d: &RenderPipelineDescriptor,
        v: &VariantKey,
        m: &mut Meter,
    ) -> Result<RenderPipeline, Error> {
        crate::pipeline::private_state::check_render(d)?;
        let p = self.profile();
        // Under OpenGL mode a rasterizing state whose vertex function returns `void` is made as
        // the descriptor with rasterization disabled and no fragment function, decided before
        // anything compiles, as the keys decide it (`render_variant_key`).
        let unrasterized =
            crate::pipeline::private_state::unrasterized_void_vertex(d, &StageEntries::new(), m)?;
        let d = unrasterized.as_ref();
        // The attachments as the private logic operation draws them: its normalized and integer
        // attachments unblended (unwritten under a no-op), and Vulkan's operation where one is
        // needed.
        let (operated, logic) = crate::pipeline::private_state::logic_operation(d, p)?;
        let d = operated.as_ref();
        let zeroed = with_zeroed_colors(d, v)?;
        let d = zeroed.as_ref();
        let pass = || FragmentPass::from(d);
        // On a device without a fragment `PrimitiveId`, and behind a post-tessellation vertex
        // function, whether the vertex function writes the primitive ID's varying: the fragment
        // entry specialized for that is the one its compile reads.
        let entries =
            (primitive_id_varying_on(p) || post_tessellation(&d.vertex)).then(StageEntries::new);
        let primitive_id = match &entries {
            Some(e) => reads_primitive_id_varying(
                d.fragment.as_ref(),
                d.max_fragment_call_stack_depth,
                e,
                m,
            )?,
            None => false,
        };
        let mut vertex = self.stage(
            &d.vertex,
            InputsFrom::Vertex(
                d.vertex_descriptor.as_ref(),
                v,
                d.max_vertex_call_stack_depth,
                primitive_id,
                d.support_indirect_command_buffers,
                &NO_WIDENED_VARYINGS,
            ),
            m,
        )?;
        // Behind a vertex function whose module states `agx.allow_mismatched_component_counts`
        // as 1, the varyings it writes narrower than the fragment function reads them, which it
        // compiles again declaring wider (`LoweringInputs::widened_varyings`), decided from the
        // two entries alone.
        if vertex.artifact().interface.io.mismatched_component_counts {
            let own;
            let e = match &entries {
                Some(e) => e,
                None => {
                    own = StageEntries::new();
                    &own
                }
            };
            let widened = widened_for(d, e, m)?;
            if !widened.is_empty() {
                let inputs = InputsFrom::Vertex(
                    d.vertex_descriptor.as_ref(),
                    v,
                    d.max_vertex_call_stack_depth,
                    primitive_id,
                    d.support_indirect_command_buffers,
                    &widened,
                );
                vertex = self.stage(&d.vertex, inputs, m)?;
            }
        }
        check_call_stack(vertex.artifact(), d.max_vertex_call_stack_depth)?;
        // On the floor the fragment function's push fields follow the vertex function's.
        let base = vertex.fragment_push_base();
        let pass = || FragmentPass {
            push_base: base,
            ..pass()
        };
        let written = raw_indices_written(vertex.artifact());
        let varyings = varyings_written(vertex.artifact());
        let uniform = uniform_written(vertex.artifact());
        let fragment = match &d.fragment {
            Some(f @ StageSource::Function(_)) => {
                let inputs = InputsFrom::Fragment(
                    pass(),
                    v,
                    written,
                    &NO_PRIMITIVE_VARYINGS,
                    Some(&varyings),
                    &uniform,
                );
                let compiled = self.fragment_stage(f, inputs, entries.as_ref(), m)?;
                // Compiled again applying the private masks itself where they differ between
                // a quad's pixels, or where it could tell Vulkan's mask from Metal's.
                match crate::pipeline::private_state::shader_sample_mask(d, compiled.artifact()) {
                    Some(mask) => {
                        let mut masked = pass();
                        masked.sample_mask = Some(mask);
                        let inputs = InputsFrom::Fragment(
                            masked,
                            v,
                            written,
                            &NO_PRIMITIVE_VARYINGS,
                            Some(&varyings),
                            &uniform,
                        );
                        Some(self.fragment_stage(f, inputs, entries.as_ref(), m)?)
                    }
                    None => Some(compiled),
                }
            }
            Some(f) => {
                let inputs = InputsFrom::Fragment(
                    pass(),
                    v,
                    written,
                    &NO_PRIMITIVE_VARYINGS,
                    Some(&varyings),
                    &uniform,
                );
                Some(self.stage(f, inputs, m)?)
            }
            None => None,
        };
        if let Some(f) = &fragment {
            check_call_stack(f.artifact(), d.max_fragment_call_stack_depth)?;
        }
        if d.support_indirect_command_buffers {
            refuse_stencil_bits(fragment.as_ref())?;
        }
        let compiled: Vec<&CompiledFunction> = std::iter::once(&vertex).chain(&fragment).collect();
        let artifacts: Vec<&FunctionArtifact> = compiled.iter().map(|c| c.artifact()).collect();
        // A vertex function lowered apart under `VariantKey::pulled_attributes` links as it was
        // lowered.
        let mut linked_as = v.clone();
        linked_as.pulled_attributes |= matches!(d.vertex, StageSource::Compiled(_))
            && pulls_every_attribute(vertex.artifact());
        let linked = link(&artifacts, &LinkInputs::render_variant(d, &linked_as), p)?;
        let mut stages = Vec::with_capacity(compiled.len());
        for (i, c) in compiled.iter().enumerate() {
            stages.push(stage_module(c, &linked, i)?);
        }
        note_sample_position(pass(), &artifacts, &mut stages);
        note_device_runs(pass(), &artifacts, &mut stages);
        let keys: Vec<FunctionCompileKey> = artifacts.iter().map(|a| a.key).collect();
        let mut requirements = vertex.artifact().requirements.clone();
        for a in artifacts.iter().skip(1) {
            requirements = p.union_requirements(&requirements, &a.requirements);
        }
        // A tessellation pipeline's synthesized vertex and control stages come first.
        if let Some(c) = &linked.control {
            note_evaluation_stage(c, &mut stages);
            let synthesized = synthesized_stages(c, &linked, p, m)?;
            let mut all = Vec::with_capacity(synthesized.len() + stages.len());
            for (module, r) in synthesized {
                requirements = p.union_requirements(&requirements, &r);
                all.push(module);
            }
            all.extend(stages);
            stages = all;
        }
        // A variant that draws its lines as bands: the band's control and evaluation stages,
        // right after the vertex stage.
        if let Some(band) = &linked.band {
            let at = stages
                .iter()
                .position(|s| s.stage == vk::ShaderStage::VERTEX)
                .map_or(0, |i| i + 1);
            let mut added = Vec::with_capacity(2);
            for (module, r) in band.stages(&linked, p, m)? {
                requirements = p.union_requirements(&requirements, &r);
                added.push(module);
            }
            stages.splice(at..at, added);
        }
        let dependencies = dependencies(&artifacts, self);
        let (mut graphics, requirements) =
            graphics_requirements(requirements, &linked, &artifacts, p)?;
        graphics.sample_mask = crate::pipeline::private_state::sample_mask(
            d,
            fragment.as_ref().map(|f| f.artifact()),
        )?;
        crate::pipeline::private_state::alpha_tested(d, fragment.as_ref().map(|f| f.artifact()))?;
        crate::pipeline::private_state::depth_compares_clamped(
            d,
            fragment.as_ref().map(|f| f.artifact()),
        )?;
        graphics.logic_op = logic;
        crate::pipeline::private_state::note_vulkan_codes(d, &graphics, &mut stages);
        crate::pipeline::private_state::note_tile_store(d, &mut stages);
        let mut requirements = requirements;
        if logic.is_some() {
            requirements.features.insert(VkFeature::LogicOp);
        }
        let profile = self.profile_fingerprint();
        Ok(RenderPipeline {
            key: pipeline_key(
                b"render",
                &profile,
                &keys,
                &(render_fields(d) + &variant_fields(v)),
            ),
            profile,
            stages,
            layout: linked.layout,
            vertex_input: linked.vertex_input,
            graphics,
            dependencies,
            interface: linked.interface,
            requirements,
            variant_bits: artifacts.iter().fold(0, |bits, a| bits | a.variant_bits),
        })
    }

    /// Answers to Metal's per-pipeline compute queries, under the descriptor's
    /// `maxTotalThreadsPerThreadgroup` (`max_threads`) and `supportIndirectCommandBuffers`
    /// (`icb`).
    fn metal_info(
        &self,
        kernel: &CompiledFunction,
        max_threads: Option<u32>,
        icb: bool,
    ) -> ComputePipelineMetalInfo {
        let f = self.profile().fields();
        let c = kernel.artifact();
        let mut max = self.metal_properties().max_total_threads_per_threadgroup;
        if c.kernel.flat_local_size {
            // The flattened tiers put the whole local size on X.
            max = max.min(f.limits.max_compute_work_group_size[0]);
            if let Some(s) = c.subgroup.size {
                max = max.min(f.subgroup.max_compute_workgroup_subgroups.saturating_mul(s));
            }
        }
        // Emulated simdgroups take `bytes_per_simdgroup` of threadgroup memory per simdgroup beside
        // the declared arena: at most as many threads as whole simdgroups fit.
        let emulation = c.facts.iter().find_map(|fact| match *fact {
            RuntimeFact::SimdgroupEmulation {
                bytes_per_simdgroup,
                arena,
            } => Some((u64::from(bytes_per_simdgroup.max(1)), arena_bytes(arena, 0))),
            _ => None,
        });
        if let Some((per_simdgroup, fixed)) = emulation {
            let free = u64::from(f.limits.max_compute_shared_memory_size).saturating_sub(fixed);
            let groups = free / per_simdgroup;
            max = max.min(u32::try_from(groups.saturating_mul(32)).unwrap_or(u32::MAX));
        }
        // Metal's own answer: Apple's 1024 under the same caps, without the device's limits. A
        // required work-group size caps both at its threads (64 for `reqd_work_group_size(64, 1,
        // 1)` on the M3 Max, macOS 27.0.1).
        let required = c
            .kernel
            .work_group_size
            .map(|[x, y, z]| x.saturating_mul(y).saturating_mul(z));
        let mut metal = METAL_MAX_THREADS;
        for cap in [c.kernel.max_total_threads, required, max_threads]
            .into_iter()
            .flatten()
            // Metal's 0 is "the device maximum".
            .filter(|&n| n > 0)
        {
            max = max.min(cap);
            metal = metal.min(cap);
        }
        // The static part of Metal's own layout, as Metal reports it: neither the emulated
        // simdgroups' scratch nor a predicated walk's vote word, which are ours
        // (`RuntimeFact::SimdgroupEmulation`, `RuntimeFact::PredicationVote`).
        // Metal reports it rounded up to 16 bytes, its threadgroup memory's granularity
        // (`threadgroup uint a[256]; threadgroup uint b;` answers 1040, not 1028, on the M3 Max,
        // macOS 27.0.1).
        let static_bytes = c.kernel.static_threadgroup_bytes.saturating_add(15) & !15;
        ComputePipelineMetalInfo {
            max_total_threads_per_threadgroup: max,
            thread_execution_width: self.metal_properties().thread_execution_width,
            static_threadgroup_memory_length: u32::try_from(static_bytes).unwrap_or(u32::MAX),
            support_indirect_command_buffers: icb,
            metal_max_total_threads_per_threadgroup: metal,
        }
    }
}

/// The pixel format of attachment `a` of a render or mesh pipeline of `colors`, `depth` and
/// `stencil`: what a refusal tied to it names ([`Unsupported::naming_attachment_format`]).
fn attachment_format(
    colors: &[Option<ColorAttachmentDescriptor>],
    depth: Option<PixelFormat>,
    stencil: Option<PixelFormat>,
    a: Attachment,
) -> Option<PixelFormat> {
    match a {
        Attachment::Color(index) => (colors.get(index as usize))
            .and_then(Option::as_ref)
            .map(|c| c.pixel_format),
        Attachment::Depth => depth,
        Attachment::Stencil => stencil,
        _ => None,
    }
}

/// A render or mesh render pipeline's graphics state, and its stages' `requirements` with what
/// that state adds.
fn graphics_requirements(
    mut requirements: Requirements,
    linked: &Linked,
    artifacts: &[&FunctionArtifact],
    p: &DeviceProfile,
) -> Result<(GraphicsState, Requirements), Error> {
    let graphics = linked
        .graphics
        .clone()
        .ok_or_else(|| invariant("link of a render pipeline without graphics state"))?;
    // Its dynamic states need their features (extended dynamic state).
    requirements
        .features
        .extend(graphics.dynamic_state_features()?);
    // Its color blend state: attachments that blend differently, dual-source blending.
    requirements
        .features
        .extend(graphics.color_blend_features());
    // Its sample shading.
    requirements
        .features
        .extend(graphics.multisample_features());
    // Its sample count against the attachments' sample counts.
    requirements
        .properties
        .extend(graphics.sample_count_properties(&p.fields().enabled.properties)?);
    // The portability subset's features it relies on, named only where the device has them: where
    // the subset withholds one, link refused or pulled what it would allow (and the binder pulls a
    // per-bind stride that does not cover its attributes), and a device without the subset
    // withholds nothing.
    let enabled = &p.fields().enabled;
    let relies = |feature| {
        enabled
            .extensions
            .contains(&VkExtension::KhrPortabilitySubset)
            && !enabled.portability_withholds(feature)
    };
    let constant_alpha = graphics
        .color_blend_attachments()
        .iter()
        .filter_map(|&(_, blend)| blend)
        .any(|b| b.constant_alpha_color());
    if constant_alpha && relies(VkFeature::ConstantAlphaColorBlendFactors) {
        requirements
            .features
            .insert(VkFeature::ConstantAlphaColorBlendFactors);
    }
    if linked.vertex_input.may_access_beyond_stride()
        && relies(VkFeature::VertexAttributeAccessBeyondStride)
    {
        requirements
            .features
            .insert(VkFeature::VertexAttributeAccessBeyondStride);
    }
    // A multiview pipeline needs `multiview` and its view count whether or not a stage reads the
    // view index; the binder draws more amplifications than the device has views one at a time, so
    // the views it needs are at most those.
    // A mesh pipeline draws no amplification as a view: its draws of more than one amplification
    // are refused at the draw (`bind::graphics`), and one draws without multiview.
    let mesh = artifacts.iter().any(|a| a.interface.stage == Stage::Mesh);
    let views = graphics
        .max_vertex_amplification_count
        .min(p.fields().limits.max_multiview_view_count.max(1));
    if views > 1 && !mesh {
        requirements.features.insert(VkFeature::Multiview);
        if linked.control.is_some() {
            requirements
                .features
                .insert(VkFeature::MultiviewTessellationShader);
        }
        let needed = requirements
            .limits
            .entry(VkLimit::MaxMultiviewViewCount)
            .or_insert(0);
        *needed = (*needed).max(u64::from(views));
    }
    Ok((graphics, requirements))
}

/// `d` as variant `v` compiles it: with each color of `v.zeroed_colors`, which `d` has no
/// attachment at, added in its pixel format, every channel written and blending off, so link
/// gives the attachment the zero the fragment function writes to it
/// (`LoweringInputs::zeroed_colors`). `d` itself where `v` zeroes none. A key zeroing a color `d`
/// has, or zeroing any where `d` has no fragment function, is no plan's (an invariant).
fn with_zeroed_colors<'a>(
    d: &'a RenderPipelineDescriptor,
    v: &VariantKey,
) -> Result<std::borrow::Cow<'a, RenderPipelineDescriptor>, Error> {
    if v.zeroed_colors.is_empty() {
        return Ok(std::borrow::Cow::Borrowed(d));
    }
    if d.fragment.is_none() {
        return Err(invariant(
            "a variant zeroing colors of a pipeline without a fragment function",
        ));
    }
    let mut out = d.clone();
    for (&color, &format) in &v.zeroed_colors {
        match out.color_attachments.get_mut(color as usize) {
            Some(slot @ None) => {
                *slot = Some(crate::pipeline::descriptor::ColorAttachmentDescriptor::new(
                    format,
                ));
            }
            _ => {
                return Err(invariant(
                    "a variant zeroing a color the pipeline has, or past its colors",
                ))
            }
        }
    }
    Ok(std::borrow::Cow::Owned(out))
}

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(
        InternalKind::Invariant,
        detail.to_owned(),
    ))
}

/// The lowering inputs a `Function` tile function of tile pipeline `d` compiles under: its color
/// attachments' pixel formats, and its `maxCallStackDepth` when not Metal's default, 1.
fn tile_inputs(d: &TileRenderPipelineDescriptor) -> LoweringInputs {
    let formats = d
        .color_attachment_formats
        .iter()
        .enumerate()
        .filter_map(|(i, f)| Some((u32::try_from(i).ok()?, (*f)?)))
        .collect();
    LoweringInputs {
        tile_attachments: Some(formats),
        max_call_stack_depth: (d.max_call_stack_depth > 1).then_some(d.max_call_stack_depth),
        threadgroup_size_matches_tile_size: d.threadgroup_size_matches_tile_size,
        ..LowerInputs::new()
    }
}

/// The tile function of artifact `a` answers the threadgroup `d` gives it: a `Compiled` one whose
/// builtins were compiled under the other `threadgroupSizeMatchesTileSize`
/// (`RuntimeFact::TileThreadgroup`) is `InvalidDescriptor(TileThreadgroupSize)` (a `Function`
/// one is compiled under `d`'s).
fn check_tile_threadgroup(
    a: &FunctionArtifact,
    d: &TileRenderPipelineDescriptor,
) -> Result<(), Error> {
    for fact in &a.facts {
        if let RuntimeFact::TileThreadgroup { tile_sized } = *fact {
            if tile_sized != d.threadgroup_size_matches_tile_size {
                return Err(Error::InvalidDescriptor(
                    DescriptorError::TileThreadgroupSize {
                        compiled: tile_sized,
                    },
                ));
            }
        }
    }
    Ok(())
}

/// Each attachment the tile function of artifact `a` stages has the format it was compiled for in
/// `d`: a `Compiled` tile function compiled under other formats is
/// `InvalidDescriptor(ColorAttachment)` (a `Function` one is compiled under `d`'s). It answers
/// Metal's nil and `NSError` where `d` gives the attachment no format, as Metal answers a tile
/// function reaching one; under another format it answers `EndsProcess`, the answer of a case
/// with no Metal counterpart.
fn check_tile_formats(a: &FunctionArtifact, d: &TileRenderPipelineDescriptor) -> Result<(), Error> {
    for fact in &a.facts {
        let RuntimeFact::TileAttachmentFormat { color, format } = *fact else {
            continue;
        };
        let given = usize::try_from(color)
            .ok()
            .and_then(|i| d.color_attachment_formats.get(i).copied().flatten());
        // Without a format, Metal's answer; under another, compiled for another pipeline, which
        // has no Metal counterpart.
        let metal = match given {
            Some(given) if given == format => continue,
            Some(_) => MetalAnswer::EndsProcess,
            None => MetalAnswer::NilWithError,
        };
        return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: color,
            metal,
        }));
    }
    Ok(())
}

/// A tile pipeline's `maxTotalThreadsPerThreadgroup` bound: Metal's answer for every tile function
/// measured (an M4: plain, simdgroup shuffles and reductions, threadgroup memory,
/// an explicit imageblock, many live values), the largest tile threadgroup the binder runs (32x32,
/// `bind::dispatch::TILE_THREADGROUP_SIDE`), which `metal_info` lowers to the device's limits and
/// the descriptor's.
const TILE_MAX_THREADS: u32 = TILE_MAX_SIDE * TILE_MAX_SIDE;
/// Apple's GPUs' threads a threadgroup (a threadgroup of 2048 ran nothing on an M4).
const METAL_MAX_THREADS: u32 = 1024;

/// The most bytes of a mesh render pipeline's `payloadMemoryLength` Metal makes a pipeline of (an
/// M3 Max under macOS 27.0.1).
const METAL_MAX_PAYLOAD: u32 = 16384;

/// Metal's refusal of a mesh descriptor field.
fn mesh_refusal(problem: MeshPipelineProblem) -> Error {
    Error::InvalidDescriptor(DescriptorError::MeshPipeline { problem })
}

/// Metal's error over compute descriptor `d`'s `maxTotalThreadsPerThreadgroup` beside kernel `a`
/// ([`ComputePipelineProblem`]): one other than the kernel's own maximum, else one above 1024.
/// Metal's 0 is no maximum.
fn check_compute_maxima(d: &ComputePipelineDescriptor, a: &FunctionArtifact) -> Result<(), Error> {
    let Some(max) = d.max_total_threads_per_threadgroup.filter(|&max| max > 0) else {
        return Ok(());
    };
    let refusal = |problem| {
        Err(Error::InvalidDescriptor(DescriptorError::ComputePipeline {
            problem,
        }))
    };
    match a.kernel.max_total_threads.filter(|&n| n > 0) {
        Some(specified) if specified != max => {
            refusal(ComputePipelineProblem::MaxThreadsDiffer { specified, max })
        }
        None if max > METAL_MAX_THREADS => refusal(ComputePipelineProblem::MaxThreadsOverLimit {
            max,
            limit: METAL_MAX_THREADS,
        }),
        _ => Ok(()),
    }
}

/// `required`, with Metal's all-zero size as none.
fn required_size(required: Option<[u32; 3]>) -> Option<[u32; 3]> {
    required.filter(|axes| *axes != [0; 3])
}

/// Metal's refusals of mesh descriptor `d` before any compile ([`MeshPipelineProblem`]), in
/// Metal's order: those its descriptor validation ends the process at (the required sizes, an
/// amplification count of 0), then the creation's errors over the thread maxima, each stage's
/// required size beside its maximum and the payload length.
fn check_mesh_fields(d: &MeshPipelineDescriptor) -> Result<(), Error> {
    let stages = [
        (
            Stage::Object,
            d.required_threads_per_object_threadgroup,
            d.max_total_threads_per_object_threadgroup,
        ),
        (
            Stage::Mesh,
            d.required_threads_per_mesh_threadgroup,
            d.max_total_threads_per_mesh_threadgroup,
        ),
    ];
    for (stage, required, max) in stages {
        let Some(required) = required_size(required) else {
            continue;
        };
        if stage == Stage::Object && d.object.is_none() {
            return Err(mesh_refusal(
                MeshPipelineProblem::RequiredWithoutObjectFunction { required },
            ));
        }
        if required.contains(&0) {
            return Err(mesh_refusal(MeshPipelineProblem::RequiredEmptyAxis {
                stage,
                required,
            }));
        }
        let threads: u64 = required.iter().map(|&axis| u64::from(axis)).product();
        if threads > u64::from(METAL_MAX_THREADS) {
            return Err(mesh_refusal(MeshPipelineProblem::RequiredOverLimit {
                stage,
                threads,
                limit: METAL_MAX_THREADS,
            }));
        }
        if let Some(max) = max.filter(|&max| max > 0 && threads > u64::from(max)) {
            return Err(mesh_refusal(MeshPipelineProblem::RequiredOverMax {
                stage,
                threads,
                max,
            }));
        }
    }
    if d.max_vertex_amplification_count == 0 {
        return Err(Error::InvalidDescriptor(
            DescriptorError::VertexAmplificationCount { count: 0 },
        ));
    }
    let maxima = [
        (Stage::Object, d.max_total_threads_per_object_threadgroup),
        (Stage::Mesh, d.max_total_threads_per_mesh_threadgroup),
    ];
    for (stage, max) in maxima {
        if let Some(max) = max.filter(|&max| max > METAL_MAX_THREADS) {
            return Err(mesh_refusal(MeshPipelineProblem::MaxThreadsOverLimit {
                stage,
                max,
                limit: METAL_MAX_THREADS,
            }));
        }
    }
    // A stage's required size gives its threads, as its function's maximum does, in either
    // stage: Metal's first compile refuses a maximum of other threads.
    for (stage, required, max) in stages {
        let (Some(required), Some(max)) = (required_size(required), max.filter(|&max| max > 0))
        else {
            continue;
        };
        // Within the limit, so within `u32`.
        let specified = required.iter().product::<u32>();
        if specified != max {
            return Err(mesh_refusal(MeshPipelineProblem::MaxThreadsDiffer {
                stage,
                specified,
                max,
            }));
        }
    }
    if let Some(length) = d
        .payload_memory_length
        .filter(|&length| length > METAL_MAX_PAYLOAD)
    {
        return Err(mesh_refusal(MeshPipelineProblem::PayloadOverLimit {
            length,
            limit: METAL_MAX_PAYLOAD,
        }));
    }
    Ok(())
}

/// Metal's error over mesh descriptor `d` of object function `object` (where it has one) and
/// mesh function `mesh`: a stage whose function's `[[max_total_threads_per_threadgroup(n)]]`
/// differs from the descriptor's maximum for it (`MeshPipelineProblem::MaxThreadsDiffer`).
fn check_function_maxima(
    d: &MeshPipelineDescriptor,
    object: Option<&CompiledFunction>,
    mesh: &CompiledFunction,
) -> Result<(), Error> {
    let stages = object
        .map(|o| (Stage::Object, o, d.max_total_threads_per_object_threadgroup))
        .into_iter()
        .chain([(Stage::Mesh, mesh, d.max_total_threads_per_mesh_threadgroup)]);
    for (stage, f, max) in stages {
        let specified = f.artifact().kernel.max_total_threads.filter(|&n| n > 0);
        if let (Some(specified), Some(max)) = (specified, max.filter(|&max| max > 0)) {
            if specified != max {
                return Err(mesh_refusal(MeshPipelineProblem::MaxThreadsDiffer {
                    stage,
                    specified,
                    max,
                }));
            }
        }
    }
    Ok(())
}

/// A mesh render pipeline stage's thread maximum by Metal's rule, before any device limit
/// (`GraphicsState::max_total_threads_per_object_threadgroup`): the threads of the descriptor's
/// `required` size where it states one, else its `max` where it states one, else function `f`'s
/// `[[max_total_threads_per_threadgroup(n)]]`, else [`METAL_MAX_THREADS`]. Measured on an M3 Max
/// under macOS 27.0.1, each a first compile (the conformance probe `mesh_pipeline_limits.m`):
/// `plain`, which states none, answers 1024 for both stages; a required size answers its threads,
/// below a function's maximum too (`required-object-32-attribute-64` answers 32); a maximum or an
/// attribute answers itself. Where a maximum is stated beside another it agrees with it or Metal
/// refuses the descriptor ([`check_mesh_fields`], [`check_function_maxima`]). A required size is
/// within [`METAL_MAX_THREADS`] threads, so its product is a `u32`.
fn stated_threads(required: Option<[u32; 3]>, max: Option<u32>, f: &CompiledFunction) -> u32 {
    (required_size(required).map(|axes| axes.iter().product()))
        .or(max.filter(|&max| max > 0))
        .or(f.artifact().kernel.max_total_threads.filter(|&n| n > 0))
        .unwrap_or(METAL_MAX_THREADS)
}

/// The widest and tallest tile threadgroup (`bind::dispatch::TILE_THREADGROUP_SIDE`).
const TILE_MAX_SIDE: u32 = crate::bind::dispatch::TILE_THREADGROUP_SIDE;

/// The most threads of a tile threadgroup within `limit`, as Metal answers a tile pipeline's
/// `maxTotalThreadsPerThreadgroup` (an M3 Max and an M4): the largest `w · h <= limit` of even `w`
/// and `h` from 2 to 32 (Metal's validation counts each side rounded up to
/// even), 0 below 4. A descriptor's 1000 answers 960 (32x30), 959 answers 900 (30x30) and 255
/// answers 252 (18x14); 1024 answers itself.
fn tile_threads_within(limit: u32) -> u32 {
    (1..=TILE_MAX_SIDE / 2)
        .map(|half| 2 * half)
        .filter_map(|w| {
            let h = (limit / w).min(TILE_MAX_SIDE) & !1;
            (h >= 2).then_some(w * h)
        })
        .max()
        .unwrap_or(0)
}

/// The tile descriptor fields the pipeline depends on: the attachment formats, the sample count,
/// and a threadgroup limit when the descriptor sets one (its Metal info), so a descriptor without
/// one keys as it did before the field. `threadgroup_size_matches_tile_size` is not one here: the
/// tile function compiles under it (`LoweringInputs::threadgroup_size_matches_tile_size`), so its
/// key is in the function's.
fn tile_fields(d: &TileRenderPipelineDescriptor) -> String {
    let (formats, samples) = (d.color_attachment_formats, d.raster_sample_count);
    let fields = match d.max_total_threads_per_threadgroup {
        None => format!("{:?}", (formats, samples)),
        Some(limit) => format!("{:?}", (formats, samples, limit)),
    };
    // Appended only past Metal's default, so a default descriptor keeps its key.
    match d.max_call_stack_depth {
        0 | 1 => fields,
        k => format!("{fields} max_call_stack_depth {k}"),
    }
}

/// The kernel of artifact `a` fetches each `[[stage_in]]` attribute as `d`'s stage-input
/// descriptor describes it: a `Compiled` kernel compiled under other descriptor entries is
/// `InvalidDescriptor(StageInputAttribute)`, and one reading a stage input without a descriptor
/// `NeedsInput(StageInputDescriptor)` (a `Function` kernel is compiled under `d`'s descriptor, so
/// its fetches are `d`'s).
fn check_stage_in(a: &FunctionArtifact, d: &ComputePipelineDescriptor) -> Result<(), Error> {
    for s in &a.interface.io.stage_in {
        let Some(desc) = d.stage_input.as_ref() else {
            return Err(Error::NeedsInput(RuntimeInput::StageInputDescriptor {
                attribute: s.index,
            }));
        };
        if StageInFetch::of(desc, s.index)? != s.fetch {
            return Err(Error::InvalidDescriptor(
                DescriptorError::StageInputAttribute { attribute: s.index },
            ));
        }
    }
    Ok(())
}

/// The kernel of artifact `a` was compiled in its compute pipeline's OpenCL mode, `given`
/// (`RuntimeFact::OpenClMode`): a `Compiled` kernel of the other mode is
/// `InvalidDescriptor(OpenClMode)` (a `Function` kernel is compiled under `given`).
fn check_open_cl_mode(a: &FunctionArtifact, given: bool) -> Result<(), Error> {
    let compiled = a.facts.contains(&RuntimeFact::OpenClMode);
    if compiled != given {
        return Err(Error::InvalidDescriptor(DescriptorError::OpenClMode {
            compiled,
        }));
    }
    Ok(())
}

/// A fragment stage whose stencil output is drawn by bits (`RuntimeFact::StencilBitDraws`) in a
/// pipeline whose draws do not take the repeats, a mesh pipeline or one made for indirect command
/// buffers, refuses the output as a device without stencil export does (`Feature::StencilExport`).
fn refuse_stencil_bits(fragment: Option<&CompiledFunction>) -> Result<(), Error> {
    match fragment.is_some_and(|f| (f.artifact().facts).contains(&RuntimeFact::StencilBitDraws)) {
        true => Err(crate::lower::stage_io::stencil_export_refused()),
        false => Ok(()),
    }
}

/// Whether vertex function `a` reads attributes and fetches every one of them itself
/// (`VertexFetch::Pulled`).
fn pulls_every_attribute(a: &FunctionArtifact) -> bool {
    use crate::pipeline::lower_inputs::VertexFetch;
    let attributes = a.interface.io.attributes();
    !attributes.is_empty()
        && attributes
            .values()
            .all(|(_, fetch)| matches!(fetch, VertexFetch::Pulled { .. }))
}

/// The stage of artifact `a` has the call stack its pipeline's `maxCallStackDepth` for it,
/// `given`, sizes: a `Compiled` stage whose stack was sized for another depth is
/// `InvalidDescriptor(MaxCallStackDepth)` (a `Function` stage is compiled under `given`).
fn check_call_stack(a: &FunctionArtifact, given: u32) -> Result<(), Error> {
    for fact in &a.facts {
        if let RuntimeFact::CallStackDepth { depth } = *fact {
            if depth != given.max(1) {
                return Err(Error::InvalidDescriptor(
                    DescriptorError::MaxCallStackDepth {
                        compiled: depth,
                        given,
                    },
                ));
            }
        }
    }
    Ok(())
}

/// The compute descriptor fields the artifact depends on (its Metal info).
fn compute_fields(d: &ComputePipelineDescriptor) -> String {
    let fields = format!(
        "{:?}",
        (
            d.stage_input.as_ref(),
            d.max_total_threads_per_threadgroup,
            d.threadgroup_size_is_multiple_of_execution_width,
            d.support_indirect_command_buffers,
        )
    );
    // Appended only past Metal's default, so a default descriptor keeps its key.
    match d.max_call_stack_depth {
        0 | 1 => fields,
        k => format!("{fields} max_call_stack_depth {k}"),
    }
}

/// The pipeline key's fields of variant `v` past its stages' keys: a band variant's synthesized
/// tessellation stages. Empty for every other variant, so a pipeline keeps its key.
fn variant_fields(v: &VariantKey) -> String {
    let mut fields = String::new();
    // The band's synthesized stages, in no stage's key.
    match v.line_band {
        None => {}
        Some(crate::pipeline::BandPrimitive::Lines) => fields.push_str(" line_band"),
        Some(crate::pipeline::BandPrimitive::Triangles) => fields.push_str(" line_band triangles"),
    }
    fields
}

/// The render descriptor fields the artifact depends on: all of its fixed-function state (the
/// artifact carries the vertex input and graphics state), not only what changes SPIR-V.
fn render_fields(d: &RenderPipelineDescriptor) -> String {
    let fields = format!(
        "{:?}",
        (
            RenderLinkInputs::from(d),
            d.support_indirect_command_buffers
        )
    );
    // Appended only past Metal's defaults, so a default descriptor keeps its key.
    let fields = match (
        d.max_vertex_call_stack_depth,
        d.max_fragment_call_stack_depth,
    ) {
        (0 | 1, 0 | 1) => fields,
        (v, f) => format!("{fields} max_call_stack_depths {v} {f}"),
    };
    // The private state the artifact depends on, likewise only past Metal's defaults.
    fields + &crate::pipeline::private_state::render_key_fields(d)
}

/// The precision notes and the rounded colors stage artifact `a` keeps in linked pipeline
/// `linked` (`StageModule::precision_notes`, `StageModule::rounded_colors`), each sorted: the
/// function's own and its pipeline's (`color_writes::pipeline_writes`), a vertex stage's with the
/// notes of the pipeline's fixed-function vertex input (`Linked::vertex_notes`), and a fragment
/// stage's with the notes of the pipeline's fixed-function fragment operations and of the device's
/// conversions of its color outputs (`Linked::fragment_notes`), which no module of it records.
pub(crate) fn stage_notes(a: &FunctionArtifact, linked: &Linked) -> (Vec<PrecisionNote>, Vec<u32>) {
    // A `half` output of a module without fast math keeps its note where its attachment blends.
    let colors = linked
        .graphics
        .as_ref()
        .map_or(&[][..], |g| &g.color_attachments[..]);
    // Alpha to coverage reads the alpha the function rounds.
    let coverage = linked
        .graphics
        .as_ref()
        .is_some_and(|g| g.alpha_to_coverage);
    let (mut precision_notes, rounded_colors) =
        crate::pipeline::color_writes::pipeline_writes(a, colors, coverage);
    let linked_notes = match a.interface.stage {
        Stage::Vertex => &linked.vertex_notes[..],
        Stage::Fragment => &linked.fragment_notes[..],
        _ => &[][..],
    };
    if !linked_notes.is_empty() {
        precision_notes.extend(linked_notes);
        precision_notes.sort_unstable();
        precision_notes.dedup();
    }
    (precision_notes, rounded_colors)
}

/// Stage `i` of a linked pipeline as its final module.
fn stage_module(c: &CompiledFunction, linked: &Linked, i: usize) -> Result<StageModule, Error> {
    let a = c.artifact();
    let words = crate::pipeline::relocate::relocated(c, linked)?;
    let specialization = linked
        .specialization
        .get(i)
        .filter(|(stage, _)| *stage == a.interface.stage)
        .map(|(_, s)| s.clone())
        .ok_or_else(|| invariant("link produced no specialization layout for a stage"))?;
    let mut stage_flags = vk::PipelineShaderStageCreateFlags::empty();
    if a.subgroup.full_subgroups {
        stage_flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
    }
    if a.subgroup.varying {
        stage_flags |= vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE;
    }
    let (precision_notes, rounded_colors) = stage_notes(a, linked);
    Ok(StageModule {
        stage: a.interface.vk_stage(),
        entry_point: ENTRY_NAME.to_owned(),
        spirv: words,
        specialization,
        required_subgroup_size: a.subgroup.size,
        stage_flags,
        reconvergence: a.reconvergence,
        precision_notes,
        strategies: a.strategies.clone(),
        rounded_colors,
        own_pixel_textures: a.interface.own_pixel_textures.clone(),
        in_place_colors: a.interface.in_place_colors.clone(),
        in_place_textures: a.interface.in_place_textures.clone(),
        private_bytes: a.interface.private_bytes,
        // Link resolves the module's symbols and adds no instruction, so the function's own
        // counts are the stage's.
        stats: a.stats,
    })
}

/// The `LoweringInputs::widened_varyings` of render pipeline `d`'s vertex stage: from its
/// `Function` vertex and fragment stages' specialized entries, which `entries` holds or makes now
/// ([`widened_varyings`]); none behind a `Compiled` stage on either side, whose entry is not at
/// hand, so link answers such a pair `Unsupported{UnmatchedVarying, NotImplemented}`.
fn widened_for(
    d: &RenderPipelineDescriptor,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<std::collections::BTreeMap<VaryingKey, u8>, Error> {
    let (StageSource::Function(vertex), Some(StageSource::Function(fragment))) =
        (&d.vertex, &d.fragment)
    else {
        return Ok(std::collections::BTreeMap::new());
    };
    let vertex = entries.specialized(vertex, d.max_vertex_call_stack_depth, false, m)?;
    if !vertex.spec.ep.mismatched_component_counts {
        return Ok(std::collections::BTreeMap::new());
    }
    let fragment = entries.specialized(fragment, d.max_fragment_call_stack_depth, false, m)?;
    Ok(widened_varyings(&vertex.spec, &fragment.spec))
}

/// The user varyings `a` writes when it is a vertex function, or a mesh function's per-vertex
/// and per-primitive ones (`LoweringInputs::absent_varyings`).
fn varyings_written(a: &FunctionArtifact) -> std::collections::BTreeSet<VaryingKey> {
    a.interface
        .io
        .outputs
        .iter()
        .filter(|o| match a.interface.stage {
            Stage::Vertex => matches!(o.role, IoRole::Varying { .. }),
            Stage::Mesh => matches!(
                o.role,
                IoRole::Varying { .. } | IoRole::PrimitiveVarying { .. }
            ),
            _ => false,
        })
        .map(|o| o.key.clone())
        .collect()
}

/// The user varyings `a` writes the same at every vertex of a primitive when it is a vertex
/// function (`StageIo::uniform_outputs`), which its fragment stage reads flat where it
/// interpolates them (`LoweringInputs::uniform_varyings`).
fn uniform_written(a: &FunctionArtifact) -> std::collections::BTreeSet<VaryingKey> {
    match a.interface.stage {
        Stage::Vertex => a.interface.io.uniform_outputs.iter().cloned().collect(),
        _ => std::collections::BTreeSet::new(),
    }
}

/// The indices `a` writes when it is a vertex or mesh function, each of which its fragment stage
/// reads from the raw varying `a` writes it to: it declares that varying's role among its outputs
/// (`IoRole::ViewportIndex`, `IoRole::RenderTargetArrayIndex`), in every variant; and the
/// primitive ID (`IoRole::PrimitiveId`) and the indirect command (`IoRole::IndirectCommand`).
fn raw_indices_written(a: &FunctionArtifact) -> RawIndices {
    let writes = |role: IoRole| {
        matches!(a.interface.stage, Stage::Vertex | Stage::Mesh)
            && a.interface.io.outputs.iter().any(|o| o.role == role)
    };
    RawIndices {
        viewport: writes(IoRole::ViewportIndex),
        layer: writes(IoRole::RenderTargetArrayIndex),
        primitive_id: writes(IoRole::PrimitiveId),
        command: writes(IoRole::IndirectCommand),
    }
}

/// The varyings mesh function `a` writes per primitive (`LoweringInputs::primitive_varyings`): its
/// primitive data and its raw render target slice and viewport indices.
fn primitive_varyings_written(a: &FunctionArtifact) -> std::collections::BTreeSet<VaryingKey> {
    a.interface
        .io
        .outputs
        .iter()
        .filter(|o| {
            matches!(
                o.role,
                IoRole::PrimitiveVarying { .. }
                    | IoRole::ViewportIndex
                    | IoRole::RenderTargetArrayIndex
            )
        })
        .map(|o| o.key.clone())
        .collect()
}

/// The mesh descriptor fields the artifact's key holds: its fixed-function state, as a render
/// pipeline's ([`render_fields`]), its thread and grid maxima, and its required threadgroup
/// sizes, whose threads its stated maxima are (`stated_threads`).
fn mesh_fields(d: &MeshPipelineDescriptor) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:?}",
        RenderLinkInputs::from(d),
        d.max_total_threads_per_object_threadgroup,
        d.max_total_threads_per_mesh_threadgroup,
        d.max_total_threadgroups_per_mesh_grid,
        required_size(d.required_threads_per_object_threadgroup),
        required_size(d.required_threads_per_mesh_threadgroup),
    )
}

/// A fragment function of a pipeline that rasterizes more than one sample, which reads a value
/// Vulkan evaluates at an implementation-defined position within the fragment, or at the
/// invocation's sample under sample shading, and Metal at the pixel center, notes
/// `PrecisionNote::MultisamplePosition`: `[[position]]`'s z or w, a center varying not read at the
/// pixel (`StageIo::varyings_at_pixel`), a centroid varying, an interpolant read at the center or
/// the centroid as those are (`Sampling::Interpolant`), `[[point_coord]]`, or
/// `[[barycentric_coord]]`, at pixel rate or per sample. Link refused a per-sample function's
/// center varying where the device has no pixel form, so a center varying reaches here without it
/// only at pixel rate.
fn note_sample_position(
    d: FragmentPass<'_>,
    stages: &[&FunctionArtifact],
    modules: &mut [StageModule],
) {
    use crate::pipeline::stage_io::{Interpolation, Sampling};
    if d.raster_sample_count <= 1 || !d.rasterization_enabled {
        return;
    }
    for (a, m) in stages.iter().zip(modules) {
        if a.interface.stage != Stage::Fragment {
            continue;
        }
        let io = &a.interface.io;
        let interpolated = |reads: fn(Sampling) -> bool| {
            io.inputs.iter().any(|v| {
                matches!(
                    v.role,
                    IoRole::Varying {
                        interpolation: Some(Interpolation::Smooth { sampling, .. }),
                        ..
                    } if reads(sampling)
                )
            })
        };
        let reads = (io.builtins.contains(&StageBuiltin::FragCoord) && io.position_depth)
            || (interpolated(Sampling::reads_center) && !io.varyings_at_pixel)
            || interpolated(Sampling::reads_centroid)
            || io
                .builtins
                .iter()
                .any(|b| matches!(b, StageBuiltin::PointCoord | StageBuiltin::BaryCoord { .. }));
        if reads
            && !m
                .precision_notes
                .contains(&PrecisionNote::MultisamplePosition)
        {
            m.precision_notes.push(PrecisionNote::MultisamplePosition);
            m.precision_notes.sort_unstable();
        }
    }
}

/// Record `PrecisionNote::DeviceFragmentRuns` on the fragment stage of a pipeline of pass `d` that
/// rasterizes more than one sample, where its function writes memory: it runs as many times per
/// pixel as the device runs it.
fn note_device_runs(
    d: FragmentPass<'_>,
    stages: &[&FunctionArtifact],
    modules: &mut [StageModule],
) {
    if d.raster_sample_count <= 1 || !d.rasterization_enabled {
        return;
    }
    for (a, m) in stages.iter().zip(modules) {
        if a.interface.stage != Stage::Fragment || !a.interface.writes_memory {
            continue;
        }
        if !m
            .precision_notes
            .contains(&PrecisionNote::DeviceFragmentRuns)
        {
            m.precision_notes.push(PrecisionNote::DeviceFragmentRuns);
            m.precision_notes.sort_unstable();
        }
    }
}

/// Every runtime fact of the stages, once, with the mechanism this profile honors it by.
fn dependencies(stages: &[&FunctionArtifact], dev: &Device) -> Vec<RuntimeDependency> {
    let mut out: Vec<RuntimeDependency> = Vec::new();
    for a in stages {
        for fact in &a.facts {
            if !out.iter().any(|d| d.fact == *fact) {
                out.push(RuntimeDependency {
                    fact: *fact,
                    mechanism: mechanism(fact, dev.profile()),
                });
            }
        }
    }
    out
}

/// Whether a render pipeline's vertex stage `src` is a post-tessellation vertex function, from
/// what its library says without decoding it (`Function::post_tessellation`) or its compiled
/// interface: its fragment function's `[[primitive_id]]` is then the varying it writes
/// (`LoweringInputs::primitive_id_varying`).
fn post_tessellation(src: &StageSource) -> bool {
    match src {
        StageSource::Function(f) => f.function.post_tessellation(),
        StageSource::Compiled(c) => c.artifact().interface.tessellation.is_some(),
    }
}
