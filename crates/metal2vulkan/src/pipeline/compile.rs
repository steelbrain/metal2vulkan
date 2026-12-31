//! Per-function compilation under `catch_unwind`.
//!
//! [`compile_stage`] runs the whole per-function pipeline: decode → container cross-check →
//! specialize → analyze → select → (size check) → structurize → emit → P9 → verify → serialize.
//! It keeps nothing but the
//! [`RelocatableModule`](crate::spirv::serialize::RelocatableModule) and plain metadata: decoded
//! AIR, the plan, and the typed module are dropped before it returns. Every entry point here runs
//! under `catch_unwind`, so a panic anywhere in the core is `Error::Internal(Panic)`, never an
//! unwind into the caller. The crate keeps no memo; the caller caches the result under its
//! [`FunctionCompileKey`].
//!
//! The public surface (`Device::compile_function`, `function_compile_key`,
//! `compile_compute_pipeline`, `compile_render_pipeline`, and the pipeline keys) is [`api`]; the
//! key derivation is [`key`].

pub mod api;
mod buffers;
mod entry;
mod images;
pub mod key;
mod numbered;
pub(crate) mod partition;
mod stage_bound;
#[cfg(test)]
mod tests;
pub(crate) mod unbound;
pub(crate) mod weights;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::air::abi::{AbiInt, AirAbi, OutputRole, ParamRole, Stage as AbiStage};
use crate::air::container::{self, LibraryFunction};
use crate::air::{self, ConstValue, LinkedModule, LinkedName, SpecRequest};
use crate::bind::argument_buffer::{self, EntryLayout};
use crate::bind::{ArgumentBufferLayout, ArgumentLayoutError};
use crate::budget::{Meter, Spent, SPIRV_WORDS};
use crate::cache::Hash256;
use crate::cache::VariantKey;
use crate::device::DeviceProfile;
use crate::error::{
    DescriptorError, DiagName, Error, Feature, InternalError, InternalKind, MetalAnswer,
    Unsupported,
};
use crate::library::function::FunctionSource;
use crate::library::{
    CompiledFunction, DynamicLibrary, Function, FunctionArtifact, FunctionCompileKey,
    FunctionConstantValues, KernelFacts,
};
use crate::lower::dispatch::LocalSizeForm;
use crate::lower::insert_sorted;
use crate::lower::select::{LowerInputs, Plan};
use crate::pipeline::artifact::{
    ConstantData, KernelBuffers, PrecisionNote, StrategyCensus, StrategyUse,
};
use crate::pipeline::compile::key::{DynamicKey, LinkedKey};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, DynamicLibraries, FunctionDescriptor, LinkedFunction,
    LinkedFunctions, LinkedList, MeshPipelineDescriptor, RenderPipelineDescriptor,
    VertexDescriptor,
};
use crate::pipeline::interface::{SlotInterface, StageInterface};
use crate::pipeline::sym::{SlotClass, VaryingKey};
use crate::reflection;
use crate::spirv::ir::TypedModule;

pub use entry::{EntryDescriptor, EntryPlan, StandaloneModule};
pub(crate) use stage_bound::StageBounds;
pub use stage_bound::COMPILED_STAGE_WEIGHT;

/// Which entry of a bitcode module to compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntryRef<'a> {
    /// The entry point with this name.
    Name(&'a str),
    /// The `i`-th entry point of the module's AIR metadata (`!air.kernel`, `!air.vertex`,
    /// `!air.fragment`, in that order).
    Index(u32),
}

/// Where a compile's lowering inputs come from.
#[derive(Clone, Copy, Debug)]
pub enum InputsFrom<'a> {
    /// The caller's (`Device::compile_function`, validation, tests).
    Given(&'a LowerInputs),
    /// The vertex stage of a render pipeline under a variant key: the vertex-fetch projection of
    /// this vertex descriptor over the attributes the specialized entry reads
    /// (`link::vertex::vertex_fetch_projection_for`), the key's vertex-stage inputs (`VariantKey::lowering_inputs`), the pipeline's
    /// `maxVertexCallStackDepth` (the `u32`), whether the pipeline's fragment function reads
    /// `[[primitive_id]]` where the pipeline carries it through a varying
    /// ([`reads_primitive_id`]). A post-tessellation vertex function writes the primitive
    /// ID's varying on every device, and a plain one is refused where the device cannot declare a
    /// fragment `PrimitiveId` (`LoweringInputs::primitive_id_varying`),
    /// and whether the pipeline state is made for indirect command buffers
    /// (`supportIndirectCommandBuffers`): a vertex function then pulls every attribute it reads
    /// and tests its command against the execution range (`LoweringInputs::indirect_range`).
    /// Last, the varyings the pipeline's fragment function reads wider than the entry writes them
    /// ([`widened_varyings`], `LoweringInputs::widened_varyings`); [`NO_WIDENED_VARYINGS`] for
    /// none.
    Vertex(
        Option<&'a VertexDescriptor>,
        &'a VariantKey,
        u32,
        bool,
        bool,
        &'a BTreeMap<VaryingKey, u8>,
    ),
    /// The fragment stage of this render pipeline under a variant key: the key's fragment-stage
    /// inputs, the attachments among the pipeline's color attachments that the specialized entry
    /// writes and whose pixel format is a signed integer
    /// (`LoweringInputs::signed_color_attachments`), whether the pipeline rasterizes more than one
    /// sample (`LoweringInputs::multisampled`), and, for each index the pipeline's vertex function
    /// writes (the [`RawIndices`]), whether the entry reads it
    /// (`LoweringInputs::viewport_index_varying`;
    /// `LoweringInputs::render_target_array_index_varying`). The pipeline's
    /// `maxFragmentCallStackDepth` is the descriptor's. In a mesh render pipeline the mesh function
    /// stands in the vertex function's place, and the keys it writes per primitive (the set) are
    /// those the entry reads per primitive (`LoweringInputs::primitive_varyings`); a render
    /// pipeline's set is empty. Last, the user varyings the vertex or mesh function writes: the
    /// entry's inputs the pipeline's linking drops of other keys are absent
    /// (`LoweringInputs::absent_varyings`); `None` drops none. Then the user varyings the vertex
    /// function writes the same at every vertex of a primitive: the entry reads those it
    /// interpolates flat (`LoweringInputs::uniform_varyings`); a mesh render pipeline's set is
    /// empty.
    Fragment(
        FragmentPass<'a>,
        &'a VariantKey,
        RawIndices,
        &'a BTreeSet<VaryingKey>,
        Option<&'a BTreeSet<VaryingKey>>,
        &'a BTreeSet<VaryingKey>,
    ),
}

/// No varying written per primitive: a render pipeline's fragment stage's
/// ([`InputsFrom::Fragment`]). Also no varying written the same at every vertex of a primitive:
/// a mesh render pipeline's.
pub(crate) static NO_PRIMITIVE_VARYINGS: BTreeSet<VaryingKey> = BTreeSet::new();

/// No varying widened: a vertex stage's whose fragment function reads none wider
/// ([`InputsFrom::Vertex`]).
pub(crate) static NO_WIDENED_VARYINGS: BTreeMap<VaryingKey, u8> = BTreeMap::new();

/// The pipeline state a fragment stage compiles under ([`InputsFrom::Fragment`]): its render
/// pipeline's, or its mesh render pipeline's, which has no call stack depth of its own (Metal's
/// default, 1).
#[derive(Clone, Copy, Debug)]
pub struct FragmentPass<'a> {
    pub(crate) color_attachments: &'a [Option<ColorAttachmentDescriptor>; 8],
    pub(crate) raster_sample_count: u32,
    pub(crate) rasterization_enabled: bool,
    pub(crate) alpha_to_coverage: bool,
    pub(crate) alpha_to_one: bool,
    pub(crate) max_call_stack_depth: u32,
    /// The pipeline's `textureWriteRoundingMode`.
    pub(crate) texture_write_rounding_mode: crate::metal::TextureWriteRoundingMode,
    /// The pipeline's private masks the function applies itself (`LoweringInputs::sample_mask`);
    /// `None` from a descriptor, set by the compile layer where they differ between a quad's
    /// pixels or the function compiled without them could tell Vulkan's mask from Metal's.
    pub(crate) sample_mask: Option<[u32; 4]>,
    /// The pipeline's private alpha test (`LoweringInputs::alpha_test`).
    pub(crate) alpha_test: Option<crate::metal::CompareFunction>,
    /// The pipeline's private `fragmentDepthCompareClampMask`
    /// (`LoweringInputs::depth_compare_clamp_mask`).
    pub(crate) depth_compare_clamp_mask: u32,
    /// Where the function's push fields start on the floor (`LoweringInputs::push_base`): 0 from
    /// a render descriptor, set by the compile layer from the vertex function it compiled; past
    /// the object and mesh functions' windows for a mesh pipeline's.
    pub(crate) push_base: u32,
    /// A mesh render pipeline made for indirect command buffers
    /// (`LoweringInputs::mesh_records`).
    pub(crate) mesh_records: bool,
}

impl<'a> From<&'a RenderPipelineDescriptor> for FragmentPass<'a> {
    fn from(d: &'a RenderPipelineDescriptor) -> FragmentPass<'a> {
        FragmentPass {
            color_attachments: &d.color_attachments,
            raster_sample_count: d.raster_sample_count,
            rasterization_enabled: d.rasterization_enabled,
            alpha_to_coverage: d.alpha_to_coverage,
            alpha_to_one: d.alpha_to_one,
            max_call_stack_depth: d.max_fragment_call_stack_depth,
            texture_write_rounding_mode: d.texture_write_rounding_mode,
            sample_mask: None,
            // Refused at the pipeline's creation where the test is not built.
            alpha_test: crate::pipeline::private_state::alpha_test(&d.private)
                .ok()
                .flatten(),
            depth_compare_clamp_mask: d.private.fragment_depth_compare_clamp_mask,
            push_base: 0,
            mesh_records: false,
        }
    }
}

impl<'a> From<&'a MeshPipelineDescriptor> for FragmentPass<'a> {
    fn from(d: &'a MeshPipelineDescriptor) -> FragmentPass<'a> {
        FragmentPass {
            color_attachments: &d.color_attachments,
            raster_sample_count: d.raster_sample_count,
            rasterization_enabled: d.rasterization_enabled,
            alpha_to_coverage: d.alpha_to_coverage,
            alpha_to_one: d.alpha_to_one,
            max_call_stack_depth: 1,
            texture_write_rounding_mode: d.texture_write_rounding_mode,
            sample_mask: None,
            alpha_test: None,
            depth_compare_clamp_mask: 0,
            push_base: crate::lower::push::MESH_END,
            mesh_records: d.support_indirect_command_buffers,
        }
    }
}

/// The indices a render pipeline's vertex function writes, each of which it also writes as
/// written to a raw varying that a fragment function of the pipeline reads in its place:
/// `[[viewport_array_index]]` and `[[render_target_array_index]]`; the primitive ID's varying,
/// which a fragment function reads as its `[[primitive_id]]`; and the indirect command's, which one
/// with buffer arguments finds its command's record by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawIndices {
    /// `[[viewport_array_index]]` (`IoRole::ViewportIndex`).
    pub viewport: bool,
    /// `[[render_target_array_index]]` (`IoRole::RenderTargetArrayIndex`).
    pub layer: bool,
    /// The primitive ID (`IoRole::PrimitiveId`).
    pub primitive_id: bool,
    /// The indirect command (`IoRole::IndirectCommand`).
    pub command: bool,
}

impl<'a> InputsFrom<'a> {
    /// The `maxCallStackDepth` the stage compiles under: the given inputs', or the render
    /// pipeline's for its stage. 0 and 1 are Metal's default.
    fn call_stack_depth(&self) -> u32 {
        match self {
            InputsFrom::Given(i) => i.max_call_stack_depth.unwrap_or(1),
            InputsFrom::Vertex(_, _, depth, ..) => (*depth).max(1),
            InputsFrom::Fragment(pass, ..) => pass.max_call_stack_depth.max(1),
        }
    }

    /// Whether the stage compiles as the kernel of a compute pipeline of OpenCL mode
    /// (`LoweringInputs::open_cl_mode`): the given inputs' say; a render pipeline's stage never
    /// does.
    fn open_cl_mode(&self) -> bool {
        match self {
            InputsFrom::Given(i) => i.open_cl_mode,
            InputsFrom::Vertex(..) | InputsFrom::Fragment(..) => false,
        }
    }
}

/// Where `inputs` are a render pipeline's fragment stage's, each `[[color(n)]]` input the
/// specialized fragment entry `spec` declares has an attachment with a pixel format in the
/// pipeline, whether or not the body reads it: plain Metal refuses the pipeline otherwise, with the
/// read dead after specialization as with it live ("Shaders reads from a color attachment whose
/// pixel format is MTLPixelFormatInvalid",
/// `metal2vulkan-conformance/probes/dead_ordered_and_unattached_reads.m`, an M3 Max under macOS
/// 27.0.1). `InvalidDescriptor(ColorAttachment)` at the first index without one. An input its
/// constants gate is no parameter of the specialized entry. Checked by both a stage's keys
/// ([`stage_inputs`]) and its compile.
fn color_inputs_attached(spec: &air::Entry, inputs: InputsFrom<'_>) -> Result<(), Error> {
    let InputsFrom::Fragment(pass, ..) = inputs else {
        return Ok(());
    };
    for b in &spec.ep.params {
        let ParamRole::ColorInput {
            index: AbiInt::Const(color),
            ..
        } = b.role
        else {
            continue;
        };
        let attached = pass
            .color_attachments
            .get(color as usize)
            .is_some_and(Option::is_some);
        if !attached {
            return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: color,
                metal: MetalAnswer::NilWithError,
            }));
        }
    }
    Ok(())
}

/// The lowering input of a `maxCallStackDepth` `depth`: `None` at Metal's default, 1 (or 0).
fn call_stack_input(depth: u32) -> Option<u32> {
    (depth > 1).then_some(depth)
}

/// What a decode learns of a stage before it is compiled ([`stage_inputs`]).
#[derive(Clone, Debug)]
pub struct StageInputs {
    /// The lowering inputs a compile of the stage uses.
    pub inputs: LowerInputs,
    /// The indices the specialized entry writes (a vertex function's outputs), which a fragment
    /// function of its pipeline reads from their raw varyings
    /// (`LoweringInputs::viewport_index_varying`;
    /// `LoweringInputs::render_target_array_index_varying`).
    pub writes: RawIndices,
    /// The user varyings the specialized entry writes (a vertex function's outputs), against
    /// which a fragment function of its pipeline finds its absent inputs
    /// (`LoweringInputs::absent_varyings`).
    pub varyings: BTreeSet<VaryingKey>,
    /// The user varyings the specialized entry writes the same at every vertex of a primitive (a
    /// vertex function's, `StageIo::uniform_outputs`), which a fragment function of its pipeline
    /// reads flat where it interpolates them (`LoweringInputs::uniform_varyings`).
    pub uniform: BTreeSet<VaryingKey>,
}

/// One linked function as a compile takes it: its key (the list it is in, its name, its
/// specialized name, its AIR hash, its constant values) and its bitcode module.
#[derive(Clone, Copy, Debug)]
pub struct LinkedSource<'a> {
    pub(crate) key: LinkedKey<'a>,
    pub(crate) bitcode: &'a [u8],
}

impl<'a> LinkedSource<'a> {
    /// The function `name` of `functions` (`MTLLinkedFunctions.functions`), defined in the module
    /// `bitcode` (hashed here), specialized with `constants`, linked under its own name; made
    /// specialized only where `constants` holds a value ([`LinkedFunction::specialized`]).
    pub fn new(
        name: &'a str,
        bitcode: &'a [u8],
        constants: &'a FunctionConstantValues,
    ) -> LinkedSource<'a> {
        LinkedSource {
            key: LinkedKey {
                list: LinkedList::Functions,
                name,
                specialized_name: None,
                specialized: !constants.is_empty(),
                air_hash: container::sha256(bitcode),
                constants,
            },
            bitcode,
        }
    }

    /// This function made under the specialized name `name` (`specializedName`), which it links
    /// under in place of its own ([`LinkedFunction::name`]): specialized too.
    pub fn with_specialized_name(mut self, name: &'a str) -> LinkedSource<'a> {
        self.key.specialized_name = Some(name).filter(|&n| n != self.key.name);
        self.key.specialized = true;
        self
    }

    /// This function, made specialized when `specialized` ([`LinkedFunction::specialized`]).
    pub fn with_specialized(mut self, specialized: bool) -> LinkedSource<'a> {
        self.key.specialized = specialized;
        self
    }
}

/// The key of `f`, listed in `list`.
pub(crate) fn linked_key<'a>(list: LinkedList<'a>, f: &'a LinkedFunction) -> LinkedKey<'a> {
    let info = f.function.info();
    LinkedKey {
        list,
        name: info.name,
        specialized_name: f.other_name(),
        specialized: f.specialized,
        air_hash: info.air_hash,
        constants: &f.constants,
    }
}

/// The key of each function of `linked`, in field order.
pub(crate) fn linked_keys(linked: &LinkedFunctions) -> Vec<LinkedKey<'_>> {
    linked
        .listed()
        .map(|(list, f)| linked_key(list, f))
        .collect()
}

/// The sources of `linked`, in field order.
fn linked_sources(linked: &LinkedFunctions) -> Vec<LinkedSource<'_>> {
    linked
        .listed()
        .zip(linked_keys(linked))
        .map(|((_, f), key)| LinkedSource {
            key,
            bitcode: f.function.bitcode(),
        })
        .collect()
}

/// The dynamic libraries a stage's imports are searched in, in order, and the first install name of
/// the search that no library was loaded for.
#[derive(Clone, Debug, Default)]
pub(crate) struct DynamicOrder<'a> {
    /// The preloaded libraries, then the loaded ones the install names reach.
    pub libraries: Vec<&'a DynamicLibrary>,
    /// The first install name `DynamicLibraries::loaded` lacks: every import is refused with it.
    pub unloaded: Option<&'a str>,
}

impl DynamicOrder<'_> {
    /// What the compile key reads of the order: each library's install name and content hash,
    /// and the install name not loaded.
    pub(crate) fn key(&self) -> DynamicKey<'_> {
        DynamicKey {
            libraries: self
                .libraries
                .iter()
                .map(|l| (l.install_name(), l.library().content_hash()))
                .collect(),
            unloaded: self.unloaded,
        }
    }
}

/// The search order of the imports of function `f`, linking `linked` and `libraries`: the preloaded
/// libraries in order, then breadth first by install name the libraries `loaded` holds, from the
/// install names `f`'s library depends on in link order, then those of each linked function's
/// library, then those of each preloaded library (each name once, each loaded library's own names
/// after the names already queued), up to the first install name with no loaded library. Container
/// metadata only: nothing is decoded.
pub(crate) fn dynamic_order<'a>(
    f: &'a Function,
    linked: &'a LinkedFunctions,
    libraries: &'a DynamicLibraries,
) -> DynamicOrder<'a> {
    let mut order: Vec<&DynamicLibrary> = libraries.preloaded.iter().collect();
    let mut queue: VecDeque<&str> = f.library_dependencies().collect();
    for (_, l) in linked.listed() {
        queue.extend(l.function.library_dependencies());
    }
    for p in &libraries.preloaded {
        queue.extend(p.library().dependencies());
    }
    let mut seen = BTreeSet::new();
    while let Some(name) = queue.pop_front() {
        if !seen.insert(name) {
            continue;
        }
        match libraries.loaded.get(name) {
            Some(library) => {
                order.push(library);
                queue.extend(library.library().dependencies());
            }
            None => {
                return DynamicOrder {
                    libraries: order,
                    unloaded: Some(name),
                }
            }
        }
    }
    DynamicOrder {
        libraries: order,
        unloaded: None,
    }
}

/// The dynamic libraries of `order`, each decoded, when the stage's module `module` or a module
/// of `linked` imports a symbol from a dynamic library; else none, as nothing is searched. A
/// library whose module does not decode is recorded rather than returned: canonicalization refuses
/// it only when a search reaches it. Budget stops, cancellation, and internal errors return at
/// once.
fn dynamic_links(
    module: &air::ir::Module,
    linked: &[LinkedModule],
    order: &DynamicOrder<'_>,
    m: &mut Meter,
) -> Result<air::DynamicLinks, Error> {
    let imports = air::canon::imports_dynamically(module)
        || linked.iter().any(|l| {
            l.code
                .as_ref()
                .is_ok_and(|c| air::canon::imports_dynamically(&c.module))
        });
    if !imports {
        return Ok(air::DynamicLinks::default());
    }
    let mut libraries = Vec::with_capacity(order.libraries.len());
    for library in &order.libraries {
        m.tick(1)?;
        let code = linked_code(air::decode(library.module(), m).map(Arc::new))?;
        m.charge(std::mem::size_of::<air::DynamicModule>() + library.install_name().len())?;
        libraries.push(air::DynamicModule {
            install_name: library.install_name().as_bytes().into(),
            code,
        });
    }
    let unloaded = order.unloaded.map(|name| {
        air::error::Error::NeedsInput(air::error::MissingInput::DynamicLibrary {
            install_name: DiagName::new(name),
        })
    });
    Ok(air::DynamicLinks {
        libraries,
        unloaded,
    })
}

/// Specialize `decoded` for `req`, linking the request's functions and dynamic libraries.
fn specialize_request(
    decoded: air::Decoded,
    req: &SpecRequest,
    r: &Request<'_>,
    m: &mut Meter,
) -> Result<air::Entry, Error> {
    let linked = linked_modules(&decoded.abi, r.linked, r.shared, m)?;
    let dynamic = dynamic_links(&decoded.module, &linked, &r.dynamic, m)?;
    Ok(air::specialize_dynamic(
        decoded,
        req,
        (&linked, &dynamic),
        m,
    )?)
}

/// Run `f` under `catch_unwind`: a panic is `Internal(Panic)`.
pub fn guarded<T>(f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".to_owned());
            Err(Error::Internal(InternalError::new(
                InternalKind::Panic,
                detail,
            )))
        }
    }
}

/// Compile function `f` of its library with `consts`, linking `linked`, for profile `p`, as the
/// opaque [`CompiledFunction`], from inputs given or derived (`inputs`). No memo inside; the result
/// is keyed by `FunctionCompileKey` for the caller's cache. Its artifact carries the provenance a
/// pipeline checks and the kernel facts its Metal info needs.
pub fn compile_stage(
    f: &Function,
    consts: &FunctionConstantValues,
    links: (&LinkedFunctions, &DynamicLibraries),
    p: &DeviceProfile,
    inputs: InputsFrom<'_>,
    m: &mut Meter,
) -> Result<CompiledFunction, Error> {
    guarded(|| {
        with_request(f, consts, links, inputs, |r| {
            compile_one(r, p, m, SPIRV_WORDS).map(CompiledFunction::new)
        })
    })
}

/// [`compile_stage`] of stage `fd`, reading its specialized entry from `entries` (the one a check
/// or key of the same creation made, else one made there now): the same compile, which decodes
/// and specializes nothing a creation already did.
pub(crate) fn compile_stage_from(
    fd: &FunctionDescriptor,
    p: &DeviceProfile,
    inputs: InputsFrom<'_>,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<CompiledFunction, Error> {
    guarded(|| {
        with_request_shared(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            inputs,
            Shared::Entry(entries, StageAsk::under(fd, inputs)),
            |r| compile_one(r, p, m, SPIRV_WORDS).map(CompiledFunction::new),
        )
    })
}

/// The lowering inputs a compile of stage `fd` under `inputs` uses, and the indices its entry
/// writes ([`RawIndices`]): decode and specialize only (the entry `entries` holds, or one made
/// there now), for a key before compiling (a vertex stage's projection depends on the attributes
/// it reads, a fragment stage's inputs on which indices the vertex stage writes).
pub fn stage_inputs(
    fd: &FunctionDescriptor,
    p: &DeviceProfile,
    inputs: InputsFrom<'_>,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<StageInputs, Error> {
    guarded(|| {
        let ask = StageAsk::under(fd, inputs);
        let specialized = entries.entry(ask, m)?;
        color_inputs_attached(&specialized.spec, inputs)?;
        let spec = &specialized.spec;
        let inputs = lower_inputs_with(spec, inputs, p, Some((entries, ask)), m)?;
        let uniform = entries.uniform_varyings(ask, spec, &inputs, m)?;
        let writes = raw_indices_written(spec, &inputs);
        Ok(StageInputs {
            inputs,
            writes,
            varyings: varyings_written(spec),
            uniform,
        })
    })
}

/// Where the fragment function's push fields start behind vertex stage `fd` compiled under
/// `inputs` on the floor ([`CompiledFunction::fragment_push_base`] of that compile): the end of the
/// push range its plan places, from a selection alone. The entry is decoded and specialized as
/// [`stage_inputs`] does (the one `entries` holds, or one made there now), analyzed and selected;
/// nothing is emitted. A vertex stage is selected once ([`stage_bound`]'s second selection is a
/// kernel's alone), so the plan is the compile's.
pub(crate) fn vertex_push_end(
    fd: &FunctionDescriptor,
    p: &DeviceProfile,
    inputs: InputsFrom<'_>,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<u32, Error> {
    guarded(|| {
        with_request_shared(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            inputs,
            Shared::Entry(entries, StageAsk::under(fd, inputs)),
            |r| {
                m.weighted(weights::REST, |m| {
                    let analyzed = analyze_one(r, p, m)?;
                    let widest = crate::lower::simd::WidestPin::Weighed;
                    let (plan, _) = analyzed.select(p, widest, m)?;
                    let tessellation = crate::lower::tessellation::interface(&plan);
                    Ok(crate::lower::push::fragment_base(&plan.push, tessellation))
                })
            },
        )
    })
}

/// The layout of the argument buffer function `f` takes at buffer `index`, with the function
/// constants `consts` (`newArgumentEncoderWithBufferIndex:`): decode only, reading the entry's
/// `air.struct_type_info` as it stands; and where a function constant decides it (a parameter at
/// the index that one gates, or an index or count one states), specialize with `consts` and no
/// linked functions first, as Metal's function has none.
pub(crate) fn argument_buffer_layout(
    f: &Function,
    consts: &FunctionConstantValues,
    index: u32,
    m: &mut Meter,
) -> Result<ArgumentBufferLayout, ArgumentLayoutError> {
    let (linked, libraries) = (LinkedFunctions::default(), DynamicLibraries::default());
    let inputs = LowerInputs::new();
    let layout = guarded(|| {
        with_request(
            f,
            consts,
            (&linked, &libraries),
            InputsFrom::Given(&inputs),
            |r| {
                let (decoded, req, _) = opened(r, m)?;
                let decoded_layout = {
                    let ep = air::canon::select(&decoded.module, &decoded.abi, &req.entry)?;
                    let ep = std::borrow::Cow::Borrowed(ep);
                    let ep = reflection::with_program_scope(ep, &decoded.module, &decoded.abi, m)?;
                    argument_buffer::entry_layout(&ep.params, &decoded.abi.structs, index, m)
                };
                match decoded_layout {
                    EntryLayout::Done(layout) => Ok(layout),
                    EntryLayout::Specialize => {
                        let spec = air::specialize_linked(decoded, &req, &[], m)?;
                        match argument_buffer::entry_layout(
                            &spec.ep.params,
                            &spec.structs,
                            index,
                            m,
                        ) {
                            EntryLayout::Done(layout) => Ok(layout),
                            EntryLayout::Specialize => Err(Error::Internal(InternalError::new(
                                InternalKind::Invariant,
                                "a specialized entry left its argument buffer to specialization",
                            ))),
                        }
                    }
                }
            },
        )
    });
    match layout {
        Ok(layout) => layout,
        Err(error) => Err(ArgumentLayoutError::Compile(error)),
    }
}

/// Entry point `ep` of `module` as its pipeline binds it: where `open_cl_mode`, a kernel as a
/// pipeline of OpenCL mode binds it (`air::canon::opencl::entry`), its hidden buffers the
/// parameters past the function's own, as specialization appends them; else `ep` itself.
fn bound_entry<'a>(
    module: &air::ir::Module,
    ep: &'a air::abi::EntryPoint,
    open_cl_mode: bool,
) -> Result<std::borrow::Cow<'a, air::abi::EntryPoint>, Error> {
    if !open_cl_mode || !matches!(ep.stage, AbiStage::Kernel { .. }) {
        return Ok(std::borrow::Cow::Borrowed(ep));
    }
    let params = module.func(ep.func).map(|f| f.params.len());
    let first = params.and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
        Error::Internal(InternalError::new(
            InternalKind::Invariant,
            "the entry's function is not in its module",
        ))
    })?;
    // The reflection states each 1D image as the 2D texture Apple's OpenCL binds for it.
    let ep = air::canon::opencl::entry(ep.clone(), first)?;
    Ok(std::borrow::Cow::Owned(ep))
}

/// What a pipeline's reflection states for its stage `fd`, its calls nesting `depth` deep through
/// visible functions (a kernel of OpenCL mode where `open_cl_mode`): the entry's bindings and the attributes it reads, from the entry its
/// constants and linked functions specialize where they decide a binding
/// (`reflection::needs_resolution`) or which arguments it reads
/// (`reflection::specialization_decides_reads`), else from the decoded entry.
pub(crate) fn stage_reflection(
    fd: &FunctionDescriptor,
    depth: u32,
    open_cl_mode: bool,
    m: &mut Meter,
) -> Result<reflection::StageReflection, Error> {
    let mut inputs = LowerInputs::new();
    inputs.max_call_stack_depth = call_stack_input(depth);
    inputs.open_cl_mode = open_cl_mode;
    guarded(|| {
        with_request(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            InputsFrom::Given(&inputs),
            |r| {
                let (decoded, req, by_value) = opened(r, m)?;
                let ep = air::canon::select(&decoded.module, &decoded.abi, &req.entry)?;
                if !reflection::needs_resolution(ep, &decoded.abi.structs)
                    && !reflection::specialization_decides_reads(&decoded.abi)
                {
                    let ep = bound_entry(&decoded.module, ep, req.open_cl_mode)?;
                    let ep = reflection::with_program_scope(ep, &decoded.module, &decoded.abi, m)?;
                    return Ok(reflection::StageReflection {
                        bindings: reflection::bindings(
                            &ep,
                            &decoded.abi.structs,
                            reflection::Channel::Pipeline,
                            &BTreeSet::new(),
                            &by_value,
                        )?,
                        attributes: reflection::read_attributes(&ep)?,
                    });
                }
                let before = reflection::UnspecializedReads::of(&decoded, ep, by_value, m)?;
                let spec = specialize_request(decoded, &req, r, m)?;
                let read = reflection::specialized_reads(&spec, &before)?;
                Ok(reflection::StageReflection {
                    bindings: reflection::bindings(
                        &read,
                        &spec.structs,
                        reflection::Channel::Pipeline,
                        &spec.function_tables,
                        &before.by_value,
                    )?,
                    attributes: reflection::read_attributes(&read)?,
                })
            },
        )
    })
}

/// The specialized entries of pipeline states' stages: each stage's function, with its calls
/// nesting a given depth, is decoded and specialized at most once while the object holds its
/// entry, and every check, key and compile that is given the object reads that one entry.
/// Specializing a large function takes far longer than decoding it (16 ms of an 18 ms decode
/// and specialization, measured), and a render state's creation asks for each stage's entry for its
/// key (`Device::render_variant_key`) and again for its compile.
///
/// **One object serves many creations.** Nothing in an entry depends on the pipeline state it was
/// asked for: it is the function, its constants, its linked functions and its dynamic libraries
/// alone (the device's profile does not reach it either, which is why a consumer may share one
/// object across its devices). So a consumer that keeps one object and gives it to every creation
/// specializes each stage once however many states it makes of it -- a sweep of pipeline states
/// over one vertex-and-fragment pair decodes and specializes its two functions once rather than
/// twice a state. Entries are told apart by what specializing them reads, their functions and
/// libraries by hash, so one object given to steps of different descriptors stays exact, and one
/// that outlives a program's functions keeps none of their bitcode.
///
/// **The module decodes too.** Decoding a module reads its bitcode and nothing else: which entry
/// of it is being compiled, and with which constants and linked functions, reaches no part of the
/// decode. So the object keeps the decode of each module it reads, by the module's AIR hash (the
/// function's `FunctionInfo::air_hash`, which its library states without decoding), and every
/// later ask over the same bytes copies that decode instead of reading the bitstream, the bitcode
/// records and the AIR metadata ABI again. A library of six entries decodes once rather than six
/// times, and the same function asked for at two call-stack depths, with two sets of constants,
/// or for whether its entry returns a value ([`RenderPipelineDescriptor::vertex_returns_value`])
/// and then an entry, decodes once rather than twice. The same work happens
/// at the same time for the same inputs: the whole module is decoded, with every entry's argument
/// metadata, by the first ask that needs it.
///
/// **Equal entries are one.** A function constant whose value folds away leaves the entry another
/// value left. Stages that differ in their constants alone and specialize to the same entry share
/// it, and with it all that is kept beside it: the entry ordered, what a lowering reads of it, and
/// the last lowering made of it, which a compile under the same inputs takes under its own key.
///
/// **Charged as made.** An ask that finds what an earlier ask made is charged what making it
/// charged (`Spent`: its work units, its ledger peak and the ledger bytes it holds), though
/// nothing is made again. So the object spares time and never budget: a compile's answer under
/// its budget, a refusal at a cap included, is the same whether its entry or its decode was made
/// or found, and the same as a compile's that shares nothing
/// (`Device::compile_function`).
///
/// **Bounded.** It keeps at most 128 specialized entries, each under at most 128 stages, and at most
/// 64 MiB of them (each entry counted as the ledger bytes specializing it held, with those of what
/// is kept beside it), at most 64 module decodes and 32 MiB of them (each counted as the ledger
/// bytes decoding it held), and at most 128 vertex push-end placements and 128 vertex uniform-varying sets; past any of those,
/// the least recently used go, so an object that outlives one creation never grows without bound.
/// A refusal is not kept: the next ask makes it again.
pub struct StageEntries {
    /// The specialized entries, each with what a compile makes of it beside it.
    entries: KeptList<StageKey, StageEntry>,
    /// The module decodes, by the SHA-256 of the module's bitcode: the function's AIR hash, which
    /// its library states without decoding anything (a metallib's verified `HASH`, or a module's
    /// own hash, which every entry of it carries), and which decides the decode completely.
    decodes: KeptList<Hash256, Arc<air::Decoded>>,
    /// The vertex push-end placements, by the vertex stage's [`FunctionCompileKey`] and its
    /// `PerInstance` and `Constant` stepped attributes before any is left out.
    push_ends: KeptList<(FunctionCompileKey, Vec<u32>), u32>,
    /// The vertex uniform-varying sets, by the stage and its stepped attribute parameters. The
    /// specialized entry and the ordered one (`stage_inputs`, `analyze_one`) have one set:
    /// ordering moves stores, and the analysis reads values, branches and returns.
    uniform_varyings: KeptList<(StageKey, Vec<u32>), BTreeSet<VaryingKey>>,
    /// The entries ordered ([`StageEntries::ordered`]), and the asks for one.
    #[cfg(test)]
    orders: [std::sync::atomic::AtomicU64; 2],
    /// The lowerings made ([`StageEntries::artifact`]).
    #[cfg(test)]
    lowerings: std::sync::atomic::AtomicU64,
}

impl Default for StageEntries {
    fn default() -> StageEntries {
        StageEntries {
            entries: KeptList {
                same: StageEntry::same,
                ..KeptList::new(KEPT_ENTRIES, KEPT_ENTRY_BYTES)
            },
            decodes: KeptList::new(KEPT_DECODES, KEPT_DECODE_BYTES),
            push_ends: KeptList::new(KEPT_PUSH_ENDS, u64::MAX),
            uniform_varyings: KeptList::new(KEPT_UNIFORM_VARYINGS, u64::MAX),
            #[cfg(test)]
            orders: Default::default(),
            #[cfg(test)]
            lowerings: Default::default(),
        }
    }
}

/// The most entries one [`StageEntries`] keeps, whatever their sizes. One creation asks for at
/// most three (its stages); a desktop's compositor and its applications interleave the creations
/// of some hundred functions, each asked for again within them. The search is a scan that reads a
/// hash a row.
pub(crate) const KEPT_ENTRIES: usize = 128;

/// The most bytes of specialized entries one [`StageEntries`] keeps: 64 MiB, each entry counted
/// as the ledger bytes specializing it held. One translation attempt may use 500 MiB, so
/// an object shared between creations holds a fraction of one attempt's room.
pub(crate) const KEPT_ENTRY_BYTES: u64 = 64 << 20;

/// The most module decodes one [`StageEntries`] keeps, whatever their sizes: enough for the modules
/// a few kernels link (a machine-learning kernel links up to 18 functions, each of a small module of
/// its own) beside those of the stages themselves, while [`KEPT_DECODE_BYTES`] bounds their bytes.
pub(crate) const KEPT_DECODES: usize = 64;

/// The most bytes of module decodes one [`StageEntries`] keeps: 32 MiB, each decode counted as
/// the ledger bytes decoding it held. Half the entries' room, and a sixteenth of one
/// translation attempt's 500 MiB.
pub(crate) const KEPT_DECODE_BYTES: u64 = 32 << 20;

/// The most vertex push-end results one [`StageEntries`] keeps: each entry is only a key digest,
/// its pre-elision stepped attribute indices, `u32` push base, and `Spent`, so keeping them
/// whatever their entries' bytes preserves floor push-base reuse across larger pipeline sweeps even
/// after specialized AIR entries rotate.
pub(crate) const KEPT_PUSH_ENDS: usize = 128;

/// The most uniform-varying sets one [`StageEntries`] keeps: each entry is only the stage's
/// key, stepped vertex parameter indices, the small `BTreeSet<VaryingKey>` result, and `Spent`,
/// so keeping them whatever their entries' bytes avoids re-running `Uniformity::among_primitive` across
/// pipeline state sweeps.
pub(crate) const KEPT_UNIFORM_VARYINGS: usize = 128;

/// One list of a [`StageEntries`]: what was made for each key, within a count and a byte bound.
struct KeptList<K, V> {
    /// The most rows, and the most keys of one.
    most: usize,
    most_bytes: u64,
    /// Whether two values, each made for its key, are one: the list then keeps the first alone,
    /// under both keys.
    same: fn((&K, &V), (&K, &V)) -> bool,
    kept: std::sync::Mutex<Kept<K, V>>,
}

/// What a [`KeptList`] holds, the least recently used first, with the bytes the rows count and how
/// many values it has made and found over its whole life.
struct Kept<K, V> {
    rows: Vec<KeptRow<K, V>>,
    bytes: u64,
    made: u64,
    found: u64,
}

/// One value of a [`KeptList`].
struct KeptRow<K, V> {
    /// The keys it was made for, the least recently used first, each with what making the value for
    /// it charged, which every ask that finds it by the key is charged.
    keys: Vec<(K, Spent)>,
    value: V,
    /// What the byte bound counts of it: the ledger bytes making it held, and those of what is
    /// kept beside it ([`StageEntries::beside`]).
    bytes: u64,
}

impl<K, V: Clone> KeptList<K, V> {
    fn new(most: usize, most_bytes: u64) -> KeptList<K, V> {
        KeptList {
            most,
            most_bytes,
            same: |_, _| false,
            kept: std::sync::Mutex::new(Kept {
                rows: Vec::new(),
                bytes: 0,
                made: 0,
                found: 0,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Kept<K, V>> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// How many values it has made, and how many asks found one made before, over its whole life.
    fn counts(&self) -> (u64, u64) {
        let kept = self.lock();
        (kept.made, kept.found)
    }

    /// The value whose key `is` names, `key` its owned form: the one an earlier ask made, charged
    /// to `m` what making it charged, else one `make` makes now under `m`, and kept. A refusal is
    /// not kept: the next ask makes it again.
    fn get_or_make<E: From<air::error::Error>>(
        &self,
        is: impl Fn(&K) -> bool,
        key: impl FnOnce() -> K,
        m: &mut Meter,
        make: impl FnOnce(&mut Meter) -> Result<V, E>,
    ) -> Result<V, E> {
        let found = self.lock().take(&is);
        if let Some((value, spent)) = found {
            m.spend(spent)?;
            return Ok(value);
        }
        let (value, spent) = m.measured(make)?;
        let mut kept = self.lock();
        // Another caller may have made the same value meanwhile: the key decides it, so the two
        // share that one.
        if let Some((theirs, _)) = kept.take(&is) {
            return Ok(theirs);
        }
        kept.made += 1;
        let key = key();
        // One made for another key may be the same value: the two keys share that one.
        let one = |row: &KeptRow<K, V>| {
            (row.keys.last()).is_some_and(|(k, _)| (self.same)((k, &row.value), (&key, &value)))
        };
        if let Some(at) = kept.rows.iter().position(one) {
            let mut row = kept.rows.remove(at);
            if row.keys.len() >= self.most {
                row.keys.remove(0);
            }
            row.keys.push((key, spent));
            let value = row.value.clone();
            kept.rows.push(row);
            return Ok(value);
        }
        kept.bytes = kept.bytes.saturating_add(spent.held());
        kept.rows.push(KeptRow {
            keys: vec![(key, spent)],
            value: value.clone(),
            bytes: spent.held(),
        });
        self.evict(&mut kept);
        Ok(value)
    }

    /// Drop the least recently used rows until the bounds hold, never the last one: the ask that is
    /// made now has it.
    fn evict(&self, kept: &mut Kept<K, V>) {
        while kept.rows.len() > 1 && (kept.rows.len() > self.most || kept.bytes > self.most_bytes) {
            let gone = kept.rows.remove(0);
            kept.bytes = kept.bytes.saturating_sub(gone.bytes);
        }
    }
}

impl<K, V: Clone> Kept<K, V> {
    /// The row of the key `is` names, it and the key made the most recently used: `None` where none
    /// is held.
    fn used(&mut self, is: impl Fn(&K) -> bool) -> Option<&mut KeptRow<K, V>> {
        let of = |row: &KeptRow<K, V>| row.keys.iter().position(|(key, _)| is(key));
        let (at, key) =
            (self.rows.iter().enumerate()).find_map(|(at, row)| Some((at, of(row)?)))?;
        let mut row = self.rows.remove(at);
        let key = row.keys.remove(key);
        row.keys.push(key);
        self.rows.push(row);
        self.rows.last_mut()
    }

    /// The value whose key `is` names, counted found, with what making it charged.
    fn take(&mut self, is: impl Fn(&K) -> bool) -> Option<(V, Spent)> {
        let row = self.used(is)?;
        let (_, spent) = row.keys.last()?;
        let found = (row.value.clone(), *spent);
        self.found += 1;
        Some(found)
    }
}

/// What tells one stage's entry from another's: everything that specializes it, its functions and
/// libraries by hash, so what is kept under it holds no module of the program's.
struct StageKey {
    /// The content hash of the function's library, and the function's index in it.
    function: (Hash256, u32),
    constants: FunctionConstantValues,
    /// What it links; `None` where it links nothing.
    links: Option<Box<StageLinks>>,
    depth: u32,
    /// Specialized as the kernel of a compute pipeline of OpenCL mode.
    open_cl_mode: bool,
}

/// What a stage links, its functions and dynamic libraries by hash. An ask is compared with it
/// field by field, which costs a fraction of digesting what the ask links.
#[derive(PartialEq, Eq)]
struct StageLinks {
    /// `functions`, `private_functions` and `binary_functions`.
    lists: [Vec<StageLink>; 3],
    groups: Vec<(String, Vec<StageLink>)>,
    /// The content hash of each preloaded library, which decides its install name.
    preloaded: Vec<Hash256>,
    /// The install name each loaded library was loaded for, with its content hash.
    loaded: Vec<(String, Hash256)>,
}

impl StageLinks {
    /// What stage `fd` links; `None` where it links nothing.
    fn of(fd: &FunctionDescriptor) -> Option<Box<StageLinks>> {
        let FunctionDescriptor {
            linked, libraries, ..
        } = fd;
        if linked.is_empty() && libraries.is_empty() {
            return None;
        }
        let list = |given: &[LinkedFunction]| given.iter().map(StageLink::of).collect();
        let hash = |library: &DynamicLibrary| *library.library().content_hash();
        Some(Box::new(StageLinks {
            lists: [
                &linked.functions,
                &linked.private_functions,
                &linked.binary_functions,
            ]
            .map(|given| list(given)),
            groups: (linked.groups.iter())
                .map(|(name, given)| (name.clone(), list(given)))
                .collect(),
            preloaded: libraries.preloaded.iter().map(hash).collect(),
            loaded: (libraries.loaded.iter())
                .map(|(name, library)| (name.clone(), hash(library)))
                .collect(),
        }))
    }

    /// Whether stage `fd` links the same.
    fn are(&self, fd: &FunctionDescriptor) -> bool {
        let FunctionDescriptor {
            linked, libraries, ..
        } = fd;
        let list = |kept: &[StageLink], given: &[LinkedFunction]| {
            kept.len() == given.len() && kept.iter().zip(given).all(|(kept, given)| kept.is(given))
        };
        let hash = |kept: &Hash256, given: &DynamicLibrary| kept == given.library().content_hash();
        let [functions, private_functions, binary_functions] = &self.lists;
        list(functions, &linked.functions)
            && list(private_functions, &linked.private_functions)
            && list(binary_functions, &linked.binary_functions)
            && self.groups.len() == linked.groups.len()
            && (self.groups.iter().zip(&linked.groups))
                .all(|((name, kept), (of, given))| name == of && list(kept, given))
            && self.preloaded.len() == libraries.preloaded.len()
            && (self.preloaded.iter().zip(&libraries.preloaded))
                .all(|(kept, given)| hash(kept, given))
            && self.loaded.len() == libraries.loaded.len()
            && (self.loaded.iter().zip(&libraries.loaded))
                .all(|((name, kept), (of, given))| name == of && hash(kept, given))
    }
}

/// One linked function of [`StageLinks`]: what specializes the stage of a [`LinkedFunction`].
#[derive(PartialEq, Eq)]
struct StageLink {
    /// The content hash of the function's library, and the function's index in it.
    function: (Hash256, u32),
    specialized_name: Option<String>,
    specialized: bool,
    constants: FunctionConstantValues,
}

impl StageLink {
    fn of(f: &LinkedFunction) -> StageLink {
        let (library, index) = f.function.place();
        StageLink {
            function: (*library, index),
            specialized_name: f.other_name().map(str::to_owned),
            specialized: f.specialized,
            constants: f.constants.clone(),
        }
    }

    /// Whether `f` is the function.
    fn is(&self, f: &LinkedFunction) -> bool {
        let (library, index) = f.function.place();
        self.function.1 == index
            && self.function.0 == *library
            && self.specialized == f.specialized
            && self.specialized_name.as_deref() == f.other_name()
            && self.constants == f.constants
    }
}

/// An ask for a stage: its [`StageKey`], the function borrowed.
#[derive(Clone, Copy)]
struct StageAsk<'a> {
    fd: &'a FunctionDescriptor,
    depth: u32,
    open_cl_mode: bool,
}

impl<'a> StageAsk<'a> {
    /// Stage `fd`, its calls nesting `depth` deep through visible functions (0 is taken as 1,
    /// Metal's default), as the kernel of a pipeline of OpenCL mode where `open_cl_mode` says so.
    fn of(fd: &'a FunctionDescriptor, depth: u32, open_cl_mode: bool) -> StageAsk<'a> {
        StageAsk {
            fd,
            depth: depth.max(1),
            open_cl_mode,
        }
    }

    /// Stage `fd` as a compile under `inputs` specializes it.
    fn under(fd: &'a FunctionDescriptor, inputs: InputsFrom<'_>) -> StageAsk<'a> {
        StageAsk::of(fd, inputs.call_stack_depth(), inputs.open_cl_mode())
    }

    /// Whether `key` is the stage's.
    fn is(&self, key: &StageKey) -> bool {
        let (library, index) = self.fd.function.place();
        key.depth == self.depth
            && key.open_cl_mode == self.open_cl_mode
            && key.function.1 == index
            && key.function.0 == *library
            && key.constants == self.fd.constants
            && match &key.links {
                Some(links) => links.are(self.fd),
                None => self.fd.linked.is_empty() && self.fd.libraries.is_empty(),
            }
    }

    fn key(&self) -> StageKey {
        let (library, index) = self.fd.function.place();
        StageKey {
            function: (*library, index),
            constants: self.fd.constants.clone(),
            links: StageLinks::of(self.fd),
            depth: self.depth,
            open_cl_mode: self.open_cl_mode,
        }
    }
}

/// One specialized entry of [`StageEntries`], and what a compile makes of it, each with what making
/// it charged.
#[derive(Clone)]
struct StageEntry {
    specialized: Arc<Specialized>,
    /// The entry ordered ([`order_specialized`]), once asked.
    ordered: Option<(Arc<Specialized>, Spent)>,
    /// What a lowering reads of the ordered entry whatever inputs it lowers under, for the last
    /// profile that asked, by the profile's fingerprint.
    analysis: Option<((Hash256, Arc<EntryAnalysis>), Spent)>,
    /// The last lowering of it.
    lowered: Option<(Lowered, Spent)>,
}

/// A lowering of a stage's entry, with the inputs (canonical) and the profile (its fingerprint) it
/// was lowered under.
#[derive(Clone)]
struct Lowered {
    under: Arc<(LowerInputs, Hash256)>,
    artifact: Arc<FunctionArtifact>,
}

impl StageEntry {
    /// Whether the entries of two stages are one entry: the stages differ in their constants alone,
    /// and those left the same code ([`Specialized::same`]).
    fn same((a, x): (&StageKey, &StageEntry), (b, y): (&StageKey, &StageEntry)) -> bool {
        let StageKey {
            function,
            constants: _,
            links,
            depth,
            open_cl_mode,
        } = a;
        *function == b.function
            && *links == b.links
            && *depth == b.depth
            && *open_cl_mode == b.open_cl_mode
            && x.specialized.same(&y.specialized)
    }
}

impl std::fmt::Debug for StageEntries {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let made = self.entries.lock().rows.len();
        f.debug_struct("StageEntries").field("made", &made).finish()
    }
}

impl StageEntries {
    /// No entry made yet.
    pub fn new() -> StageEntries {
        StageEntries::default()
    }

    /// How many entries it has specialized, and how many asks found one an earlier ask made, over
    /// its whole life (neither ever falls). A consumer that gives one object to every pipeline
    /// creation reads the entries it spared in the second.
    pub fn counts(&self) -> (u64, u64) {
        self.entries.counts()
    }

    /// What it holds now: its specialized entries, its module decodes, and the bytes both hold
    /// (each counted as the ledger bytes making it held, as its bounds count them). Each falls as
    /// the least recently used go.
    pub fn held(&self) -> (u64, u64, u64) {
        let entries = self.entries.lock();
        let (held, bytes) = (entries.rows.len() as u64, entries.bytes);
        drop(entries);
        let decodes = self.decodes.lock();
        (held, decodes.rows.len() as u64, bytes + decodes.bytes)
    }

    /// How many module decodes it has read of bitcode, and how many asks copied a decode an
    /// earlier ask had read, over its whole life (neither ever falls). Every entry it specializes
    /// and every read of whether one returns a value needs its module's decode, so the entries of one
    /// library, and the descriptors and depths of one function, read one decode between them.
    #[cfg(test)]
    pub(crate) fn decodes(&self) -> (u64, u64) {
        self.decodes.counts()
    }

    /// The decode of the module whose AIR hash is `air_hash`, whose bitcode is `bitcode`: the one
    /// an earlier ask read, charged to `m` what reading it charged, else one read now under `m`
    /// and kept. A refusal is not kept: the next ask reads it again.
    fn module(
        &self,
        air_hash: &Hash256,
        bitcode: &[u8],
        m: &mut Meter,
    ) -> Result<Arc<air::Decoded>, air::error::Error> {
        self.decodes.get_or_make(
            |hash| hash == air_hash,
            || *air_hash,
            m,
            |m| Ok(Arc::new(air::decode(bitcode, m)?)),
        )
    }

    /// The entry of stage `fd`, its calls nesting `depth` deep through visible functions (0 is
    /// taken as 1, Metal's default), as the kernel of a pipeline of OpenCL mode where
    /// `open_cl_mode` says so, specialized as a compile specializes it before lowering
    /// (its constants bound, its linked functions resolved, its calls inlined, SCCP run), with
    /// what a compile takes beside it (The AIR hash, the entry name, what its code read before, so
    /// a compile of the stage reads it too, [`specialize_one`]): the one made before, charged to
    /// `m` what making it charged, else made now under `m`. A refusal is not kept: the next ask
    /// makes it again.
    pub(crate) fn specialized(
        &self,
        fd: &FunctionDescriptor,
        depth: u32,
        open_cl_mode: bool,
        m: &mut Meter,
    ) -> Result<Arc<Specialized>, Error> {
        self.entry(StageAsk::of(fd, depth, open_cl_mode), m)
    }

    /// [`StageEntries::specialized`] of the stage `ask` names.
    fn entry(&self, ask: StageAsk<'_>, m: &mut Meter) -> Result<Arc<Specialized>, Error> {
        let make = |m: &mut Meter| -> Result<StageEntry, Error> {
            let mut inputs = LowerInputs::new();
            inputs.max_call_stack_depth = call_stack_input(ask.depth);
            inputs.open_cl_mode = ask.open_cl_mode;
            let specialized = with_request_shared(
                &ask.fd.function,
                &ask.fd.constants,
                (&ask.fd.linked, &ask.fd.libraries),
                InputsFrom::Given(&inputs),
                Shared::Decode(self),
                |r| specialize_one(r, m),
            )?;
            Ok(StageEntry {
                specialized: Arc::new(specialized),
                ordered: None,
                analysis: None,
                lowered: None,
            })
        };
        let entry = (self.entries).get_or_make(|key| ask.is(key), || ask.key(), m, make)?;
        Ok(entry.specialized)
    }

    /// What a compile makes of the entry of `ask`, kept beside it in `slot`: the one an earlier ask
    /// made where it `fits`, charged to `m` what making it charged, else one `make` makes now under
    /// `m`, and kept in place of the one there while the entry itself is held. A refusal is not kept:
    /// the next ask makes it again.
    fn beside<T: Clone>(
        &self,
        ask: StageAsk<'_>,
        m: &mut Meter,
        slot: impl Fn(&mut StageEntry) -> &mut Option<(T, Spent)>,
        fits: impl Fn(&T) -> bool,
        make: impl FnOnce(&mut Meter) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let held = |kept: &mut Kept<StageKey, StageEntry>| {
            let row = kept.used(|key| ask.is(key))?;
            slot(&mut row.value)
                .clone()
                .filter(|(value, _)| fits(value))
        };
        let found = held(&mut self.entries.lock());
        if let Some((value, spent)) = found {
            m.spend(spent)?;
            return Ok(value);
        }
        let (value, spent) = m.measured(make)?;
        let mut kept = self.entries.lock();
        // Another caller may have made it meanwhile: the two share one.
        if let Some((theirs, _)) = held(&mut kept) {
            return Ok(theirs);
        }
        if let Some(row) = kept.used(|key| ask.is(key)) {
            let gone = slot(&mut row.value).replace((value.clone(), spent));
            let gone = gone.map_or(0, |(_, spent)| spent.held());
            row.bytes = row.bytes.saturating_sub(gone).saturating_add(spent.held());
            kept.bytes = kept.bytes.saturating_sub(gone).saturating_add(spent.held());
            self.entries.evict(&mut kept);
        }
        Ok(value)
    }

    /// The entry of the stage `ask` names as [`StageEntries::entry`] gives it, ordered
    /// ([`order_specialized`]): the one ordered before, charged to `m` what specializing and
    /// ordering it charged, else ordered now under `m` and kept beside the specialized entry. A
    /// creation's check of the partition its kernel observes ([`kernel_observes_partition`]) and
    /// its compile ask for it alike, so the compile orders nothing again. A refusal is not kept:
    /// the next ask orders it again.
    fn ordered(&self, ask: StageAsk<'_>, m: &mut Meter) -> Result<Arc<Specialized>, Error> {
        let specialized = self.entry(ask, m)?;
        let ordered = self.beside(
            ask,
            m,
            |entry| &mut entry.ordered,
            |_| true,
            |m| {
                let ordered = order_specialized(Specialized::clone(&specialized), m)?;
                #[cfg(test)]
                self.orders[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(Arc::new(ordered))
            },
        )?;
        #[cfg(test)]
        self.orders[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(ordered)
    }

    /// What a lowering for profile `p` reads of the entry [`StageEntries::ordered`] gave for the
    /// stage `ask` names, `spec`, whatever inputs it lowers under ([`EntryAnalysis`]): the one made
    /// before, charged to `m` what making it charged, else made now under `m` and kept beside the
    /// ordered entry. A kernel's variants and its plain module, and a function's lowerings for
    /// several states, read one. A refusal is not kept.
    fn analysis(
        &self,
        ask: StageAsk<'_>,
        spec: &air::Entry,
        p: &DeviceProfile,
        m: &mut Meter,
    ) -> Result<Arc<EntryAnalysis>, Error> {
        let profile = p.fingerprint();
        let (_, analysis) = self.beside(
            ask,
            m,
            |entry| &mut entry.analysis,
            |(of, _)| *of == profile,
            |m| Ok((profile, Arc::new(EntryAnalysis::of(spec, p, m)?))),
        )?;
        Ok(analysis)
    }

    /// The lowering of the stage `ask` names that `analyzed` reads for profile `p`: the last one of
    /// its entry where it was made under the same inputs, for this stage or one that shares the
    /// entry, charged to `m` what making it charged and stated under this stage's key, else one
    /// `make` makes now under `m`, kept beside the entry in place of the last. A refusal is not kept.
    ///
    /// A lowering reads nothing of its stage but the entry, what [`StageEntry::same`] compares beside
    /// it, the inputs and the profile; its key alone reads the constants.
    fn artifact(
        &self,
        ask: StageAsk<'_>,
        analyzed: Analyzed,
        p: &DeviceProfile,
        m: &mut Meter,
        make: impl FnOnce(Analyzed, &mut Meter) -> Result<Arc<FunctionArtifact>, Error>,
    ) -> Result<Arc<FunctionArtifact>, Error> {
        let key = analyzed.key;
        let under = (key::canonical_inputs(&analyzed.inputs), p.fingerprint());
        let Lowered { artifact, .. } = self.beside(
            ask,
            m,
            |entry| &mut entry.lowered,
            |lowered| *lowered.under == under,
            |m| {
                let artifact = make(analyzed, m)?;
                #[cfg(test)]
                (self.lowerings).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let under = Arc::new(under.clone());
                Ok(Lowered { under, artifact })
            },
        )?;
        if artifact.key == key {
            return Ok(artifact);
        }
        Ok(Arc::new(FunctionArtifact {
            key,
            ..FunctionArtifact::clone(&artifact)
        }))
    }

    /// How many lowerings it has made, over its whole life.
    #[cfg(test)]
    pub(crate) fn lowerings(&self) -> u64 {
        self.lowerings.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How many entries it has ordered, and how many asks found one ordered before, over its
    /// whole life (neither ever falls).
    #[cfg(test)]
    pub(crate) fn orders(&self) -> (u64, u64) {
        let [made, asked] =
            (self.orders.each_ref()).map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        (made, asked - made)
    }

    /// The vertex stage's fragment push base under `(vertex_key, stepped)`: the one computed
    /// before, charged to `m` what computing it charged, else computed now under `m` and kept. A
    /// refusal is not kept: the next ask computes it again.
    pub(crate) fn push_end(
        &self,
        vertex_key: FunctionCompileKey,
        stepped: &[u32],
        m: &mut Meter,
        compute: impl FnOnce(&mut Meter) -> Result<u32, Error>,
    ) -> Result<u32, Error> {
        self.push_ends.get_or_make(
            |(key, of)| *key == vertex_key && of == stepped,
            || (vertex_key, stepped.to_vec()),
            m,
            compute,
        )
    }

    /// How many vertex functions it has planned for where their push fields end alone, and how many
    /// asks found an earlier plan's answer, over its whole life (neither ever falls):
    /// [`Device::render_variant_key`](crate::device::Device::render_variant_key) plans one for each
    /// `Function` vertex stage, whose compile plans it again.
    pub fn push_ends(&self) -> (u64, u64) {
        self.push_ends.counts()
    }

    /// The uniform user varyings written by `spec` under `inputs`, cached by the stage `ask`
    /// names and the stepped attributes with exact [`Meter`] charge replay, the work
    /// weighing [`weights::REST`] whoever asks. Skips locking when `spec` has no uniform-varying
    /// candidates (e.g. non-vertex stages or void/bodyless functions).
    fn uniform_varyings(
        &self,
        ask: StageAsk<'_>,
        spec: &air::Entry,
        inputs: &LowerInputs,
        m: &mut Meter,
    ) -> Result<BTreeSet<VaryingKey>, Error> {
        if !crate::lower::stage_io::has_uniform_varying_candidates(spec) {
            return Ok(BTreeSet::new());
        }
        let stepped = crate::lower::stage_io::uniform_varyings_stepped(spec, inputs);
        self.uniform_varyings.get_or_make(
            |(key, of)| *of == stepped && ask.is(key),
            || (ask.key(), stepped.clone()),
            m,
            |m| uniform_varyings(spec, inputs, m),
        )
    }

    /// How many uniform-varying analyses it has computed vs reused, over its whole life.
    #[cfg(test)]
    pub(crate) fn uniform_varyings_counts(&self) -> (u64, u64) {
        self.uniform_varyings.counts()
    }
}

/// The uniform user varyings vertex entry `spec` writes under `inputs`
/// ([`crate::lower::stage_io::uniform_varyings`]), the work weighing [`weights::REST`].
fn uniform_varyings(
    spec: &air::Entry,
    inputs: &LowerInputs,
    m: &mut Meter,
) -> Result<BTreeSet<VaryingKey>, Error> {
    m.weighted(weights::REST, |m| {
        crate::lower::stage_io::uniform_varyings(spec, inputs, m)
    })
}

/// [`FunctionDescriptor::needs_specialization`] under `m`: a module function's constants read
/// from `entries`' module decode, whose code a compile of the stage through the same object copies.
pub(crate) fn stage_needs_specialization(
    fd: &FunctionDescriptor,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<bool, Error> {
    if fd.specialized || !fd.constants.is_empty() {
        return Ok(false);
    }
    let air_hash = fd.function.info().air_hash;
    let constants = fd
        .function
        .constants_dictionary_with(|bitcode, m| Ok(entries.module(&air_hash, bitcode, m)?), m)?;
    Ok(!constants.is_empty())
}

/// Whether the entry of stage `fd` returns a value: its function's return type is not `void`. It
/// reads the decode `entries` holds of the module, or decodes it there now, and specializes
/// nothing, so the stage's compile through the same object decodes nothing again.
pub(crate) fn stage_returns_value(
    fd: &FunctionDescriptor,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<bool, Error> {
    let inputs = LowerInputs::new();
    guarded(|| {
        with_request_shared(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            InputsFrom::Given(&inputs),
            Shared::Decode(entries),
            |r| {
                let decoded = r.shared.decode(&r.air_hash, r.bitcode, m)?;
                if let Some(c) = r.container {
                    // The check records the container's constant types, in a copy nothing reads.
                    (decoded.abi.clone()).check_container(&decoded.module, c, m)?;
                }
                let entry = spec_request(&decoded, r.entry, r.consts)?.entry;
                let ep = air::canon::select(&decoded.module, &decoded.abi, &entry)?;
                let types = decoded.module.types();
                match decoded.module.func(ep.func).and_then(|f| types.get(f.ty)) {
                    Some(air::ir::Type::Function { ret, .. }) => {
                        Ok(!matches!(types.get(*ret), Some(air::ir::Type::Void)))
                    }
                    _ => Err(Error::Internal(InternalError::new(
                        InternalKind::Invariant,
                        "an entry whose type is not a function",
                    ))),
                }
            },
        )
    })
}

/// What `MTLFunction` states about function `f` made with the constant values `consts`
/// (`newFunctionWithName:constantValues:error:`): the entry's properties from its AIR, after
/// specialization where a constant decides one of its inputs, so an attribute a constant gates
/// off is left out, as Metal leaves it out, and a stage input the specialized code never reads is
/// inactive.
pub(crate) fn specialized_properties(
    f: &Function,
    consts: &FunctionConstantValues,
    m: &mut Meter,
) -> Result<reflection::FunctionProperties, Error> {
    let (linked, libraries) = (LinkedFunctions::default(), DynamicLibraries::default());
    let inputs = LowerInputs::new();
    guarded(|| {
        with_request(
            f,
            consts,
            (&linked, &libraries),
            InputsFrom::Given(&inputs),
            |r| {
                let (decoded, req, by_value) = opened(r, m)?;
                let ep = air::canon::select(&decoded.module, &decoded.abi, &req.entry)?;
                if !reflection::needs_resolution(ep, &decoded.abi.structs)
                    && !reflection::specialization_decides_reads(&decoded.abi)
                {
                    return reflection::entry_properties(ep);
                }
                let before = reflection::UnspecializedReads::of(&decoded, ep, by_value, m)?;
                let spec = air::specialize_linked(decoded, &req, &[], m)?;
                reflection::entry_properties(&reflection::specialized_reads(&spec, &before)?)
            },
        )
    })
}

/// The user varyings the specialized entry `spec` writes (a vertex function's outputs).
fn varyings_written(spec: &air::Entry) -> BTreeSet<VaryingKey> {
    spec.ep
        .outputs
        .iter()
        .filter_map(|o| match &o.role {
            OutputRole::VertexOutput(key) => Some(VaryingKey::user(&key.0)),
            _ => None,
        })
        .collect()
}

/// The keys of the specialized fragment entry `spec`'s inputs it interpolates (`center`,
/// `centroid` or `sample`, with or without perspective) whose type is `float` or `half` or a
/// vector of either: those a uniform vertex output lets it read flat
/// (`LoweringInputs::uniform_varyings`). An integer or `bool` input is flat already, and a
/// `bfloat` one's interpolation by Metal is not measured.
fn interpolated_float_inputs(spec: &air::Entry) -> impl Iterator<Item = VaryingKey> + '_ {
    use crate::air::abi::Interpolation as AirInterp;
    use crate::air::ir::Type;
    let params = param_types(spec);
    let float = |ty| matches!(varying_shape(spec, ty), Some((Type::Float | Type::Half, _)));
    spec.ep.params.iter().filter_map(move |b| match &b.role {
        ParamRole::FragmentInput(v)
            if matches!(v.interpolation, AirInterp::Smooth { .. })
                && params.get(b.param as usize).is_some_and(|&t| float(t)) =>
        {
            Some(VaryingKey::user(&v.key.0))
        }
        _ => None,
    })
}

/// The indices the specialized entry `spec` writes under `inputs`: a vertex function compiled
/// under `LoweringInputs::primitive_id_varying` writes the primitive ID's varying, one under
/// `LoweringInputs::indirect_records` the indirect command's.
fn raw_indices_written(spec: &air::Entry, inputs: &LowerInputs) -> RawIndices {
    let writes = |f: fn(&OutputRole) -> bool| spec.ep.outputs.iter().any(|o| f(&o.role));
    RawIndices {
        viewport: writes(|r| matches!(r, OutputRole::ViewportArrayIndex)),
        layer: writes(|r| matches!(r, OutputRole::RenderTargetArrayIndex)),
        primitive_id: inputs.primitive_id_varying
            && matches!(spec.ep.stage, AbiStage::Vertex { .. }),
        command: inputs.indirect_records && matches!(spec.ep.stage, AbiStage::Vertex { .. }),
    }
}

/// The varying keys the specialized fragment entry
/// `spec` declares inputs of under `inputs`: its user varyings, and the raw indices it reads from
/// their varyings (`LoweringInputs::viewport_index_varying`,
/// `LoweringInputs::render_target_array_index_varying`).
fn varyings_read<'a>(
    spec: &'a air::Entry,
    inputs: &LowerInputs,
) -> impl Iterator<Item = VaryingKey> + 'a {
    let raw = [
        (inputs.viewport_index_varying, VaryingKey::viewport_index()),
        (
            inputs.render_target_array_index_varying,
            VaryingKey::render_target_array_index(),
        ),
        (inputs.primitive_id_varying, VaryingKey::primitive_id()),
        (inputs.indirect_records, VaryingKey::indirect_command()),
    ];
    spec.ep
        .params
        .iter()
        .filter_map(|b| match &b.role {
            ParamRole::FragmentInput(v) => Some(VaryingKey::user(&v.key.0)),
            _ => None,
        })
        .chain(raw.into_iter().filter_map(|(read, k)| read.then_some(k)))
}

/// The indices the specialized entry `spec` reads.
fn raw_indices_read(spec: &air::Entry) -> RawIndices {
    use crate::air::abi::Builtin;
    let reads = |b: Builtin| {
        spec.ep
            .params
            .iter()
            .any(|p| p.role == ParamRole::Builtin(b))
    };
    RawIndices {
        viewport: reads(Builtin::ViewportArrayIndex),
        layer: reads(Builtin::RenderTargetArrayIndex),
        primitive_id: reads(Builtin::PrimitiveId),
        command: (spec.ep.params.iter())
            .any(|p| matches!(p.role, ParamRole::Buffer(_) | ParamRole::ArgumentBuffer(_))),
    }
}

/// Whether a fragment function compiled for `p` reads `[[primitive_id]]` from a varying
/// (`IoRole::PrimitiveId`): `p` enables none of the features that let a fragment stage declare
/// `PrimitiveId` (`geometryShader`, `tessellationShader`).
pub(crate) fn primitive_id_varying_on(p: &DeviceProfile) -> bool {
    let enabled = &p.fields().enabled.features;
    !crate::spirv::requirements::builtin_enablers(
        crate::spv::BuiltIn::PrimitiveId,
        crate::spirv::ir::IoDir::Input,
    )
    .iter()
    .any(|(_, f)| enabled.contains(f))
}

/// Whether a pipeline's fragment stage `fragment`, its calls nesting `depth` deep, reads
/// `[[primitive_id]]`, which its vertex function then writes to its varying where the device
/// carries it that way (`LoweringInputs::primitive_id_varying`), and its mesh function as its
/// primitives' `PrimitiveId` (`LoweringInputs::unread_primitive_id` otherwise): a `Function` stage whose
/// specialized entry (the one `entries` holds, else one made there now under `m`) declares the
/// parameter, or a `Compiled` stage whose interface reads the varying or Vulkan's `PrimitiveId`
/// (link refuses the second behind a vertex function that writes the varying). For a render
/// pipeline, called only on a device without a fragment `PrimitiveId`
/// ([`primitive_id_varying_on`]) and behind a post-tessellation vertex function, so no other
/// decodes anything for it.
pub(crate) fn reads_primitive_id(
    fragment: Option<&crate::pipeline::descriptor::StageSource>,
    depth: u32,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<bool, Error> {
    use crate::pipeline::descriptor::StageSource;
    Ok(match fragment {
        Some(StageSource::Function(fd)) => entries
            .specialized(fd, depth, false, m)?
            .spec
            .ep
            .params
            .iter()
            .any(|p| p.role == ParamRole::Builtin(crate::air::abi::Builtin::PrimitiveId)),
        Some(StageSource::Compiled(c)) => {
            c.artifact()
                .interface
                .io
                .inputs
                .iter()
                .any(|v| v.role == crate::pipeline::stage_io::IoRole::PrimitiveId)
                || c.artifact()
                    .interface
                    .io
                    .builtins
                    .contains(&crate::pipeline::stage_io::StageBuiltin::PrimitiveId)
        }
        None => false,
    })
}

/// The parameter types of the specialized entry `spec`'s function.
fn param_types(spec: &air::Entry) -> &[air::ir::TypeId] {
    let types = spec.module.types();
    match spec.module.func(spec.func).and_then(|f| types.get(f.ty)) {
        Some(air::ir::Type::Function { params, .. }) => params,
        _ => &[],
    }
}

/// A user varying's AIR scalar type and lane count: a scalar's own, or a vector's element and
/// length.
type VaryingShape = (air::ir::Type, u32);

/// The shape of type `ty` of `spec`'s module ([`VaryingShape`]); `None` for a type that is no
/// scalar or vector.
fn varying_shape(spec: &air::Entry, ty: air::ir::TypeId) -> Option<VaryingShape> {
    let types = spec.module.types();
    match types.get(ty)? {
        air::ir::Type::Vector { elem, len } => Some((types.get(*elem)?.clone(), *len)),
        t @ (air::ir::Type::Int(_)
        | air::ir::Type::Half
        | air::ir::Type::BFloat
        | air::ir::Type::Float
        | air::ir::Type::Double) => Some((t.clone(), 1)),
        _ => None,
    }
}

/// The user varyings vertex function `spec` writes, by key, with their shapes.
fn written_shapes(spec: &air::Entry) -> BTreeMap<VaryingKey, VaryingShape> {
    let types = spec.module.types();
    let ret = match spec.module.func(spec.func).and_then(|f| types.get(f.ty)) {
        Some(air::ir::Type::Function { ret, .. }) => *ret,
        _ => return BTreeMap::new(),
    };
    let fields: &[air::ir::TypeId] = match types.get(ret) {
        Some(air::ir::Type::Struct { fields, .. }) => fields,
        _ => std::slice::from_ref(&ret),
    };
    (spec.ep.outputs.iter())
        .filter_map(|o| match &o.role {
            OutputRole::VertexOutput(k) => {
                let ty = *fields.get(o.field as usize)?;
                Some((VaryingKey::user(&k.0), varying_shape(spec, ty)?))
            }
            _ => None,
        })
        .collect()
}

/// The user varyings fragment function `spec` reads, by key, with their shapes.
fn read_shapes(spec: &air::Entry) -> BTreeMap<VaryingKey, VaryingShape> {
    let params = param_types(spec);
    (spec.ep.params.iter())
        .filter_map(|p| match &p.role {
            ParamRole::FragmentInput(v) => {
                let ty = *params.get(p.param as usize)?;
                Some((VaryingKey::user(&v.key.0), varying_shape(spec, ty)?))
            }
            _ => None,
        })
        .collect()
}

/// The varyings vertex function `vertex` writes at fewer lanes than fragment function `fragment`
/// reads them, of the same scalar type, each with the lanes `fragment` reads
/// (`LoweringInputs::widened_varyings`): decided from the two entries' types alone, and only
/// where `vertex`'s module states `agx.allow_mismatched_component_counts` as 1, under which Metal
/// makes that pipeline (measured). Empty for any other pair.
pub(crate) fn widened_varyings(
    vertex: &air::Entry,
    fragment: &air::Entry,
) -> BTreeMap<VaryingKey, u8> {
    if !vertex.ep.mismatched_component_counts {
        return BTreeMap::new();
    }
    let reads = read_shapes(fragment);
    written_shapes(vertex)
        .into_iter()
        .filter_map(|(key, (elem, lanes))| match reads.get(&key) {
            Some((read, n)) if *read == elem && *n > lanes => {
                Some((key, u8::try_from(*n).ok().filter(|&n| n <= 4)?))
            }
            _ => None,
        })
        .collect()
}

/// Run `g` on the compile request of function `f`. A visible function is not a stage: it is
/// `EntryNotFound`, as for a module that does not declare the entry.
fn with_request<T>(
    f: &Function,
    consts: &FunctionConstantValues,
    links: (&LinkedFunctions, &DynamicLibraries),
    inputs: InputsFrom<'_>,
    g: impl FnOnce(&Request<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    with_request_shared(f, consts, links, inputs, Shared::Nothing, g)
}

/// [`with_request`], the request reading from what the creation `shared` holds
/// (`Request::shared`).
fn with_request_shared<'k, T>(
    f: &Function,
    consts: &FunctionConstantValues,
    (linked, libraries): (&LinkedFunctions, &DynamicLibraries),
    inputs: InputsFrom<'_>,
    shared: Shared<'k>,
    g: impl FnOnce(&Request<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    let source = f.source()?;
    let air_hash = f.info().air_hash;
    let dynamic = dynamic_order(f, linked, libraries);
    let linked = linked_sources(linked);
    let r = match &source {
        FunctionSource::Metallib(lf) => Request {
            bitcode: lf.bitcode,
            air_hash,
            entry: EntryRef::Name(lf.name),
            container: Some(lf.as_ref()),
            consts,
            linked: &linked,
            dynamic,
            inputs,
            shared,
        },
        FunctionSource::Module { bitcode, index, .. } => Request {
            bitcode,
            air_hash,
            entry: EntryRef::Index(*index),
            container: None,
            consts,
            linked: &linked,
            dynamic,
            inputs,
            shared,
        },
        FunctionSource::Visible => {
            let entries = f
                .library_functions()
                .filter(|i| {
                    !matches!(
                        i.stage,
                        crate::library::FunctionStage::Visible
                            | crate::library::FunctionStage::Exported
                            | crate::library::FunctionStage::Extern
                    )
                })
                .count();
            return Err(Error::InvalidDescriptor(DescriptorError::EntryNotFound {
                requested: DiagName::new(f.info().name),
                available: u32::try_from(entries).unwrap_or(u32::MAX),
            }));
        }
    };
    g(&r)
}

/// Compile entry `entry` of one wrapped or raw bitcode module (`bitcode`), refusing a module
/// above `word_cap` SPIR-V words after serialization (`budget::SPIRV_WORDS` in production).
#[cfg(test)]
pub(crate) fn compile_bitcode(
    bitcode: &[u8],
    entry: EntryRef<'_>,
    consts: &FunctionConstantValues,
    p: &DeviceProfile,
    inputs: &LowerInputs,
    m: &mut Meter,
    word_cap: u64,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_bitcode_linked(bitcode, entry, (consts, &[]), p, inputs, m, word_cap)
}

/// [`compile_bitcode`] with the function-constant values `consts`, resolving the module's
/// visible-function references against `linked`.
#[cfg(test)]
pub(crate) fn compile_bitcode_linked(
    bitcode: &[u8],
    entry: EntryRef<'_>,
    (consts, linked): (&FunctionConstantValues, &[LinkedSource<'_>]),
    p: &DeviceProfile,
    inputs: &LowerInputs,
    m: &mut Meter,
    word_cap: u64,
) -> Result<Arc<FunctionArtifact>, Error> {
    guarded(|| {
        let r = Request::bitcode(bitcode, entry, consts, linked, inputs);
        compile_one(&r, p, m, word_cap)
    })
}

/// `compile_bitcode` (no linked functions), also returning the plan and the finished typed module
/// the artifact's words were serialized from: the module after P9 and the verifier, whose
/// serialization the artifact holds. For the CPU
/// interpreter, which then runs the module of the very compile whose words were linked and
/// validated rather than a second compile of the same source. The kept module and plan are not
/// charged to `m`; never on a product path. The crate's fuzz executor (`tests::fuzz_interp`) runs
/// it.
#[cfg(test)]
pub(crate) fn compile_bitcode_kept(
    bitcode: &[u8],
    entry: EntryRef<'_>,
    consts: &FunctionConstantValues,
    p: &DeviceProfile,
    inputs: &LowerInputs,
    m: &mut Meter,
    word_cap: u64,
) -> Result<(CompiledFunction, Plan, TypedModule), Error> {
    guarded(|| {
        let r = Request::bitcode(bitcode, entry, consts, &[], inputs);
        compile_kept(&r, p, m, word_cap, TypedModule::clone)
            .map(|(artifact, plan, module)| (CompiledFunction::new(artifact), plan, module))
    })
}

/// The stage `fd` compiled for `p` as [`compile_stage`] compiles it (its linked functions and
/// dynamic libraries included), returning the finished typed module its words were serialized
/// from, for the CPU interpreter.
#[cfg(test)]
pub(crate) fn compile_stage_kept(
    fd: &FunctionDescriptor,
    p: &DeviceProfile,
    m: &mut Meter,
) -> Result<TypedModule, Error> {
    let inputs = LowerInputs::new();
    guarded(|| {
        with_request(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            InputsFrom::Given(&inputs),
            |r| compile_kept(r, p, m, SPIRV_WORDS, TypedModule::clone).map(|(_, _, t)| t),
        )
    })
}

/// The [`Plan`] of entry `entry` of `bitcode`: everything [`compile_bitcode`] does before the
/// size check (decode, specialize, analyze, select), under `catch_unwind`. For tests and
/// measurement of the plan's own claims.
#[cfg(test)]
pub(crate) fn plan_bitcode(
    bitcode: &[u8],
    entry: EntryRef<'_>,
    consts: &FunctionConstantValues,
    p: &DeviceProfile,
    inputs: &LowerInputs,
    m: &mut Meter,
) -> Result<Plan, Error> {
    guarded(|| {
        let r = Request::bitcode(bitcode, entry, consts, &[], inputs);
        let widest = crate::lower::simd::WidestPin::Weighed;
        plan_one(&r, p, widest, m).map(|planned| planned.plan)
    })
}

/// What a creation shares with one compile request.
#[derive(Clone, Copy, Default)]
enum Shared<'a> {
    /// Nothing: the request decodes and specializes for itself alone.
    #[default]
    Nothing,
    /// The creation's specialized entries, with the ask for the stage's: the compile reads
    /// its ordered entry there, the one a check or key of the creation made, else one made there
    /// now ([`ordered_entry`]).
    Entry(&'a StageEntries, StageAsk<'a>),
    /// The creation's module decodes: the request specializes here, reading the module's decode
    /// from the creation's object, so the entries of one module decode it once
    /// ([`StageEntries::module`]).
    Decode(&'a StageEntries),
}

impl Shared<'_> {
    /// The decode of the module `bitcode`, whose AIR hash is `air_hash`: the creation's
    /// ([`StageEntries::module`]), else one read now and not kept.
    fn decode(
        self,
        air_hash: &Hash256,
        bitcode: &[u8],
        m: &mut Meter,
    ) -> Result<Arc<air::Decoded>, air::error::Error> {
        match self {
            Shared::Decode(entries) => entries.module(air_hash, bitcode, m),
            Shared::Entry(..) | Shared::Nothing => Ok(Arc::new(air::decode(bitcode, m)?)),
        }
    }
}

/// One per-function compile request.
struct Request<'a> {
    /// A wrapped or raw bitcode module.
    bitcode: &'a [u8],
    /// SHA-256 of `bitcode`: the function's AIR hash, which its library states without decoding
    /// (`FunctionInfo::air_hash`, a metallib's verified `HASH` or a module's own hash) and which
    /// the compile records and keys its decode by, rather than hashing the module again.
    air_hash: Hash256,
    entry: EntryRef<'a>,
    /// A metallib function's container tags, cross-checked against the decoded AIR metadata.
    container: Option<&'a LibraryFunction<'a>>,
    consts: &'a FunctionConstantValues,
    /// The functions the stage links.
    linked: &'a [LinkedSource<'a>],
    /// The dynamic libraries the stage's imports are searched in.
    dynamic: DynamicOrder<'a>,
    inputs: InputsFrom<'a>,
    /// What the creation shares with this request.
    shared: Shared<'a>,
}

impl<'a> Request<'a> {
    /// Entry `entry` of a bare module with the caller's inputs.
    #[cfg(test)]
    fn bitcode(
        bitcode: &'a [u8],
        entry: EntryRef<'a>,
        consts: &'a FunctionConstantValues,
        linked: &'a [LinkedSource<'a>],
        inputs: &'a LowerInputs,
    ) -> Request<'a> {
        Request {
            bitcode,
            air_hash: container::sha256(bitcode),
            entry,
            container: None,
            consts,
            linked,
            dynamic: DynamicOrder::default(),
            inputs: InputsFrom::Given(inputs),
            shared: Shared::Nothing,
        }
    }
}

/// `consts` by index against `abi`'s declared constants: a value supplied by name takes the
/// index of the constant of that name (`setConstantValue:type:withName:`, an API contract, not a
/// heuristic). A constant given both ways takes the value given by index, whichever was set last,
/// as Metal does (the conformance cases `function-constant-setters-index-then-name` and
/// `-name-then-index`). A value for a constant the module does not declare, by index or by name, is
/// ignored, as `newFunctionWithName:constantValues:` ignores it ("values that do not correspond
/// to a function constant in the named function are ignored", Metal Programming Guide, Function
/// Specialization).
///
/// Refused as canonicalization refuses a value of another type than the metallib's `CNST` tag names
/// (`DescriptorError::FunctionConstantType`): where no container states the constant's
/// `MTLDataType`, one of another type than the metadata's MSL name, the one place a module tells
/// an `int` from a `uint` and a `bool` from a `uchar`. A name outside the MSL type grammar decides
/// nothing.
fn constant_values(
    abi: &AirAbi,
    consts: &FunctionConstantValues,
) -> Result<BTreeMap<u32, ConstValue>, Error> {
    let declared = &abi.function_constants;
    let named = consts.by_name.iter().filter_map(|(name, v)| {
        let decl = declared.iter().find(|c| c.name.to_string() == *name)?;
        Some((decl.index, v))
    });
    let indexed = (consts.by_index.iter())
        .filter(|(index, _)| declared.iter().any(|c| c.index == **index))
        .map(|(index, v)| (*index, v));
    // The later of two values for one index stays: the one given by index.
    let values: BTreeMap<u32, ConstValue> = named
        .chain(indexed)
        .map(|(index, v)| {
            let value = ConstValue {
                ty: v.ty,
                bytes: v.bytes.clone(),
            };
            (index, value)
        })
        .collect();
    let mistyped = declared.iter().find(|c| {
        let stated = || crate::reflection::msl_data_type(&c.type_name.to_string());
        c.data_type.is_none()
            && (values.get(&c.index)).is_some_and(|v| stated().is_some_and(|t| t != v.ty))
    });
    match mistyped {
        Some(c) => Err(Error::InvalidDescriptor(
            DescriptorError::FunctionConstantType { index: c.index },
        )),
        None => Ok(values),
    }
}

/// The linked functions the references of the module with ABI `abi` reach, by module: the function
/// of each referenced name, then the functions their own references name, in breadth-first order.
/// A reference reaches the functions of its name that `functions` and `private_functions` list,
/// never one only `binary_functions` lists, as Metal resolves no reference against
/// `binaryFunctions` ([`LinkedList::resolves_references`]). When an entry of the module takes a
/// visible-function table or an intersection function table, or a buffer it takes holds a
/// visible-function table, every function a table can hold (`functions` and `binary_functions`) is
/// reached too, itself rather than by its name, before the references, and each listed function
/// carries its table word. A name that no function of `linked` has is left to canonicalization (a
/// call to it may be dead); a function nothing references (or, without tables, nothing but a table
/// could call) is listed only where it is one a table can hold and its module decodes and has
/// constexpr samplers, which Metal numbers, and is otherwise never decoded. Each distinct module
/// (bitcode hash) is decoded once for all its functions. Every function a referenced name reaches
/// is listed (the same function listed twice, with the same constants, is one), so
/// canonicalization sees two different ones as ambiguous; each listed function says whether a
/// reference resolves to it (`LinkedName::resolves_references`). Each function takes the values of
/// the constants its module
/// declares, the others ignored (`constant_values`). A module that does not decode is recorded
/// rather than returned: canonicalization refuses it only at a surviving call. Budget stops,
/// cancellation, and internal errors return at once.
fn linked_modules(
    abi: &AirAbi,
    linked: &[LinkedSource<'_>],
    shared: Shared<'_>,
    m: &mut Meter,
) -> Result<Vec<LinkedModule>, Error> {
    if linked.is_empty() {
        return Ok(Vec::new());
    }
    let keys: Vec<LinkedKey<'_>> = linked.iter().map(|s| s.key).collect();
    let handles = crate::pipeline::table::handles(&keys);
    let mut out: Vec<(Hash256, LinkedModule)> = Vec::new();
    let mut listed: Vec<LinkedKey<'_>> = Vec::new();
    let mut seen: BTreeSet<Box<[u8]>> = BTreeSet::new();
    let mut queue: VecDeque<Reach> = VecDeque::new();
    let tables = abi.entries.iter().any(|e| {
        abi.reaches_function_tables(e)
            || e.params
                .iter()
                .any(|p| matches!(p.role, ParamRole::IntersectionTable(_)))
    });
    if tables {
        for (at, h) in handles.iter().enumerate() {
            if h.is_some() {
                m.charge(std::mem::size_of::<Reach>())?;
                queue.push_back(Reach::Table(at));
            }
        }
    }
    let refs = |abi: &AirAbi, queue: &mut VecDeque<Reach>, m: &mut Meter| {
        for (_, symbol) in abi.visible_function_stubs() {
            m.charge(std::mem::size_of::<Reach>() + symbol.0.len())?;
            queue.push_back(Reach::Name(symbol.0.clone()));
        }
        Ok::<(), Error>(())
    };
    refs(abi, &mut queue, m)?;
    // Lists the function `key` of module `l`, with its table word.
    let list = |l: &mut LinkedModule, key: &LinkedKey<'_>, handle, m: &mut Meter| {
        let constants = match &l.code {
            Ok(code) => constant_values(&code.abi, key.constants)?,
            // Refused for the module's code first.
            Err(_) => BTreeMap::new(),
        };
        let link_name = key.link_name();
        m.charge(std::mem::size_of::<LinkedName>() + link_name.len() + key.name.len())?;
        l.functions.push(LinkedName {
            name: link_name.as_bytes().into(),
            function: key.name.as_bytes().into(),
            specialized: key.specialized,
            constants,
            handle,
            resolves_references: resolves_references(linked, key, m)?,
        });
        Ok::<(), Error>(())
    };
    while let Some(reach) = queue.pop_front() {
        m.tick(1)?;
        if let Reach::Name(name) = &reach {
            if seen.contains(name) {
                continue;
            }
            m.charge(name.len())?;
            seen.insert(name.clone());
        }
        for (at, (s, handle)) in linked.iter().zip(&handles).enumerate() {
            m.tick(1)?;
            let key = &s.key;
            let reached = match &reach {
                Reach::Table(table) => at == *table,
                Reach::Name(name) => {
                    key.list.resolves_references() && key.link_name().as_bytes() == &**name
                }
            };
            if !reached {
                continue;
            }
            // The same function listed twice (in two lists, or twice in one) is one function.
            if listed.iter().any(|l| l.same_function(key)) {
                continue;
            }
            m.charge(std::mem::size_of::<LinkedKey<'_>>())?;
            listed.push(*key);
            let at = match out.iter().position(|(h, _)| *h == key.air_hash) {
                Some(at) => at,
                None => {
                    let code = linked_code(shared.decode(&key.air_hash, s.bitcode, m))?;
                    if let Ok(code) = &code {
                        refs(&code.abi, &mut queue, m)?;
                    }
                    let functions = Vec::new();
                    out.push((key.air_hash, LinkedModule { functions, code }));
                    out.len() - 1
                }
            };
            let (_, l) = out.get_mut(at).ok_or_else(|| {
                Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    "a linked module out of range",
                ))
            })?;
            list(l, key, handle.map(|h| h.word()), m)?;
        }
    }
    // Metal's pipeline numbers the constexpr samplers of a function of `functions` nothing names:
    // one a table can hold that nothing reached is listed too, with its table word, where its
    // module decodes and has constexpr samplers, so that canonicalization, which imports no such
    // function, numbers its samplers as a group of its own (`Entry::linked_sampler_groups`).
    for (s, handle) in linked.iter().zip(&handles) {
        m.tick(1)?;
        let key = &s.key;
        let reached = listed.iter().any(|l| l.same_function(key));
        if handle.is_none() || reached {
            continue;
        }
        let at = match out.iter().position(|(h, _)| *h == key.air_hash) {
            Some(at) => at,
            None => match linked_code(shared.decode(&key.air_hash, s.bitcode, m))? {
                Ok(code) if !code.abi.static_samplers.is_empty() => {
                    let (functions, code) = (Vec::new(), Ok(code));
                    out.push((key.air_hash, LinkedModule { functions, code }));
                    out.len() - 1
                }
                _ => continue,
            },
        };
        let sampled = |l: &LinkedModule| {
            (l.code.as_ref()).is_ok_and(|code| !code.abi.static_samplers.is_empty())
        };
        let Some((_, l)) = out.get_mut(at).filter(|(_, l)| sampled(l)) else {
            continue;
        };
        m.charge(std::mem::size_of::<LinkedKey<'_>>())?;
        listed.push(*key);
        list(l, key, handle.map(|h| h.word()), m)?;
    }
    Ok(out.into_iter().map(|(_, l)| l).collect())
}

/// The decode of a linked module or a dynamic library as canonicalization takes it: why it does not
/// decode is recorded, but a budget stop, a cancellation or an internal error returns at once.
fn linked_code(
    decode: Result<Arc<air::Decoded>, air::error::Error>,
) -> Result<Result<Arc<air::Decoded>, air::error::Error>, Error> {
    use air::error::Error::{Budget, Cancelled, Internal};
    match decode {
        Err(e @ (Budget(_) | Cancelled | Internal(_))) => Err(e.into()),
        code => Ok(code),
    }
}

/// What reaches a linked function in [`linked_modules`]: a visible-function reference to a name,
/// or a table that can hold the linked function at this index.
enum Reach {
    Name(Box<[u8]>),
    Table(usize),
}

/// Whether a visible-function reference to `key`'s name resolves to it: `linked` lists the same
/// function in a list a reference resolves against (`functions`, `private_functions`).
fn resolves_references(
    linked: &[LinkedSource<'_>],
    key: &LinkedKey<'_>,
    m: &mut Meter,
) -> Result<bool, Error> {
    for s in linked {
        m.tick(1)?;
        if s.key.list.resolves_references() && s.key.same_function(key) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The `SpecRequest` of `consts` against the decoded ABI's declared constants.
pub(crate) fn spec_request(
    decoded: &air::Decoded,
    entry: EntryRef<'_>,
    consts: &FunctionConstantValues,
) -> Result<SpecRequest, Error> {
    let name = match entry {
        EntryRef::Name(n) => n.to_owned(),
        EntryRef::Index(i) => decoded
            .abi
            .entries
            .get(i as usize)
            .map(|e| e.name.to_string())
            .ok_or_else(|| {
                Error::InvalidDescriptor(DescriptorError::EntryNotFound {
                    requested: DiagName::new(format!("#{i}")),
                    available: u32::try_from(decoded.abi.entries.len()).unwrap_or(u32::MAX),
                })
            })?,
    };
    Ok(SpecRequest {
        entry: name,
        constants: constant_values(&decoded.abi, consts)?,
        call_stack_depth: 1,
        open_cl_mode: false,
    })
}

/// The parameters of the specialized entry `spec` an instruction of its body uses, as the lowering
/// reads a use (`lower::select`: an argument any instruction names, a call's operand included). A
/// parameter the function's constants leave unread (its reads folded away by specialization and
/// deleted with what nothing observes) is not among them.
fn params_used(spec: &air::Entry) -> BTreeSet<u32> {
    let body = spec.module.func(spec.func).and_then(|f| f.body.as_deref());
    body.map(crate::lower::users::params_used)
        .unwrap_or_default()
}

/// The Metal attribute indices the specialized vertex entry `spec` reads: its `[[attribute(n)]]`
/// parameters that survived function-constant specialization and that an instruction uses (the
/// parameters `lower::stage_io` plans), each with the class it is declared with. Empty for
/// any other stage. An attribute whose value reaches only an output the constants gate off is not
/// among them, as Metal reports it inactive: specialization inserts `undef` in that output's field.
pub(crate) fn declared_attributes(
    spec: &air::Entry,
) -> std::collections::BTreeMap<u32, crate::lower::stage_io::fetch::AttributeClass> {
    use crate::lower::stage_io::fetch::AttributeClass;
    let mut out = std::collections::BTreeMap::new();
    if !matches!(spec.ep.stage, AbiStage::Vertex { .. }) {
        return out;
    }
    let Some(func) = spec.module.func(spec.func) else {
        return out;
    };
    let used = params_used(spec);
    for b in &spec.ep.params {
        if let ParamRole::VertexInput { location } = &b.role {
            if let AbiInt::Const(index) = location.index {
                if used.contains(&b.param) {
                    // A type stage IO cannot hold is refused when the entry lowers.
                    let types = spec.module.types();
                    let form = match types.get(func.ty) {
                        Some(air::ir::Type::Function { params, .. }) => params
                            .get(b.param as usize)
                            .and_then(|t| crate::lower::arith::legal::form_of(types, *t).ok()),
                        _ => None,
                    };
                    out.insert(index, form.map_or(AttributeClass::Int, AttributeClass::of));
                }
            }
        }
    }
    out
}

/// The Metal `[[stage_in]]` attribute indices the specialized kernel entry `spec` reads: its
/// `air.stage_in` parameters that survived function-constant specialization and that an
/// instruction uses, which are the parameters `lower::stage_io` plans and so the only attributes
/// the module fetches (`lower::stage_io::stage_in::param`, one `StageInFetch::of` a parameter).
/// The use is read as the lowering reads it (`lower::select`: an argument any instruction of the
/// entry's body names, a call's operand included), so the set is the lowering's own and not a
/// narrower reading of it. Empty for any other stage, which declares no such parameter.
pub(crate) fn stage_in_attributes(spec: &air::Entry) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    let used = params_used(spec);
    for b in &spec.ep.params {
        if let ParamRole::StageIn { location } = &b.role {
            if let AbiInt::Const(index) = location.index {
                if used.contains(&b.param) {
                    out.insert(index);
                }
            }
        }
    }
    out
}

/// `inputs` with a kernel's stage-input descriptor narrowed to the attributes the entry of stage
/// `fd` reads (`StageInputDescriptor::narrowed_to` of [`stage_in_attributes`]): the inputs a
/// compile of `fd` under `inputs` emits its module from, stated so that the key the compile is
/// keyed under names them and nothing else. It decodes and specializes only (the entry `entries`
/// holds, or one made there now), as a key before compiling does.
///
/// `inputs` without a stage-input descriptor, or with one that sets no attribute, which is as none
/// (`StageInputDescriptor::check_layouts`), is its own answer, decoding nothing: a kernel that
/// states none, and every other stage, keep the inputs they were given.
pub(crate) fn kernel_inputs_read(
    fd: &FunctionDescriptor,
    inputs: &LowerInputs,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<LowerInputs, Error> {
    guarded(|| {
        let stated = inputs.stage_input.as_ref();
        let Some(given) = stated.filter(|s| s.sets_an_attribute()) else {
            return Ok(inputs.clone());
        };
        let depth = inputs.max_call_stack_depth.unwrap_or(1);
        let open_cl = inputs.open_cl_mode;
        let specialized = entries.specialized(fd, depth, open_cl, m)?;
        let read = stage_in_attributes(&specialized.spec);
        let mut out = inputs.clone();
        out.stage_input = Some(given.narrowed_to(&read));
        Ok(out)
    })
}

/// Whether the kernel of stage `fd` observes its threadgroup partition under `inputs`, as its
/// compile decides it (`KernelFacts::partition_oblivious`, which
/// `CompiledFunction::observes_threadgroup_partition` answers): of the entry the compile selects
/// from, specialized (the entry `entries` holds, or one made there now) and ordered
/// ([`order_specialized`]), lowering nothing. Any other stage observes it.
pub(crate) fn kernel_observes_partition(
    fd: &FunctionDescriptor,
    inputs: InputsFrom<'_>,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<bool, Error> {
    guarded(|| {
        with_request_shared(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            inputs,
            Shared::Entry(entries, StageAsk::under(fd, inputs)),
            |r| {
                let ordered = ordered_entry(r, m)?;
                Ok(partition::observes(&ordered.spec))
            },
        )
    })
}

/// The buffer slots whose address stage `fd` may keep past its run under `inputs`, a bit a slot
/// (`memory::plan::SlotPlan::kept`): from the memory plan of the entry its compile selects from,
/// specialized, ordered and analyzed (what `entries` holds of it, or made there now), lowering
/// nothing. `u32::MAX` where a kept slot has no bit.
pub(crate) fn kept_buffer_addresses(
    fd: &FunctionDescriptor,
    p: &DeviceProfile,
    inputs: InputsFrom<'_>,
    entries: &StageEntries,
    m: &mut Meter,
) -> Result<u32, Error> {
    guarded(|| {
        let ask = StageAsk::under(fd, inputs);
        let ordered = entries.ordered(ask, m)?;
        let analysis = entries.analysis(ask, &ordered.spec, p, m)?;
        Ok(kept_slots(&analysis.memory))
    })
}

/// The slots of `memory` whose address the function may keep, a bit a slot; every bit where one of
/// them has none.
fn kept_slots(memory: &crate::memory::plan::MemoryPlan) -> u32 {
    (memory.slots.iter())
        .filter(|slot| slot.kept)
        .fold(0, |mask, slot| {
            mask | 1u32.checked_shl(slot.slot.index).unwrap_or(u32::MAX)
        })
}

/// The color attachments the specialized entry `spec` writes, a fragment function's outputs of
/// either dual-source index; none for any other stage.
fn colors_written(spec: &air::Entry) -> impl Iterator<Item = u32> + '_ {
    let fragment = matches!(spec.ep.stage, AbiStage::Fragment { .. });
    (spec.ep.outputs.iter()).filter_map(move |o| match o.role {
        OutputRole::RenderTarget {
            attachment: AbiInt::Const(a),
            ..
        } if fragment => Some(a),
        _ => None,
    })
}

/// The colors the specialized entry `spec` reads, a fragment function's `[[color(n)]]` inputs;
/// none for any other stage.
fn colors_fetched(spec: &air::Entry) -> impl Iterator<Item = u32> + '_ {
    let fragment = matches!(spec.ep.stage, AbiStage::Fragment { .. });
    (spec.ep.params.iter()).filter_map(move |p| match p.role {
        ParamRole::ColorInput {
            index: AbiInt::Const(a),
            ..
        } if fragment => Some(a),
        _ => None,
    })
}

/// A fragment stage's lowering inputs under variant `v` on `p` that need no more of its decoded
/// entry than the colors it writes, `written`: the key's, whether pass `d` rasterizes more than one
/// sample (`LoweringInputs::multisampled`), and how its color attachments hold what it writes
/// (`LoweringInputs::held_colors`).
pub(crate) fn fragment_inputs(
    d: FragmentPass<'_>,
    v: &VariantKey,
    written: impl IntoIterator<Item = u32>,
    p: &DeviceProfile,
) -> LowerInputs {
    let mut out = v.lowering_inputs(crate::pipeline::sym::Stage::Fragment);
    out.multisampled = d.raster_sample_count > 1 && d.rasterization_enabled;
    out.max_call_stack_depth = call_stack_input(d.max_call_stack_depth);
    out.mesh_records = d.mesh_records;
    // Where the function writes color 0's alpha as one, it goes by the attachments that gives.
    let opaque = (d.alpha_to_one)
        .then(|| {
            let colors = d.color_attachments;
            crate::pipeline::color_writes::opaque_color(colors, d.alpha_to_coverage, p)
        })
        .flatten();
    out.opaque_color = opaque.is_some();
    let d = FragmentPass {
        color_attachments: opaque.as_ref().unwrap_or(d.color_attachments),
        alpha_to_one: d.alpha_to_one && opaque.is_none(),
        ..d
    };
    // Every attachment's, whether the function writes it or not: the function records the entries
    // of those it writes.
    let modes = (
        d.alpha_to_coverage,
        d.alpha_to_one,
        d.texture_write_rounding_mode,
    );
    let attachments = crate::pipeline::color_writes::Attachments::of(d.color_attachments, written);
    out.held_colors = crate::pipeline::color_writes::held_colors(attachments, modes, p);
    let inputs = u32::from(v.input_attachments);
    if inputs > 0 || v.tile_image_attachments {
        out.input_attachments = crate::pipeline::color_writes::input_attachments(
            d.color_attachments,
            d.alpha_to_coverage,
            p,
        );
        if !v.tile_image_attachments {
            out.input_attachments.retain(|&color, _| color < inputs);
            crate::pipeline::color_writes::add_plane_inputs(&mut out, inputs);
        }
        out.tile_image_attachments = v.tile_image_attachments;
    }
    out.sample_mask = d.sample_mask;
    out.alpha_test = d.alpha_test;
    out.depth_compare_clamp_mask = d.depth_compare_clamp_mask;
    out.texture_write_rounding = d.texture_write_rounding_mode;
    // The floor's one render range moves the fragment function's fields.
    out.push_base = d.push_base;
    out
}

/// The color location the stencil output of the fragment function `spec` takes in a render pipeline
/// of the attachments `colors` (`LoweringInputs::stencil_color`): one they leave, or, where they
/// leave none and the function writes no color, the last it does not read. `None` where there is
/// none.
fn stencil_color(
    colors: &[Option<ColorAttachmentDescriptor>; 8],
    spec: &air::Entry,
) -> Option<u32> {
    let alone = colors_written(spec).next().is_none();
    let unread = |i: &usize| colors_fetched(spec).all(|color| color as usize != *i);
    let formats = colors.map(|color| color.map(|c| c.pixel_format));
    let used = formats
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |i| i + 1);
    let past = used + crate::metal::format::second_plane_attachments(&formats).len();
    match past.max(1) {
        past if past < formats.len() => Some(past as u32),
        _ => (1..used)
            .find(|&i| formats[i].is_none())
            .or_else(|| (0..used).rev().filter(|_| alone).find(unread))
            .map(|i| i as u32),
    }
}

/// The attributes the vertex function `spec` fetches in fixed function under `inputs` from
/// layouts `desc` steps per instance or at a constant step, where taking them so makes it write
/// some varying the same at every vertex of a primitive
/// (`LoweringInputs::instanced_attributes`); else none, and the function keeps the key of any
/// step.
///
/// A constant step is in that set because it is the stronger statement of the same thing: the
/// fetch reads the layout's first element for every vertex and every instance, so a varying it
/// makes is alike at every vertex of a primitive as surely as a per-instance one's is. It needs
/// saying here only since the step became a fixed-function binding of stride 0
/// (`metal::vertex::fetch_as`): a pulled constant-step fetch reads element 0 in the shader, where the
/// uniformity is already plain, so this listing is what keeps the two fetch paths writing the
/// same varyings flat.
fn instanced_attributes(
    spec: &air::Entry,
    inputs: &LowerInputs,
    desc: Option<&VertexDescriptor>,
    cache: Option<(&StageEntries, StageAsk<'_>)>,
    m: &mut Meter,
) -> Result<BTreeSet<u32>, Error> {
    let (Some(projection), Some(desc)) = (&inputs.vertex_fetch, desc) else {
        return Ok(BTreeSet::new());
    };
    let stepped: BTreeSet<u32> = projection.stepped(desc).collect();
    if stepped.is_empty() {
        return Ok(stepped);
    }
    let query = |li: &LowerInputs, m: &mut Meter| match cache {
        Some((entries, ask)) => entries.uniform_varyings(ask, spec, li, m),
        None => uniform_varyings(spec, li, m),
    };
    let without = query(inputs, m)?;
    let mut with = inputs.clone();
    with.instanced_attributes = stepped;
    let uniform = query(&with, m)?;
    Ok(if uniform == without {
        BTreeSet::new()
    } else {
        with.instanced_attributes
    })
}

/// The buffers whose stride a fetch of `projection` reads and the encoder sets per bind
/// (`LoweringInputs::command_strides`), as `desc` lays them out.
fn dynamic_strides(
    projection: &crate::pipeline::lower_inputs::VertexFetchProjection,
    desc: &VertexDescriptor,
) -> BTreeSet<u32> {
    use crate::pipeline::lower_inputs::VertexFetch;
    let read = |fetch: &VertexFetch| match *fetch {
        VertexFetch::Pulled {
            buffer_index,
            step_function,
            ..
        } if step_function != crate::metal::VertexStepFunction::Constant => Some(buffer_index),
        _ => None,
    };
    let dynamic = |buffer: &u32| desc.layouts.get(buffer).is_some_and(|l| l.stride.is_none());
    (projection.attributes.values())
        .filter_map(read)
        .filter(dynamic)
        .collect()
}

/// The caller's inputs `i` for the specialized entry `spec`, its object payload kept only where it
/// widens an object or mesh function's payload arena (`LoweringInputs::object_payload`): any other
/// function, and one whose own arena holds it, compiles as without it. OpenCL mode is kept for a
/// kernel alone (`LoweringInputs::open_cl_mode`), and the unread primitive ID for a mesh function
/// (`LoweringInputs::unread_primitive_id`).
fn given_inputs(spec: &air::Entry, i: &LowerInputs) -> LowerInputs {
    let mut out = i.clone();
    out.open_cl_mode = i.open_cl_mode && matches!(spec.ep.stage, AbiStage::Kernel { .. });
    out.unread_primitive_id =
        i.unread_primitive_id && matches!(spec.ep.stage, AbiStage::Mesh { .. });
    out.object_payload = i.object_payload.filter(|&bytes| {
        matches!(
            spec.ep.stage,
            AbiStage::Mesh { .. } | AbiStage::Object { .. }
        ) && crate::lower::mesh::payload_size(spec)
            .is_some_and(|own| u64::from(bytes) > crate::memory::arena::payload_bytes(own))
    });
    out
}

/// The lowering inputs of the specialized entry `spec` (see [`InputsFrom`]).
fn lower_inputs(
    spec: &air::Entry,
    inputs: InputsFrom<'_>,
    p: &DeviceProfile,
    m: &mut Meter,
) -> Result<LowerInputs, Error> {
    lower_inputs_with(spec, inputs, p, None, m)
}

/// [`lower_inputs`], with the uniform-varying analyses it runs read through `cache` where one is
/// given.
fn lower_inputs_with(
    spec: &air::Entry,
    inputs: InputsFrom<'_>,
    p: &DeviceProfile,
    cache: Option<(&StageEntries, StageAsk<'_>)>,
    m: &mut Meter,
) -> Result<LowerInputs, Error> {
    match inputs {
        InputsFrom::Given(i) => Ok(given_inputs(spec, i)),
        InputsFrom::Vertex(desc, variant, depth, primitive_id, indirect, widened) => {
            let patch = matches!(spec.ep.stage, AbiStage::Vertex { patch: Some(_) });
            let projection = if patch {
                // A post-tessellation vertex function pulls every attribute it reads.
                let attributes = crate::lower::tessellation::attributes_read(spec);
                crate::pipeline::link::tessellation::patch_fetch_projection(desc, &attributes)?
            } else {
                // The pulled variant and a state made for indirect command buffers pull every
                // attribute, whatever the caller's projection would fetch in fixed function: a
                // command binds its vertex buffers by address alone.
                crate::pipeline::link::vertex::vertex_fetch_projection_for(
                    desc,
                    &declared_attributes(spec),
                    p,
                    variant.pulled_attributes || indirect,
                )?
            };
            let mut out = variant.lowering_inputs(crate::pipeline::sym::Stage::Vertex);
            if let (true, Some(desc)) = (indirect, desc) {
                out.command_strides = dynamic_strides(&projection, desc);
            }
            out.vertex_fetch = Some(projection);
            out.max_call_stack_depth = call_stack_input(depth);
            // Behind a post-tessellation vertex function Vulkan's `PrimitiveId` is not Metal's on
            // any device (`lower::stage_io`). Behind a plain one a fragment function reads
            // Vulkan's, Metal's there, but on a device that cannot declare a fragment
            // `PrimitiveId`.
            out.primitive_id_varying = primitive_id && (patch || primitive_id_varying_on(p));
            // A state made for indirect command buffers tests each vertex's or evaluation's
            // command against the execution range.
            out.indirect_range = indirect;
            if !patch {
                out.instanced_attributes = instanced_attributes(spec, &out, desc, cache, m)?;
            }
            out.widened_varyings = widened.clone();
            Ok(key::canonical_inputs(&out))
        }
        InputsFrom::Fragment(d, variant, written, primitive, varyings, uniform) => {
            let mut out = fragment_inputs(d, variant, colors_written(spec), p);
            let color = |a: u32| d.color_attachments.get(a as usize).copied().flatten();
            // The colors of a signed-integer pixel format, written or read: an integer read
            // fetches the attachment's own view through an `int` image (`lower::fragment::color`'s
            // `texture_class`).
            let signed = |a: &u32| {
                color(*a).and_then(|c| crate::metal::format::sampled_type(c.pixel_format))
                    == Some(crate::pipeline::sym::SampledType::Sint)
            };
            out.signed_color_attachments = colors_written(spec)
                .chain(colors_fetched(spec))
                .filter(signed)
                .collect();
            // The colors written that the pipeline has no attachment for, but color 0 under alpha
            // to coverage, whose alpha Metal's coverage reads with or without the attachment.
            out.unattached_colors = colors_written(spec)
                .filter(|&a| !(d.alpha_to_coverage && a == 0) && color(a).is_none())
                .collect();
            // Where a stencil output goes on a device without stencil export, where that is not
            // the place it takes unasked.
            let stencil = |o: &air::abi::OutputBinding| matches!(o.role, OutputRole::Stencil);
            if !p.fields().fragment.stencil_export && spec.ep.outputs.iter().any(stencil) {
                let unasked = (1..8).find(|&at| colors_written(spec).all(|color| color != at));
                out.stencil_color =
                    stencil_color(d.color_attachments, spec).filter(|&at| Some(at) != unasked);
            }
            let read = raw_indices_read(spec);
            out.viewport_index_varying = written.viewport && read.viewport;
            out.render_target_array_index_varying = written.layer && read.layer;
            // Behind a vertex function that stores its region's draw index as `ViewportIndex`,
            // a fragment function that reads `[[viewport_array_index]]` reads 0 in its place.
            out.region_viewports = variant.region_viewports && read.viewport;
            // Behind a vertex function that writes the primitive ID's varying, on a device that
            // declares a fragment `PrimitiveId` (one compiled under the field): elsewhere the
            // fragment function reads the varying without the field.
            out.primitive_id_varying =
                written.primitive_id && read.primitive_id && !primitive_id_varying_on(p);
            // Behind a vertex function that hands on its indirect command, a fragment function
            // with buffer arguments reads the ones its command binds from the command's record.
            out.indirect_records = written.command && read.command;
            out.primitive_varyings = varyings_read(spec, &out)
                .filter(|k| primitive.contains(k))
                .collect();
            // Only where an input is unwritten, which would not link otherwise: no analysis
            // runs for a pipeline whose vertex function writes every input.
            let unwritten = |varyings: &BTreeSet<VaryingKey>| {
                spec.ep.params.iter().any(|p| match &p.role {
                    ParamRole::FragmentInput(v) => !varyings.contains(&VaryingKey::user(&v.key.0)),
                    _ => false,
                })
            };
            if let Some(varyings) = varyings.filter(|v| unwritten(v)) {
                out.absent_varyings =
                    crate::reflection::dropped_fragment_inputs(spec, d.color_attachments, m)?
                        .into_iter()
                        .map(|key| VaryingKey::user(&key.0))
                        .filter(|key| !varyings.contains(key))
                        .collect();
            }
            // The interpolated `float` and `half` inputs the vertex function writes the same at
            // every vertex of a primitive: none is absent or read per primitive.
            if !uniform.is_empty() {
                out.uniform_varyings = interpolated_float_inputs(spec)
                    .filter(|k| {
                        uniform.contains(k)
                            && !out.absent_varyings.contains(k)
                            && !out.primitive_varyings.contains(k)
                    })
                    .collect();
            }
            Ok(key::canonical_inputs(&out))
        }
    }
}

/// What planning produced: the key, the ordered entry with what its code read before
/// specialization (for its kept reflection), its plan, and the kernel facts.
struct Planned {
    key: FunctionCompileKey,
    /// The entry [`ordered_entry`] gave: the creation's object's own where the request shares it.
    ordered: Arc<Specialized>,
    plan: Plan,
    kernel: KernelFacts,
    unbound: unbound::Unbound,
}

/// What [`specialize_one`] makes: the AIR hash, the entry name, the specialized entry, and what
/// its code read before specialization.
#[derive(Clone)]
pub(crate) struct Specialized {
    air_hash: Hash256,
    entry: String,
    pub(crate) spec: air::Entry,
    before: reflection::UnspecializedReads,
}

impl Specialized {
    /// Whether the two are the same in everything a compile reads, their sizes compared first.
    fn same(&self, other: &Specialized) -> bool {
        let Specialized {
            air_hash,
            entry,
            spec,
            before,
        } = self;
        // Every field is named, so one added to an entry is compared or left out here by a choice.
        let air::Entry {
            module,
            func,
            ep,
            absent_handles,
            structs,
            language,
            compile,
            layout,
            // The graph of the body and its dominators: `module` decides both.
            cfg: _,
            dom: _,
            static_samplers,
            linked_sampler_groups,
            unnumbered_linked_samplers,
            intersection_candidates,
            function_constants,
            undefined_reads,
            opencl_math,
            function_tables,
            bound_at_program_scope,
            call_stack,
            unmeasured_speculation,
        } = spec;
        let sizes = |e: &air::Entry| {
            let body = e.module.func(e.func).and_then(|f| f.body.as_ref());
            let code = body.map(|b| (b.insts.len(), b.blocks.len()));
            (code, e.module.consts().len())
        };
        let o = &other.spec;
        sizes(spec) == sizes(o)
            && *air_hash == other.air_hash
            && *entry == other.entry
            && *before == other.before
            && *func == o.func
            && *ep == o.ep
            && *absent_handles == o.absent_handles
            && *structs == o.structs
            && *language == o.language
            && *compile == o.compile
            && *layout == o.layout
            && *static_samplers == o.static_samplers
            && *linked_sampler_groups == o.linked_sampler_groups
            && *unnumbered_linked_samplers == o.unnumbered_linked_samplers
            && *intersection_candidates == o.intersection_candidates
            && *function_constants == o.function_constants
            && *undefined_reads == o.undefined_reads
            && *opencl_math == o.opencl_math
            && *function_tables == o.function_tables
            && *bound_at_program_scope == o.bound_at_program_scope
            && *call_stack == o.call_stack
            && *unmeasured_speculation == o.unmeasured_speculation
            && *module == o.module
    }
}

/// Decode, cross-check a metallib function's container tags, and specialize: the AIR hash, the
/// entry name, the specialized entry, and what its code read before. Its work weighs
/// [`weights::SPECIALIZE`] whoever asks.
fn specialize_one(r: &Request<'_>, m: &mut Meter) -> Result<Specialized, Error> {
    m.weighted(weights::SPECIALIZE, |m| specialize_unweighed(r, m))
}

/// [`specialize_one`]'s work.
fn specialize_unweighed(r: &Request<'_>, m: &mut Meter) -> Result<Specialized, Error> {
    #[cfg(test)]
    tests::inject::panic_if_armed();
    let (decoded, req, by_value) = opened(r, m)?;
    // Only a module that declares function constants, or that binds at program scope, needs its
    // reads; specialization selects the entry the same way.
    let before = if reflection::specialization_decides_reads(&decoded.abi)
        || !decoded.abi.global_bindings.is_empty()
    {
        let ep = air::canon::select(&decoded.module, &decoded.abi, &req.entry)?;
        reflection::UnspecializedReads::of(&decoded, ep, by_value, m)?
    } else {
        reflection::UnspecializedReads::of_plain(by_value)
    };
    let spec = specialize_request(decoded, &req, r, m)?;
    Ok(Specialized {
        air_hash: r.air_hash,
        entry: req.entry,
        spec,
        before,
    })
}

/// The request's module, decoded ([`decoded_module`]) and checked against its container's tags;
/// what its specialization asks for: a stage compiles under its pipeline's `maxCallStackDepth` for
/// it, and a kernel under its pipeline's OpenCL mode; and the arguments the entry takes by value,
/// which only the metadata of the whole decode states.
fn opened(
    r: &Request<'_>,
    m: &mut Meter,
) -> Result<(air::Decoded, SpecRequest, BTreeSet<u32>), Error> {
    let (mut decoded, whole) = decoded_module(r, m)?;
    if let Some(c) = r.container {
        decoded.abi.check_container(&decoded.module, c, m)?;
    }
    let mut req = spec_request(&decoded, r.entry, r.consts)?;
    req.call_stack_depth = r.inputs.call_stack_depth();
    req.open_cl_mode = r.inputs.open_cl_mode();
    let ep = air::canon::select(&decoded.module, &decoded.abi, &req.entry)?;
    let by_value = reflection::by_value(whole.as_deref().unwrap_or(&decoded), ep, m)?;
    Ok((decoded, req, by_value))
}

/// The decode of the request's module to specialize from: a copy of the code of the one the
/// creation's object holds (read there now where it holds none), else one read for this compile
/// alone.
///
/// Decoding reads the bitcode and nothing else, so every entry of one module, and every
/// descriptor and depth of one function, decodes the same bytes to the same module. A request
/// that shares nothing ([`Shared::Nothing`], which is what [`compile_stage`] and every
/// reflection read of a lone function make) decodes as it always did and keeps nothing.
///
/// A copy leaves the metadata behind, so the decode it is of comes with it.
fn decoded_module(
    r: &Request<'_>,
    m: &mut Meter,
) -> Result<(air::Decoded, Option<Arc<air::Decoded>>), Error> {
    match r.shared {
        Shared::Decode(entries) => {
            let whole = entries.module(&r.air_hash, r.bitcode, m)?;
            Ok((whole.code(), Some(whole)))
        }
        Shared::Entry(..) | Shared::Nothing => Ok((air::decode(r.bitcode, m)?, None)),
    }
}

/// [`specialize_one`], then ordered ([`order_specialized`]): the entry selection reads, whose
/// instruction indices a refusal's location names. [`plan_one`] and `DeviceProfile::specialized_entry` both build it
/// here, so a tool that resolves a refusal's location reads the compile's own entry.
///
/// A request that shares the creation's entries orders the entry there once for the creation
/// ([`StageEntries::ordered`]): the check of the partition its kernel observes and its compile
/// read one ordered entry, the one the object holds and not a copy of it, so a lowering holds no
/// code of the stage beside the object's. A request that shares nothing holds its entry alone.
fn ordered_entry(r: &Request<'_>, m: &mut Meter) -> Result<Arc<Specialized>, Error> {
    if let Shared::Entry(entries, ask) = r.shared {
        return entries.ordered(ask, m);
    }
    let specialized = specialize_one(r, m)?;
    order_specialized(specialized, m).map(Arc::new)
}

/// The specialized entry `specialized` with a block's last store that begins a run of four word
/// stores in the successor its branch takes moved to both successors
/// (`lower::access::quad::sink`), its work weighing [`weights::REST`] whoever asks: a partition
/// check's order and a compile's charge it alike, so a compile that finds the check's order kept
/// is charged what its own would cost.
fn order_specialized(specialized: Specialized, m: &mut Meter) -> Result<Specialized, Error> {
    let Specialized {
        air_hash,
        entry,
        spec,
        before,
    } = specialized;
    let spec = m.weighted(weights::REST, |m| crate::lower::access::quad::sink(spec, m))?;
    Ok(Specialized {
        air_hash,
        entry,
        spec,
        before,
    })
}

/// Entry `entry` of the bare module `bitcode` as [`ordered_entry`] builds it, with the function
/// constants `consts`, the `linked` functions, and the lowering inputs `inputs` (a kernel's
/// `maxCallStackDepth`), under `catch_unwind`: the entry a compile of the same request selects
/// from (`pipeline::testing::specialized_entry`).
#[cfg(test)]
pub(crate) fn specialized_bitcode_entry(
    bitcode: &[u8],
    entry: EntryRef<'_>,
    (consts, linked, inputs): (&FunctionConstantValues, &[LinkedSource<'_>], &LowerInputs),
    m: &mut Meter,
) -> Result<air::Entry, Error> {
    guarded(|| {
        let r = Request::bitcode(bitcode, entry, consts, linked, inputs);
        // The request shares nothing, so the entry is its alone and moves out uncopied.
        ordered_entry(&r, m).map(|specialized| Arc::unwrap_or_clone(specialized).spec)
    })
}

/// [`ordered_entry`], then analyze and select.
fn plan_one(
    r: &Request<'_>,
    p: &DeviceProfile,
    widest: crate::lower::simd::WidestPin,
    m: &mut Meter,
) -> Result<Planned, Error> {
    let analyzed = analyze_one(r, p, m)?;
    let (plan, kernel) = analyzed.select(p, widest, m)?;
    Ok(analyzed.planned(plan, kernel))
}

/// What [`plan_one`] reads of a request before it selects: the ordered entry, what its code read
/// before specialization, the inputs it lowers under, the user varyings it writes alike at every
/// vertex of a primitive, its key, and its analysis. A plan made again past the stage bound
/// (`stage_bound`) selects from it again, without decoding, specializing, ordering or analyzing
/// the entry again.
struct Analyzed {
    key: FunctionCompileKey,
    /// The entry [`ordered_entry`] gave, with what its code read before specialization: the
    /// creation's object's own where the request shares it.
    ordered: Arc<Specialized>,
    inputs: LowerInputs,
    uniform: BTreeSet<VaryingKey>,
    analysis: Arc<EntryAnalysis>,
}

/// What a lowering reads of an ordered entry whatever inputs it lowers under: its memory plan for
/// the profile, whether it observes the partition, whether it is image-only, how it uses its
/// buffers, and what it reads and writes through anything but its bound slots.
struct EntryAnalysis {
    memory: crate::memory::plan::MemoryPlan,
    observed: bool,
    image_only: bool,
    buffers: KernelBuffers,
    unbound: unbound::Unbound,
}

impl EntryAnalysis {
    /// The analysis of the ordered entry `spec` for profile `p`, its work weighing
    /// [`weights::MEMORY`].
    fn of(spec: &air::Entry, p: &DeviceProfile, m: &mut Meter) -> Result<EntryAnalysis, Error> {
        let memory = m.weighted(weights::MEMORY, |m| {
            crate::memory::plan::analyze_memory(spec, p, m)
        })?;
        Ok(EntryAnalysis {
            observed: partition::observes(spec),
            image_only: images::image_only(spec),
            buffers: buffers::buffers(spec, &memory),
            unbound: unbound::unbound(spec, &memory),
            memory,
        })
    }
}

impl Analyzed {
    /// The ordered entry selection and emission read.
    fn spec(&self) -> &air::Entry {
        &self.ordered.spec
    }

    /// The plan of the analyzed entry, keeping the widest mode's pin or weighing it as `widest`
    /// says, and the kernel facts it gives.
    fn select(
        &self,
        p: &DeviceProfile,
        widest: crate::lower::simd::WidestPin,
        m: &mut Meter,
    ) -> Result<(Plan, KernelFacts), Error> {
        let (spec, analysis) = (self.spec(), &*self.analysis);
        let memory = &analysis.memory;
        let plan = m.weighted(weights::SELECT, |m| {
            crate::lower::select::select(spec, memory, p, (&self.inputs, &self.uniform, widest), m)
        })?;
        let kernel = KernelFacts {
            max_total_threads: spec.ep.stage.max_total_threads(),
            work_group_size: spec.ep.stage.work_group_size(),
            flat_local_size: plan
                .dispatch
                .as_ref()
                .is_some_and(|d| d.local_size == LocalSizeForm::Flat),
            // The static part: the objects, and with `[[threadgroup(n)]]` regions the
            // 16-byte-aligned offset where the first region starts. With typed threadgroup
            // objects (no regions), the static part of Metal's own layout, which holds them too.
            static_threadgroup_bytes: if memory.typed_shared.is_empty() {
                crate::memory::arena::TgShape::of(&memory.tg_arena)
                    .static_bytes()
                    .unwrap_or(u64::MAX)
            } else {
                memory.tg_metal_static
            },
            partition_oblivious: !analysis.observed,
            image_only: analysis.image_only,
            buffers: analysis.buffers,
        };
        Ok((plan, kernel))
    }

    /// The plan `plan` of the analyzed entry, with its kernel facts `kernel`.
    fn planned(self, plan: Plan, kernel: KernelFacts) -> Planned {
        Planned {
            key: self.key,
            ordered: self.ordered,
            plan,
            kernel,
            unbound: self.analysis.unbound,
        }
    }
}

/// [`plan_one`]'s reads before it selects ([`Analyzed`]).
fn analyze_one(r: &Request<'_>, p: &DeviceProfile, m: &mut Meter) -> Result<Analyzed, Error> {
    let ordered = ordered_entry(r, m)?;
    let spec = &ordered.spec;
    color_inputs_attached(spec, r.inputs)?;
    let cache = match r.shared {
        Shared::Entry(entries, ask) => Some((entries, ask)),
        _ => None,
    };
    let inputs = lower_inputs_with(spec, r.inputs, p, cache, m)?;
    let uniform = match cache {
        Some((entries, ask)) => entries.uniform_varyings(ask, spec, &inputs, m)?,
        None => uniform_varyings(spec, &inputs, m)?,
    };
    // A partial threadgroups variant runs a kernel's direct `dispatchThreads`, whose invocations
    // past the grid it walks; an object function has its one grid form.
    if inputs.partial_threadgroups && matches!(spec.ep.stage, AbiStage::Object { .. }) {
        let other_form = crate::error::PartialThreadgroupsCause::OtherForm;
        return Err(Unsupported::partial_threadgroups(other_form).into());
    }
    let linked: Vec<LinkedKey<'_>> = r.linked.iter().map(|s| s.key).collect();
    let key = key::function_key(
        &ordered.air_hash,
        &ordered.entry,
        r.consts,
        &p.fingerprint(),
        &key::InputsKey::of(&inputs),
        (&linked, &r.dynamic.key()),
    );
    let analysis = match cache {
        Some((entries, ask)) => entries.analysis(ask, spec, p, m)?,
        None => Arc::new(EntryAnalysis::of(spec, p, m)?),
    };
    Ok(Analyzed {
        key,
        ordered,
        inputs,
        uniform,
        analysis,
    })
}

/// The artifact of `r` for profile `p`. A request that shares the creation's entries takes the
/// lowering kept beside its entry where that is this one ([`StageEntries::artifact`]). The work of
/// no stage with a weight of its own weighs [`weights::REST`].
fn compile_one(
    r: &Request<'_>,
    p: &DeviceProfile,
    m: &mut Meter,
    word_cap: u64,
) -> Result<Arc<FunctionArtifact>, Error> {
    let lower = |analyzed, m: &mut Meter| {
        let bounds = (word_cap, StageBounds::MEASURED);
        lower_bounded(r, analyzed, p, m, bounds, |_| ()).map(|(artifact, _, ())| artifact)
    };
    m.weighted(weights::REST, |m| {
        let analyzed = analyze_one(r, p, m)?;
        match r.shared {
            Shared::Entry(entries, ask) => entries.artifact(ask, analyzed, p, m, lower),
            _ => lower(analyzed, m),
        }
    })
}

/// [`compile_one`], also returning the plan and what `keep` takes of the finished typed module
/// before it is serialized (`compile_bitcode_kept` keeps a copy).
#[cfg(test)]
fn compile_kept<K>(
    r: &Request<'_>,
    p: &DeviceProfile,
    m: &mut Meter,
    word_cap: u64,
    keep: impl FnOnce(&TypedModule) -> K,
) -> Result<(Arc<FunctionArtifact>, Plan, K), Error> {
    compile_bounded(r, p, m, (word_cap, StageBounds::MEASURED), keep)
}

/// [`compile_kept`] under the stage bounds `bounds` where the profile has their defects or bounds
/// every stage (`stage_bound`; [`StageBounds::MEASURED`] in production).
#[cfg(test)]
fn compile_bounded<K>(
    r: &Request<'_>,
    p: &DeviceProfile,
    m: &mut Meter,
    bounds: (u64, StageBounds),
    keep: impl FnOnce(&TypedModule) -> K,
) -> Result<(Arc<FunctionArtifact>, Plan, K), Error> {
    m.weighted(weights::REST, |m| {
        let analyzed = analyze_one(r, p, m)?;
        lower_bounded(r, analyzed, p, m, bounds, keep)
    })
}

/// The lowering of what [`analyze_one`] made of `r`, under the word cap and the stage bounds
/// `bounds`, with its plan and what `keep` takes of the typed module.
fn lower_bounded<K>(
    r: &Request<'_>,
    analyzed: Analyzed,
    p: &DeviceProfile,
    m: &mut Meter,
    (word_cap, bounds): (u64, StageBounds),
    keep: impl FnOnce(&TypedModule) -> K,
) -> Result<(Arc<FunctionArtifact>, Plan, K), Error> {
    let (
        Planned {
            key,
            ordered,
            plan,
            kernel,
            unbound,
        },
        crate::lower::emit::Emitted {
            mut module,
            merged,
            fence_words,
            held,
            integer_halves,
            ..
        },
        entry_weight,
        own_pixel,
    ) = stage_bound::emit(analyzed, p, bounds, m)?;
    let spec = &ordered.spec;
    let function_tables = spec.function_tables.clone();
    let reaches_command_buffers = spec.may_encode_indirect_commands();
    let opencl_math = spec.opencl_math;
    // A binary function's and a function-pointer group's numbering is not measured.
    let unmeasured = r.linked.iter().any(|s| {
        matches!(
            s.key.list,
            crate::pipeline::descriptor::LinkedList::BinaryFunctions
                | crate::pipeline::descriptor::LinkedList::Group(_)
        )
    });
    let (numbered_samplers, numbering_differs) = numbered::samplers(spec, unmeasured);
    let reflection = kept_reflection(spec, &ordered.before)?;
    // Decoded AIR is not needed past emission: the compile's hold on it goes (a creation's object
    // keeps its own).
    drop(ordered);
    // The function's own side effects.
    let writes_memory = crate::spirv::requirements::writes_memory(&module, &fence_words)?;
    // A fragment function's texture slots read only at the fragment's own pixel, as the module
    // emitted without in-place reads proved them (`stage_bound::emit`).
    let own_pixel_textures = own_pixel.unwrap_or_default();
    // A `half` rounded through `OpQuantizeToF16` (`QuantizeForm::Device`): the module records the
    // native note on every profile, a result below the smallest normal half the device's. One
    // rounded by integer arithmetic (`QuantizeForm::Integer`) is Metal's, but for a NaN's bits.
    let mut precision = plan.precision.clone();
    // A draw whose fragment function leaves its stencil output at a color location and does nothing
    // else may be drawn again, under the states that take it so.
    let stage_io = &plan.families.stage_io;
    let colors = (stage_io.interface.outputs.iter())
        .any(|o| matches!(o.role, crate::pipeline::stage_io::IoRole::Color { .. }));
    if stage_io.stencil_value.is_some() && !colors && !writes_memory {
        insert_sorted(&mut precision, PrecisionNote::StencilOutputOverlap);
    }
    let quantize = plan.families.arith.quantize;
    // Whether the device's 16-bit float controls make its conversions Metal's
    // (`lower::arith::narrow::half_controls`).
    let controls = crate::lower::arith::narrow::half_controls(p);
    let halves = crate::lower::arith::narrow::HalfUse::of(&module, m)?;
    let device_quantize =
        quantize == crate::spirv::builder::QuantizeForm::Device && halves.quantizes;
    // A `half` read from its bits by the device's widening, or encoded to them by its narrowing
    // (every profile: `OpFConvert` with `shaderFloat16`, `UnpackHalf2x16` and `PackHalf2x16`
    // without): a NaN's bits are the device's, recorded. Under the float controls its denormals
    // are Metal's, as a single conversion's, also on a driver that folds the round trip; elsewhere
    // the device may flush them, within the native conversion's note.
    let widens = halves.widens || halves.encodes;
    let native_widening = widens && !controls;
    // A `half` rounded through the device's conversion to 16 bits and its widening, with no
    // quantize: Metal's `half(float)` by the Vulkan spec under the float controls, the device's own
    // without them, and a driver's compiler may fold the pair into the value it started from or
    // fuse the `float` operation computing the value into the narrowing and round its exact result
    // once. The module records the native note on every device, a static note of the rounding.
    let sixteen = quantize.sixteen();
    let converts = sixteen && halves.rounds;
    // A `half` so rounded, computed by the device's 16-bit arithmetic, or read from its bits or
    // encoded to them by the device's conversion: the entry declares the 16-bit float controls the
    // device offers and the Vulkan spec lets it declare (`narrow::controlled_modes`), and so
    // requires the device's float-controls properties for them, and no fact. A driver may fold
    // the round trip whatever the entry declares (NVIDIA's does), or compute the 16-bit arithmetic
    // in `float` unrounded (Intel's Windows driver on a UHD Graphics 630 does): the rounding is
    // then the device's, the static note recorded below.
    let half_values = sixteen && (widens || halves.computes || converts);
    let strict = plan.families.arith.preserve.contains(&32);
    let modes = if half_values {
        crate::lower::arith::narrow::controlled_modes(p, strict)
    } else {
        Vec::new()
    };
    if half_values {
        module.declare_modes(&modes);
    }
    // Each control such an entry does not declare leaves its part to the device, recorded by every
    // module that holds one of those operations there and by no other: without `DenormPreserve` a
    // half denormal may flush, without `SignedZeroInfNanPreserve` a zero's sign, an infinity or a
    // NaN is the device's (recorded, as a `float`'s is, where an operation must keep them), and
    // without `RoundingModeRTE` the rounding's direction is, which the native note below holds.
    let half_denormals = half_values && crate::lower::arith::narrow::flushes_half_denormals(p);
    let half_specials = half_values
        && strict
        && !modes.contains(&crate::spirv::ir::ExecMode::SignedZeroInfNanPreserve { width: 16 });
    // An entry whose tangled instructions all stand where their invocations reach them together
    // takes its reconvergence mode only where the module holds one in a loop a back edge re-enters
    // from inside a selection.
    let device_reconvergence =
        crate::lower::simd::reentry::settle(&plan.families.simd, &mut module)?;
    // A `half` `+`, `-`, `*`, `/` or fused multiply-add on the device's 16-bit instructions:
    // Metal's by the Vulkan spec under the controls the entry declares, but a driver's compiler may
    // compute it in `float` between its operands' narrowing and its result's widening and leave it
    // unrounded (Intel's Windows driver on a UHD Graphics 630 does). The module records the native
    // note on every device, a static note of the rounding; and for a `sqrt` alone where the
    // controls do not make it round to nearest.
    let half_arithmetic = halves.arithmetic || (sixteen && halves.computes && !controls);
    // Native half rounding and widening: a module that rounds through the device's quantize or
    // conversion, computes `half` on the device's 16-bit instructions, or widens a `half` by the
    // device where that is not controlled to be Metal's, records each kind, and requires no fact.
    let native_half = [
        // The integer rounding hands a NaN on with its `float` bits.
        (
            widens || integer_halves.0 > 0,
            PrecisionNote::NativeNanEncoding,
        ),
        (device_quantize, PrecisionNote::NativeHalfQuantize),
        (
            converts || native_widening || half_arithmetic,
            PrecisionNote::NativeHalfConversion,
        ),
        (half_denormals, PrecisionNote::DeviceHalfDenormals),
        (half_specials, PrecisionNote::DeviceSignedZeroInfNan),
    ];
    for (recorded, note) in native_half {
        if recorded {
            insert_sorted(&mut precision, note);
        }
    }
    if numbering_differs {
        insert_sorted(&mut precision, PrecisionNote::LinkedSamplerNumbering);
    }
    // A function computed within its bound, as Metal computes it.
    if opencl_math {
        insert_sorted(&mut precision, PrecisionNote::DeviceArithmetic);
    }
    // A sample left to the device's sampler: the device's answer.
    if plan.families.sampler.device_sampling {
        insert_sorted(&mut precision, PrecisionNote::DeviceSampling);
    }
    // The passes since emission are done: the module records its interface and requirements.
    module.rederive()?;
    let stats = crate::pipeline::artifact::ModuleStats {
        entry_weight,
        ..crate::spirv::verify::verify(&module, p, m)?
    };
    let kept = keep(&module);
    let symbols =
        crate::pipeline::link::contract::stage_symbols(&module, &plan.families.stage_io.interface)?;
    // The serializer's id tables live while it writes.
    let ids = crate::spirv::serialize::id_table_bytes(&module);
    m.charge(ids)?;
    let module = crate::spirv::serialize::serialize(module)?;
    // The typed module is gone with its serialization, and its charge with it.
    m.release(ids.saturating_add(held));
    m.charge(module.footprint())?; // The retained words and relocations.

    // The cap holds on what was emitted.
    if u64::try_from(module.words.len()).map_or(true, |w| w > word_cap) {
        return Err(Error::LimitExceeded(crate::error::Limit::SpirvWords));
    }
    let interface = stage_interface(
        &plan,
        symbols,
        writes_memory,
        &merged,
        &function_tables,
        reaches_command_buffers,
        numbered_samplers,
        own_pixel_textures,
        unbound,
    );
    let mut requirements = module.requirements.clone();
    // A blend the fragment function computes over its own read of the attachment, in place and
    // ordered within a draw. This covers 32-bit floats and, without the attachment
    // feedback loop, a `BGR10_XR` or `BGRA10_XR` shader blend that needs the destination.
    if !plan.families.fragment.ordered_colors.is_empty()
        || !plan.families.fragment.tile_image_inputs
            && plan.families.fragment.in_place_colors.keys().any(|c| {
                interface.io.float_colors.contains_key(c) && interface.io.held(*c).blends_float()
            })
    {
        requirements
            .features
            .insert(crate::device::VkFeature::RasterizationOrderColorAttachmentAccess);
    }
    // Every sample, gather and comparison is the device's own sampler's, which the stage records
    // and requires.
    if plan.families.sampler.device_sampling {
        requirements
            .properties
            .insert(crate::device::requirements::VkProperty::DeviceSampling);
    }
    // A kernel that reaches its buffers through storage views of set 0 is contained by its
    // pipeline's robust buffer access 2 (`RuntimeFact::RobustStorageBuffers`), which a pipeline
    // states only where the device enables the pipeline-robustness feature.
    if plan.families.access.robust_views {
        requirements
            .features
            .insert(crate::device::requirements::VkFeature::PipelineRobustness);
    }
    // The set-1 heap's binding flags need their features beside the module's.
    requirements
        .features
        .extend(crate::lower::texture::heap_layout_features(&plan));
    requirements
        .features
        .extend(crate::lower::sampler::heap_layout_features(&plan));
    // Set 1's arrays are written while command buffers reading other elements are pending
    // where the profile has the feature (`link::heap_unused_while_pending`).
    let heap = interface
        .descriptors
        .iter()
        .any(|d| matches!(d.slot.kind, crate::pipeline::sym::ResourceKind::Heap(_)));
    if heap && crate::pipeline::link::heap_unused_while_pending(p) {
        requirements.features.insert(
            crate::device::requirements::VkFeature::DescriptorBindingUpdateUnusedWhilePending,
        );
    }
    // On a portability-subset device interpolation functions also need the subset's member
    // (`VUID-RuntimeSpirv-shaderSampleRateInterpolationFunctions-06325`); lowering emits them
    // only where the device has it.
    {
        use crate::device::requirements::{SpirvCapability, VkExtension, VkFeature};
        let interpolates = requirements
            .spirv_capabilities
            .contains(&SpirvCapability::of(
                crate::spv::Capability::InterpolationFunction,
            ));
        if interpolates
            && p.fields()
                .enabled
                .extensions
                .contains(&VkExtension::KhrPortabilitySubset)
        {
            requirements
                .features
                .insert(VkFeature::ShaderSampleRateInterpolationFunctions);
        }
    }
    // Implementation-defined where a tangled instruction runs without maximal reconvergence
    // (`lower::simd` chooses the entry's reconvergence mode), which the stage's note records.
    if device_reconvergence {
        insert_sorted(&mut precision, PrecisionNote::DeviceReconvergence);
    }
    let artifact = Arc::new(FunctionArtifact {
        key,
        module,
        interface,
        facts: plan.facts.clone(),
        subgroup: plan.subgroup,
        precision,
        strategies: census(&plan, integer_halves),
        stats,
        requirements,
        profile: p.fingerprint(),
        kernel,
        reflection,
        constant_data: (plan.families.access.blob.as_ref())
            .filter(|b| b.device)
            .map(|b| ConstantData::new(b.bytes.clone(), b.addresses.clone())),
    });
    Ok((artifact, plan, kept))
}

/// What a pipeline's reflection states for the compiled entry `spec`, kept in its artifact for a
/// `StageSource::Compiled` stage, from the entry and what its code read before specialization
/// (`before`), as [`stage_reflection`] answers it from a function. `None` where a binding's answer
/// is unmeasured (`Feature::Reflection`).
fn kept_reflection(
    spec: &air::Entry,
    before: &reflection::UnspecializedReads,
) -> Result<Option<reflection::StageReflection>, Error> {
    let answer = reflection::specialized_reads(spec, before).and_then(|read| {
        Ok(reflection::StageReflection {
            bindings: reflection::bindings(
                &read,
                &spec.structs,
                reflection::Channel::Pipeline,
                &spec.function_tables,
                &before.by_value,
            )?,
            attributes: reflection::read_attributes(&read)?,
        })
    });
    match answer {
        Ok(stage) => Ok(Some(stage)),
        Err(Error::Unsupported(u)) if u.feature == Feature::Reflection => Ok(None),
        Err(error) => Err(error),
    }
}

/// The census of `plan`'s strategies, and of the module's roundings to `half` by integer arithmetic
/// (`Emitted::integer_halves`) where it holds any, with their words past the plan's estimates.
fn census(plan: &Plan, integer_halves: (u32, u64)) -> StrategyCensus {
    let mut c = StrategyCensus::default();
    let integer = (integer_halves.0 > 0).then(|| {
        let name = crate::lower::arith::narrow::BY_INTEGERS.to_owned();
        (name, integer_halves)
    });
    for (name, (uses, words)) in plan.census().into_iter().chain(integer) {
        c.entries.insert(name, StrategyUse { uses, words });
    }
    c
}

/// The stage interface the artifact carries: the slots, the push placement, the module's link
/// contract (every descriptor binding and specialization constant it declares), and whether it
/// writes memory. A buffer slot's access is the function's, with what the accesses through loaded
/// or converted pointers may do to a slot whose address escapes (`memory::plan::SlotPlan::wide`),
/// and a read where emission merged a store's partial word into the slot (`merged`): the sub-word
/// store's atomics read the word they modify. A buffer slot at an index of `function_tables` holds
/// a visible-function table read as its words. `reaches_command_buffers` is the canonical entry's
/// `Entry::may_encode_indirect_commands`,
/// `numbered_samplers` the samplers a pipeline state numbers for it (`numbered::samplers`), and
/// `unbound` what it reads and writes through anything but its bound slots (`unbound`).
fn stage_interface(
    plan: &Plan,
    symbols: crate::pipeline::link::contract::StageSymbols,
    writes_memory: bool,
    merged: &std::collections::BTreeSet<crate::pipeline::sym::SlotRef>,
    function_tables: &std::collections::BTreeSet<u32>,
    reaches_command_buffers: bool,
    numbered_samplers: Vec<crate::pipeline::interface::NumberedSampler>,
    own_pixel_textures: Vec<u32>,
    unbound: unbound::Unbound,
) -> StageInterface {
    use crate::pipeline::interface::{BufferKind, BufferSlot};
    let mut slots = std::collections::BTreeMap::new();
    for c in plan.slots.iter().flatten() {
        let mut access = c.access;
        access.read |= merged.contains(&c.slot);
        let table = c.slot.class == SlotClass::Buffer && function_tables.contains(&c.slot.index);
        slots.insert(
            c.slot,
            SlotInterface::Buffer(BufferSlot {
                access,
                window: c.window,
                form: c.form,
                kind: if table {
                    BufferKind::VisibleFunctionTable
                } else {
                    BufferKind::Buffer
                },
                attributes_alone: false,
            }),
        );
    }
    for s in plan.families.texture.slots.values() {
        if let Some(t) = s.interface() {
            slots.insert(s.slot, SlotInterface::Texture(t));
        }
    }
    for s in plan.families.sampler.slots.values() {
        slots.insert(s.slot, SlotInterface::Sampler(s.interface()));
    }
    // Pulled vertex attributes' source buffers with slots of their own; a shared one is its
    // argument's slot above.
    slots.extend(crate::lower::access::pulled::slot_interfaces(
        &plan.families.access,
    ));
    // Intersection function tables, read-only word slots of the ray tracing family.
    slots.extend(crate::lower::raytracing::slot_interfaces(plan));
    StageInterface {
        stage: plan.stage,
        slots,
        push: plan.push.clone(),
        descriptors: symbols.descriptors,
        spec: symbols.spec,
        io: plan.families.stage_io.interface.clone(),
        tessellation: crate::lower::tessellation::interface(plan),
        writes_memory,
        payload: plan.families.mesh.payload,
        mesh_outputs: plan.families.mesh.output_shape(),
        reaches_command_buffers,
        reads_unbound_resources: unbound.reads,
        writes_unbound_resources: unbound.writes,
        unbound_storage_textures: unbound.storage_textures,
        writes_unbound_textures: unbound.texture_writes,
        reaches_unbound_handles: unbound.handles,
        numbered_samplers,
        own_pixel_textures,
        in_place_colors: (plan.families.fragment.in_place_colors.keys().copied()).collect(),
        in_place_textures: (plan.families.texture.in_place.keys().copied()).collect(),
        private_bytes: plan.private_bytes,
        handle_float_images: plan.families.access.heap_extended,
        handle_float_writes: plan.families.texture.handle_float_writes,
        handle_texel_reads: plan.families.texture.handle_texel_reads,
        handle_samplers: plan.families.sampler.handle_samplers,
    }
}

#[cfg(test)]
mod push_end_tests {
    use super::*;
    use crate::error::Limit;
    use crate::Budget;

    fn key(tag: usize) -> FunctionCompileKey {
        let mut bytes = [0u8; 32];
        bytes[..std::mem::size_of::<usize>()].copy_from_slice(&tag.to_le_bytes());
        FunctionCompileKey::new(bytes)
    }

    #[test]
    fn push_end_cache_replays_charges_skips_errors_and_evicts_lru() {
        let entries = StageEntries::new();
        let budget = Budget::standard();
        let mut m1 = Meter::new(&budget);
        let got = entries
            .push_end(key(1), &[], &mut m1, |m| {
                m.tick(10)?;
                m.charge(2048)?;
                m.release(1024);
                Ok(32)
            })
            .expect("first compute");
        assert_eq!(got, 32);
        assert_eq!(entries.push_ends(), (1, 0));

        // Cache hit must not rerun the closure and must charge identical work and ledger peak.
        let mut m2 = Meter::new(&budget);
        let hit = entries
            .push_end(key(1), &[], &mut m2, |_| {
                unreachable!("cached push_end recomputed")
            })
            .expect("cached hit");
        assert_eq!(hit, 32);
        assert_eq!(entries.push_ends(), (1, 1));
        assert_eq!(m2.work(), m1.work());
        assert_eq!(m2.ledger_peak(), m1.ledger_peak());
        assert_eq!(m2.ledger(), m1.ledger());

        // Same post-elision vertex key with different pre-elision stepped attributes must stay
        // distinct so each descriptor's own budget charge is replayed.
        let mut m_stepped = Meter::new(&budget);
        let stepped_got = entries
            .push_end(key(1), &[0], &mut m_stepped, |m| {
                m.tick(25)?;
                m.charge(4096)?;
                m.release(2048);
                Ok(32)
            })
            .expect("stepped compute");
        assert_eq!(stepped_got, 32);
        assert_eq!(entries.push_ends(), (2, 1));
        let mut m_stepped_hit = Meter::new(&budget);
        let _ = entries
            .push_end(key(1), &[0], &mut m_stepped_hit, |_| {
                unreachable!("cached stepped push_end recomputed")
            })
            .expect("stepped hit");
        assert_eq!(m_stepped_hit.work(), m_stepped.work());
        assert_ne!(m_stepped_hit.work(), m1.work());

        // Tighter work or ledger bounds must fail identically on cached replay.
        let mut low_work = Meter::with_caps(&budget, 5, 4096);
        assert!(matches!(
            entries.push_end(key(1), &[], &mut low_work, |_| unreachable!()),
            Err(Error::LimitExceeded(Limit::WorkUnits))
        ));
        let mut low_bytes = Meter::with_caps(&budget, 100, 1024);
        assert!(matches!(
            entries.push_end(key(1), &[], &mut low_bytes, |_| unreachable!()),
            Err(Error::LimitExceeded(Limit::LedgerBytes))
        ));

        // Refusals are not cached.
        let mut m_err = Meter::new(&budget);
        assert!(entries
            .push_end(key(2), &[], &mut m_err, |_| {
                Err(Error::LimitExceeded(Limit::WorkUnits))
            })
            .is_err());
        let retry = entries
            .push_end(key(2), &[], &mut Meter::new(&budget), |_| Ok(48))
            .expect("retry after refusal");
        assert_eq!(retry, 48);

        // Touch key(1) (`&[]`) so order is [(key(1), &[0]), (key(2), &[]), (key(1), &[])].
        // Inserting KEPT_PUSH_ENDS - 1 new keys fills capacity past KEPT_PUSH_ENDS, evicting
        // (key(1), &[0]) and (key(2), &[]) (LRU) while retaining (key(1), &[]).
        let _ = entries.push_end(key(1), &[], &mut Meter::new(&budget), |_| unreachable!());
        for i in 0..KEPT_PUSH_ENDS - 1 {
            let k = key(10 + i);
            let val = u32::try_from(i).expect("small test bound") * 4;
            assert_eq!(
                entries
                    .push_end(k, &[], &mut Meter::new(&budget), |_| Ok(val))
                    .expect("fill"),
                val
            );
        }
        // key(1) must still be cached (proves LRU rather than FIFO).
        assert_eq!(
            entries
                .push_end(key(1), &[], &mut Meter::new(&budget), |_| {
                    panic!("LRU entry key(1) must remain cached after touch")
                })
                .expect("key(1) hit"),
            32
        );
        // key(2) was the least-recently-used entry and must have been evicted.
        let mut recomputed = false;
        let after_evict = entries
            .push_end(key(2), &[], &mut Meter::new(&budget), |_| {
                recomputed = true;
                Ok(64)
            })
            .expect("recompute evicted LRU key(2)");
        assert!(recomputed);
        assert_eq!(after_evict, 64);
    }
}

#[cfg(test)]
mod uniform_varyings_tests {
    use super::*;
    use crate::Budget;

    fn vertex_entry_returning_constant() -> air::Entry {
        use crate::air::abi::{
            AirAbi, ArgTypeInfo, CompileOptions, EntryPoint, ModuleLimits, OutputBinding,
            OutputRole, ParamBinding, ParamRole, Slot, Stage as AbiStage, UserKey,
        };
        use crate::air::ir::{
            Body, CallConv, Const, Constant, DataLayout, FnAttrs, Function as IrFunction, Idx,
            Inst, InstId, InstKind, Linkage, Module as IrModule, ModuleParts, Param, ParamAttrs,
            Type, UnnamedAddr, Value, Visibility,
        };

        let mut m = Meter::new(&Budget::standard());
        let mut parts = ModuleParts {
            data_layout: DataLayout::default(),
            ..ModuleParts::default()
        };
        let void_ty = parts.types.intern(Type::Void, &mut m).expect("void");
        let f32_ty = parts.types.intern(Type::Float, &mut m).expect("float");
        let fn_ty = parts
            .types
            .intern(
                Type::Function {
                    ret: f32_ty,
                    params: Box::new([f32_ty]),
                    vararg: false,
                },
                &mut m,
            )
            .expect("fn_ty");
        let ret_const = parts
            .consts
            .intern(
                Constant {
                    ty: f32_ty,
                    value: Const::Null,
                },
                &mut m,
            )
            .expect("ret_const");
        let sym = parts.symbols.intern(b"vs_main", &mut m).expect("sym");
        let mut body = Body::default();
        let inst = body
            .push_inst(
                Inst {
                    kind: InstKind::Ret(Some(Value::Const(ret_const))),
                    ty: void_ty,
                },
                &mut m,
            )
            .expect("ret inst");
        body.blocks
            .push(
                crate::air::ir::Block {
                    start: inst,
                    end: InstId::new(u32::try_from(inst.index()).expect("inst") + 1),
                    name: None,
                },
                &mut m,
            )
            .expect("block");
        let func = parts
            .funcs
            .push(
                IrFunction {
                    name: sym,
                    ty: fn_ty,
                    linkage: Linkage::External,
                    visibility: Visibility::Default,
                    unnamed_addr: UnnamedAddr::Significant,
                    cconv: CallConv::C,
                    attrs: FnAttrs::default(),
                    ret_attrs: ParamAttrs::default(),
                    params: Box::new([Param::default()]),
                    body: Some(Arc::new(body)),
                    section: None,
                    align: None,
                },
                &mut m,
            )
            .expect("ir fn");
        let module = IrModule::new(parts, &mut m).expect("verified module");
        let location = Slot {
            index: AbiInt::Const(0),
            count: AbiInt::Const(1),
        };
        let ep = EntryPoint {
            func,
            stage: AbiStage::Vertex { patch: None },
            params: vec![ParamBinding {
                param: 0,
                role: ParamRole::VertexInput { location },
                unused: false,
                predicate: None,
                ty: ArgTypeInfo::default(),
                name: None,
            }],
            outputs: vec![OutputBinding {
                field: 0,
                role: OutputRole::VertexOutput(UserKey(Box::from(*b"color"))),
                shared: false,
                predicate: None,
                ty: ArgTypeInfo::default(),
                name: None,
            }],
            name: DiagName::new("vs_main"),
            user_annotation: None,
            mismatched_component_counts: false,
        };
        let abi = AirAbi {
            air_version: None,
            language: None,
            compile: CompileOptions::default(),
            limits: ModuleLimits::default(),
            entries: vec![ep],
            function_constants: Vec::new(),
            static_samplers: Vec::new(),
            global_bindings: Vec::new(),
            external_initializations: Vec::new(),
            visible_function_refs: Vec::new(),
            visible_functions: Vec::new(),
            intersection_functions: Vec::new(),
            core_image_kernels: Vec::new(),
            linkage_signature: None,
            structs: Vec::new(),
            producer: None,
        };
        let req = SpecRequest {
            entry: "vs_main".to_owned(),
            constants: BTreeMap::new(),
            call_stack_depth: 0,
            open_cl_mode: false,
        };
        air::canon::specialize(module, &abi, &req, &mut m).expect("specialized")
    }

    fn fd_tag(tag: usize) -> FunctionDescriptor {
        let mut hash = [0u8; 32];
        hash[..std::mem::size_of::<usize>()].copy_from_slice(&tag.to_le_bytes());
        FunctionDescriptor::new(Function::synthetic("vs_main", hash))
    }

    #[test]
    fn uniform_varyings_cache_replays_charges_differentiates_stepped_and_evicts_lru() {
        let entries = StageEntries::new();
        let budget = Budget::standard();
        let spec = vertex_entry_returning_constant();
        let fd1 = fd_tag(1);
        let ask1 = StageAsk::of(&fd1, 0, false);
        let inputs_plain = LowerInputs::new();

        // Non-vertex stages bypass the cache entirely without populating entries.
        let mut frag_spec = spec.clone();
        frag_spec.ep.stage = AbiStage::Fragment {
            early_fragment_tests: false,
        };
        let frag_res = entries
            .uniform_varyings(ask1, &frag_spec, &inputs_plain, &mut Meter::new(&budget))
            .expect("fragment fast-path");
        assert!(frag_res.is_empty());
        assert_eq!(entries.uniform_varyings_counts(), (0, 0));

        // Vertex miss -> hit must return equal VaryingKey set and replay exact Meter charges.
        let mut m1 = Meter::new(&budget);
        let u1 = entries
            .uniform_varyings(ask1, &spec, &inputs_plain, &mut m1)
            .expect("first miss");
        assert!(u1.contains(&VaryingKey::user(b"color")));
        assert_eq!(entries.uniform_varyings_counts(), (1, 0));

        let mut m2 = Meter::new(&budget);
        let u2 = entries
            .uniform_varyings(ask1, &spec, &inputs_plain, &mut m2)
            .expect("cached hit");
        assert_eq!(u1, u2);
        assert_eq!(entries.uniform_varyings_counts(), (1, 1));
        assert_eq!(m2.work(), m1.work());
        assert_eq!(m2.ledger_peak(), m1.ledger_peak());
        assert_eq!(m2.ledger(), m1.ledger());

        // A compile asks under its own stage's weight: the charge is the same whoever asks.
        let mut m3 = Meter::new(&budget);
        let u3 = m3
            .weighted(weights::SELECT, |m| {
                entries.uniform_varyings(ask1, &spec, &inputs_plain, m)
            })
            .expect("a compile's hit");
        assert_eq!(u3, u1);
        assert_eq!(entries.uniform_varyings_counts(), (1, 2));
        assert_eq!(m3.work(), m1.work());

        // Different `stepped` attributes (instanced vs per-vertex) must not collide.
        let mut inputs_inst = LowerInputs::new();
        inputs_inst.instanced_attributes.insert(0);
        let u_inst = entries
            .uniform_varyings(ask1, &spec, &inputs_inst, &mut Meter::new(&budget))
            .expect("instanced miss");
        assert_eq!(u_inst, u1);
        assert_eq!(entries.uniform_varyings_counts(), (2, 2));

        // Filling past KEPT_UNIFORM_VARYINGS evicts the LRU entry (`fd1` plain after `fd1` inst
        // was added; touch `fd1` inst so `fd1` plain is oldest).
        let _ = entries
            .uniform_varyings(ask1, &spec, &inputs_inst, &mut Meter::new(&budget))
            .expect("touch instanced");
        for i in 0..KEPT_UNIFORM_VARYINGS {
            let fdi = fd_tag(100 + i);
            let _ = entries
                .uniform_varyings(
                    StageAsk::of(&fdi, 0, false),
                    &spec,
                    &inputs_plain,
                    &mut Meter::new(&budget),
                )
                .expect("evict fill");
        }
        let made_before = entries.uniform_varyings_counts().0;
        let _ = entries
            .uniform_varyings(ask1, &spec, &inputs_plain, &mut Meter::new(&budget))
            .expect("recomputed after LRU eviction");
        assert_eq!(entries.uniform_varyings_counts().0, made_before + 1);
    }
}
