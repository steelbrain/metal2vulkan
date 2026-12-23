//! Link: binding numbers, locations, spec ids, the pipeline layout, and pipeline-wide limits.
//!
//! Link assigns only numbers inside fixed storage classes; nothing it produces changes which
//! instructions a function contains. It reads each stage's link contract (`StageInterface`), never
//! the words:
//!
//! - **Bindings.** Every descriptor binding symbol of every stage is numbered densely in set 0 in
//!   [`ResourceSlot`] order (stage, kind, index), so the layout has no hole and no two Metal
//!   argument tables collide. Each binding lists exactly the Vulkan stage of the stage that
//!   declares it (`StageInterface::vk_stage`: a post-tessellation vertex function's is the
//!   evaluation stage), as does each push constant range. A combined image sampler's, a heap
//!   sampler's, or a separate sampler's constexpr sampler is its binding's immutable sampler, made
//!   for its use.
//! - **The heap**. Set 1 exists exactly when some stage declares a heap array
//!   (`ResourceKind::Heap`): the same layout for every pipeline ([`identity_set`]), the sampled-
//!   and storage-image arrays, the three sampler arrays and the two texel-buffer arrays, each
//!   element the resource whose resource ID holds its index (`docs/RESOURCE-ID.md`), every class
//!   a stage declares a variable of its descriptor type's binding, `PARTIALLY_BOUND |
//!   UPDATE_AFTER_BIND | UPDATE_UNUSED_WHILE_PENDING` in an `UPDATE_AFTER_BIND_POOL` set, so one
//!   heap set serves every command buffer.
//! - **Input attachments.** Set 3 exists exactly when the fragment stage reads an input attachment
//!   (`ResourceKind::InputAttachment`, `VariantKey::input_attachments`): binding `c` colour `c`'s,
//!   of input attachment index `c` ([`INPUT_ATTACHMENT_SET`]). Sets 1 and 2 are then held empty
//!   where no stage reads a heap array or a second plane.
//! - **Specialization ids** are numbered densely in [`SpecKey`] order over the pipeline; a key two
//!   stages declare gets one id.
//! - **Locations** ([`varyings`]) from each stage's stage-IO contract: attributes densely by index,
//!   colors at their attachment, varyings by user key from the vertex side, packed into components
//!   when the dense numbering exceeds the interface limits.
//! - **Pipeline-wide limits**: the `maxDescriptorSet*` sums over stages and
//!   `maxBoundDescriptorSets`. A breach is `Unsupported{DescriptorCount}` naming the limit, never
//!   a code change. Per-stage limits are `select`'s.
//! - **Render state** ([`vertex`], [`graphics`]): `VertexInputState` and `GraphicsState` from the
//!   descriptor, checked against the vertex stage's compiled fetch projection, with the fragment
//!   stage's framebuffer fetch through pushed textures, and the
//!   precision notes of the formats fixed-function vertex input converts for the vertex stage
//!   (`vertex::fixed_function_notes`), which the module, shared by every such format, cannot
//!   record, with the measured properties a conversion relies on in place of a note. A mesh
//!   render pipeline has an object stage when it has an object function, its mesh stage, and a
//!   fragment stage exactly when it rasterizes; its `GraphicsState` is a render pipeline's with the
//!   mesh stage in the vertex stage's place, and it has no vertex input.

pub mod band;
pub mod contract;
pub mod graphics;
pub mod mesh;
pub mod tessellation;
pub mod varyings;
pub mod vertex;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::cache::VariantKey;
use crate::device::requirements::VkFeature;
use crate::device::requirements::VkLimit;
use crate::device::DeviceProfile;
use crate::error::{
    Capability, DescriptorError, Error, Feature, IdentityCause, InternalError, InternalKind,
    Unsupported,
};
use crate::library::FunctionArtifact;
use crate::metal;
use crate::pipeline::artifact::{PrecisionNote, SpecConstant, SpecializationLayout};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, MeshPipelineDescriptor, RenderPipelineDescriptor,
    TessellationDescriptor, VertexDescriptor,
};
use crate::pipeline::graphics::GraphicsState;
use crate::pipeline::interface::{PipelineInterface, StageDescriptor, StageInterface};
use crate::pipeline::layout::{
    BindingSource, DescriptorBinding, DescriptorSetLayout, PipelineLayout, PushConstantRange,
};
use crate::pipeline::stage_io::StageBuiltin;
use crate::pipeline::sym::{
    HandleClass, PushField, ResourceKind, ResourceSlot, SlotClass, SlotRef, SpecKey, Stage,
};
use crate::pipeline::sym::{Symbol, VaryingKey};
use crate::pipeline::vertex::VertexInputState;
use crate::spirv::serialize::SymbolTable;
use crate::vk;

/// What link assigned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkTable {
    /// `(set, binding)` of each descriptor binding symbol.
    pub bindings: BTreeMap<ResourceSlot, (u32, u32)>,
    /// `(location, component)` of each varying.
    pub locations: BTreeMap<VaryingKey, (u32, u32)>,
    /// The `SpecId` of each specialization key.
    pub spec: BTreeMap<SpecKey, u32>,
}

impl SymbolTable for LinkTable {
    fn resolve(&self, sym: &Symbol) -> Option<u32> {
        match sym {
            Symbol::Binding(r) => self.bindings.get(r).map(|b| b.1),
            Symbol::DescriptorSet(r) => self.bindings.get(r).map(|b| b.0),
            Symbol::Location(k) => self.locations.get(k).map(|l| l.0),
            Symbol::Component(k) => self.locations.get(k).map(|l| l.1),
            Symbol::SpecId(k) => self.spec.get(k).copied(),
        }
    }
}

/// The pipeline-level inputs of link.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LinkInputs {
    /// One function linked alone (per-function tests and validation): any stage; varyings are
    /// numbered by the stage-only scheme; no vertex input or graphics state.
    #[default]
    Standalone,
    /// A compute pipeline: exactly one kernel.
    Compute,
    /// A render pipeline: a vertex stage, then a fragment stage when rasterization is enabled.
    Render(Box<RenderLinkInputs>),
    /// A mesh render pipeline: an object stage when it has an object function, its mesh stage,
    /// then a fragment stage exactly when rasterization is enabled. Its fixed-function state is
    /// a render pipeline's without a vertex descriptor, tessellation or amplification.
    Mesh(Box<RenderLinkInputs>),
}

impl LinkInputs {
    /// One function linked alone.
    pub fn standalone() -> LinkInputs {
        LinkInputs::Standalone
    }

    /// A compute pipeline.
    pub fn compute() -> LinkInputs {
        LinkInputs::Compute
    }

    /// A render pipeline of `desc`'s fixed-function state under `variant`. Every attribute is
    /// pulled under the de-indexed and private list forms, under
    /// [`VariantKey::pulled_attributes`] and for a descriptor made for indirect command buffers
    /// (`supportIndirectCommandBuffers`), as their vertex stage is compiled.
    pub fn render_variant(desc: &RenderPipelineDescriptor, variant: &VariantKey) -> LinkInputs {
        let mut r = RenderLinkInputs::from(desc);
        r.pull_every = variant.primitive_id_indices.is_some()
            || variant.private_list
            || variant.pulled_attributes
            || desc.support_indirect_command_buffers;
        r.line_band = variant.line_band;
        LinkInputs::Render(Box::new(r))
    }

    /// A mesh render pipeline of `desc`'s fixed-function state.
    pub fn mesh(desc: &MeshPipelineDescriptor) -> LinkInputs {
        LinkInputs::Mesh(Box::new(RenderLinkInputs::from(desc)))
    }
}

/// The fixed-function part of a render pipeline descriptor that link maps (the stage sources
/// are compiled before link).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderLinkInputs {
    pub vertex_descriptor: Option<VertexDescriptor>,
    pub color_attachments: [Option<ColorAttachmentDescriptor>; 8],
    pub depth_format: Option<metal::PixelFormat>,
    pub stencil_format: Option<metal::PixelFormat>,
    pub raster_sample_count: u32,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub rasterization_enabled: bool,
    pub input_primitive_topology: metal::PrimitiveTopologyClass,
    /// The variant pulls every attribute (`vertex::vertex_fetch_projection_for`'s `pull_every`):
    /// the de-indexed and private list forms (`VariantKey::primitive_id_indices`,
    /// `VariantKey::private_list`), `VariantKey::pulled_attributes` and a pipeline made for
    /// indirect command buffers
    /// (`RenderPipelineDescriptor::support_indirect_command_buffers`), whose vertex stage is
    /// compiled so.
    pub pull_every: bool,
    /// `maxVertexAmplificationCount`.
    pub max_vertex_amplification_count: u32,
    /// The descriptor's tessellation state: read when the vertex stage is a post-tessellation
    /// vertex function (`None`: Metal's defaults), ignored otherwise.
    pub tessellation: Option<TessellationDescriptor>,
    /// `textureWriteRoundingMode`: the color writes the fragment stage rounds by.
    pub texture_write_rounding_mode: metal::TextureWriteRoundingMode,
    /// The variant draws its lines, or its triangles' edges, as bands through synthesized
    /// tessellation stages (`VariantKey::line_band`, [`band`]), each patch one primitive of this
    /// kind; `None` for every other variant.
    pub line_band: Option<crate::pipeline::BandPrimitive>,
}

impl RenderLinkInputs {
    /// Metal's defaults: one sample, rasterization on, no attachments, no vertex descriptor.
    pub fn new() -> RenderLinkInputs {
        RenderLinkInputs {
            vertex_descriptor: None,
            color_attachments: Default::default(),
            depth_format: None,
            stencil_format: None,
            raster_sample_count: 1,
            alpha_to_coverage: false,
            alpha_to_one: false,
            rasterization_enabled: true,
            input_primitive_topology: metal::PrimitiveTopologyClass::Unspecified,
            pull_every: false,
            max_vertex_amplification_count: 1,
            tessellation: None,
            texture_write_rounding_mode: metal::TextureWriteRoundingMode::TowardZero,
            line_band: None,
        }
    }
}

impl Default for RenderLinkInputs {
    fn default() -> RenderLinkInputs {
        RenderLinkInputs::new()
    }
}

impl From<&RenderPipelineDescriptor> for RenderLinkInputs {
    fn from(d: &RenderPipelineDescriptor) -> RenderLinkInputs {
        RenderLinkInputs {
            vertex_descriptor: d.vertex_descriptor.clone(),
            color_attachments: d.color_attachments,
            depth_format: d.depth_format,
            stencil_format: d.stencil_format,
            raster_sample_count: d.raster_sample_count,
            alpha_to_coverage: d.alpha_to_coverage,
            alpha_to_one: d.alpha_to_one,
            rasterization_enabled: d.rasterization_enabled,
            input_primitive_topology: d.input_primitive_topology,
            pull_every: false,
            max_vertex_amplification_count: d.max_vertex_amplification_count,
            tessellation: d.tessellation,
            texture_write_rounding_mode: d.texture_write_rounding_mode,
            line_band: None,
        }
    }
}

impl From<&MeshPipelineDescriptor> for RenderLinkInputs {
    fn from(d: &MeshPipelineDescriptor) -> RenderLinkInputs {
        RenderLinkInputs {
            color_attachments: d.color_attachments,
            depth_format: d.depth_format,
            stencil_format: d.stencil_format,
            raster_sample_count: d.raster_sample_count,
            alpha_to_coverage: d.alpha_to_coverage,
            alpha_to_one: d.alpha_to_one,
            rasterization_enabled: d.rasterization_enabled,
            max_vertex_amplification_count: d.max_vertex_amplification_count,
            texture_write_rounding_mode: d.texture_write_rounding_mode,
            ..RenderLinkInputs::new()
        }
    }
}

/// What link produces for one pipeline.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Linked {
    pub table: LinkTable,
    pub layout: PipelineLayout,
    /// Empty except for a render pipeline.
    pub vertex_input: VertexInputState,
    /// The precision notes of the vertex stage's fixed-function attributes under this pipeline's
    /// vertex descriptor (`vertex::fixed_function_notes`), sorted: the compile API adds them to the
    /// vertex stage's notes. Empty but for a render pipeline whose vertex input converts a
    /// format otherwise than Metal's fetch may.
    pub vertex_notes: Vec<PrecisionNote>,
    /// The precision notes of the pipeline's fixed-function fragment operations under its graphics
    /// state (`graphics::coverage_notes`) and of the device's conversions of its fragment
    /// function's float outputs under its color attachments (`color_writes::conversion_notes`),
    /// sorted: the compile API adds them to the fragment stage's notes. Empty but for a render
    /// pipeline that covers by alpha (`PrecisionNote::DeviceAlphaCoverage`) or whose fragment
    /// function writes a float output to an attachment whose format converts it.
    pub fragment_notes: Vec<PrecisionNote>,
    pub interface: PipelineInterface,
    /// `Some` exactly for a render pipeline.
    pub graphics: Option<GraphicsState>,
    /// The specialization constants of each stage, with their link-assigned ids, in stage order.
    pub specialization: Vec<(Stage, SpecializationLayout)>,
    /// The synthesized control stage of a tessellation pipeline, with its push fields placed: the
    /// compile API builds its vertex and control stages from it.
    pub control: Option<tessellation::control::Control>,
    /// The synthesized control and evaluation stages of a render pipeline variant that draws its
    /// lines as bands ([`band`]), with their push range placed: the compile API builds them.
    pub band: Option<band::LineBand>,
    /// The launcher task stage of a mesh render pipeline without an object function
    /// ([`mesh::Launcher`]), with its push field placed: the compile API builds it.
    pub launcher: Option<mesh::Launcher>,
}

impl SymbolTable for Linked {
    fn resolve(&self, sym: &Symbol) -> Option<u32> {
        self.table.resolve(sym)
    }
}

/// A render pipeline's fragment function pushes after its vertex function: its push fields
/// start at or past the vertex function's end (`push::fragment_base`: past the control stage's
/// range behind a post-tessellation function that pushes nothing), which the floor's one range
/// gives where the fragment compiled under its vertex function's
/// `CompiledFunction::fragment_push_base`. `InvalidDescriptor(PushBase)` where it does not.
fn check_push_base(ifaces: &[&StageInterface]) -> Result<(), Error> {
    let [vertex, fragment, ..] = ifaces else {
        return Ok(());
    };
    if vertex.stage != Stage::Vertex || fragment.stage != Stage::Fragment {
        return Ok(());
    }
    let vertex_end = crate::lower::push::fragment_base(&vertex.push, vertex.tessellation.is_some());
    match fragment.push.push_range {
        Some((start, _)) if start < vertex_end => {
            Err(Error::InvalidDescriptor(DescriptorError::PushBase {
                fragment: start,
                vertex_end,
            }))
        }
        _ => Ok(()),
    }
}

/// Link the stages of one pipeline (see the module docs). `stages` are in pipeline order
/// (vertex, then fragment).
pub fn link(
    stages: &[&FunctionArtifact],
    inputs: &LinkInputs,
    p: &DeviceProfile,
) -> Result<Linked, Error> {
    let ifaces: Vec<&StageInterface> = stages.iter().map(|a| &a.interface).collect();
    check_stages(&ifaces, inputs)?;
    check_push_base(&ifaces)?;
    // A render pipeline whose vertex function is post-tessellation adds the synthesized vertex
    // and control stages: the control stage's factor and patch index buffers and push range.
    let plan = match (inputs, ifaces.first().and_then(|i| i.tessellation)) {
        (LinkInputs::Render(r), Some(stage)) => {
            tessellation::check_fragment(ifaces.get(1).copied())?;
            let records = (ifaces.first()).is_some_and(|i| {
                (i.push.fields.iter()).any(|f| f.field == PushField::IndirectRecords)
            });
            Some(tessellation::control_plan(
                r.tessellation.as_ref(),
                (stage, records),
                r.max_vertex_amplification_count,
                p,
            )?)
        }
        _ => None,
    };
    // A variant that draws its lines, or its triangles' edges, as bands draws them through
    // synthesized tessellation stages.
    let band = match inputs {
        LinkInputs::Render(r) => match r.line_band {
            Some(primitive) => Some(band::plan(
                &ifaces,
                primitive,
                r.max_vertex_amplification_count,
                p,
            )?),
            None => None,
        },
        _ => None,
    };
    // A mesh function reads its payload within its object function's.
    if let LinkInputs::Mesh(_) = inputs {
        mesh::payload(&ifaces)?;
    }
    let mut table = LinkTable::default();
    let mut layout = layout(&ifaces, &mut table, p)?;
    count_variables(&mut layout, stages, &table);
    let control = match plan {
        Some(plan) => {
            let (bytes, align) = plan.push_bytes();
            let offset = tessellation::push_offset(
                &layout.push_constants,
                (bytes, align),
                Feature::Tessellation,
                p,
            )?;
            layout.push_constants.push(PushConstantRange {
                stages: vk::ShaderStageFlags::TESSELLATION_CONTROL,
                offset,
                size: bytes,
            });
            Some((plan, offset))
        }
        None => None,
    };
    let band = match band {
        Some(mut b) => {
            b.push_offset = tessellation::push_offset(
                &layout.push_constants,
                (band::LineBand::PUSH_BYTES, band::LineBand::PUSH_BYTES),
                Feature::WideLines,
                p,
            )?;
            layout.push_constants.push(PushConstantRange {
                stages: vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                offset: b.push_offset,
                size: band::LineBand::PUSH_BYTES,
            });
            Some(b)
        }
        None => None,
    };
    // A mesh render pipeline without an object function draws through the launcher.
    let launcher = match inputs {
        LinkInputs::Mesh(_) => mesh::Launcher::plan(&ifaces, &mut layout.push_constants, p)?,
        _ => None,
    };
    let specialization = specialize(&ifaces, &mut table)?;
    table.locations = varyings::assign(stages, p)?;
    let mut interface = pipeline_interface(&ifaces);
    // The address form's control stage states its push fields as the vertex stage's.
    if let Some(placement) = control.and_then(|(plan, offset)| plan.placement(offset)) {
        interface.push.push(placement);
    }
    // The launcher states its field as the object stage's, first.
    if let Some(l) = &launcher {
        interface.push.insert(0, l.placement());
    }
    let mut vertex_notes = Vec::new();
    let mut fragment_notes = Vec::new();
    let (vertex_input, graphics) = match inputs {
        LinkInputs::Render(r) => {
            let vs = ifaces.first().ok_or_else(|| missing_stage(Stage::Vertex))?;
            let vi = match control {
                Some(_) => tessellation::vertex_input_state(vs, r.vertex_descriptor.as_ref())?,
                None => {
                    let vi = vertex::vertex_input_state(
                        vs,
                        r.vertex_descriptor.as_ref(),
                        r.pull_every,
                        &table.locations,
                        p,
                    )?;
                    vertex_notes = vertex::fixed_function_notes(vs, r.vertex_descriptor.as_ref())?;
                    vi
                }
            };
            let ts = control.map(|(plan, offset)| plan.state(offset));
            let fragment = stages.get(1).copied();
            let mut gs = render_state(r, vs, fragment, &vi, ts, p)?;
            fragment_notes = conversion_notes(r, fragment, p);
            // A band variant draws each primitive as a patch of its vertices, which no draw
            // changes.
            if let Some(b) = &band {
                gs.topology = vk::PrimitiveTopology::PATCH_LIST;
                gs.dynamic_states.retain(|d| {
                    !matches!(
                        *d,
                        vk::DynamicState::PRIMITIVE_TOPOLOGY
                            | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                    )
                });
                gs.line_band = Some(crate::pipeline::graphics::LineBandState {
                    push_offset: b.push_offset,
                    primitive: b.primitive,
                });
            }
            (vi, Some(gs))
        }
        // The mesh stage stands in the vertex stage's place; the fragment stage follows it.
        LinkInputs::Mesh(r) => {
            let at = ifaces
                .iter()
                .position(|i| i.stage == Stage::Mesh)
                .ok_or_else(|| missing_stage(Stage::Mesh))?;
            let vi = VertexInputState::default();
            let fragment = stages.get(at + 1).copied();
            let gs = render_state(r, ifaces[at], fragment, &vi, None, p)?;
            fragment_notes = conversion_notes(r, fragment, p);
            (vi, Some(gs))
        }
        LinkInputs::Standalone | LinkInputs::Compute => (VertexInputState::default(), None),
    };
    if let Some(gs) = &graphics {
        fragment_notes.extend(graphics::coverage_notes(gs));
        fragment_notes.sort_unstable();
        fragment_notes.dedup();
    }
    // Totality: every relocation of every stage resolves. A miss is a link bug.
    for a in stages {
        if let Some((sym, _)) = a
            .module
            .relocs
            .iter()
            .find(|(s, _)| table.resolve(s).is_none())
        {
            return Err(Error::Internal(InternalError::new(
                InternalKind::Invariant,
                format!("link table misses {sym:?}"),
            )));
        }
    }
    Ok(Linked {
        table,
        layout,
        vertex_input,
        vertex_notes,
        fragment_notes,
        interface,
        graphics,
        specialization,
        control: control.map(|(plan, offset)| plan.control(offset)),
        band,
        launcher,
    })
}

/// The graphics state of a render or mesh render pipeline whose geometry stage (its vertex or
/// mesh stage) is `geometry`, with its fragment stage's.
fn render_state(
    r: &RenderLinkInputs,
    geometry: &StageInterface,
    fragment: Option<&FunctionArtifact>,
    vi: &VertexInputState,
    ts: Option<crate::pipeline::graphics::TessellationState>,
    p: &DeviceProfile,
) -> Result<GraphicsState, Error> {
    let fs = fragment.map(|f| &f.interface);
    let mut gs = graphics::graphics_state(r, (geometry, fs), vi, ts, p)?;
    // The color writes the fragment rounds against this pipeline's attachments, once the
    // descriptor's checks of its outputs passed.
    crate::pipeline::color_writes::check(fragment, r, p)?;
    gs.color_outputs = color_outputs(fs)?;
    gs.interpolates_at_sample =
        fragment.is_some_and(|f| graphics::interpolates_at_sample(&f.module.words));
    Ok(gs)
}

/// The notes of the device's conversions of fragment stage `fragment`'s float outputs under the
/// color attachments of render or mesh render pipeline `r` (`color_writes::conversion_notes`),
/// sorted: the pipeline's, outside the module pipelines of other formats of the same words
/// share.
fn conversion_notes(
    r: &RenderLinkInputs,
    fragment: Option<&FunctionArtifact>,
    p: &DeviceProfile,
) -> Vec<PrecisionNote> {
    let modes = (
        r.alpha_to_coverage,
        r.alpha_to_one,
        r.texture_write_rounding_mode,
    );
    crate::pipeline::color_writes::conversion_notes(fragment, &r.color_attachments, modes, p)
}

/// The color attachments fragment stage `fs` writes (`GraphicsState::color_outputs`), bit `n`
/// for attachment `n`: those a first (index 0) color output of its function names. An index past
/// the mask is no output link admits (`maxFragmentOutputAttachments` and Metal's eight colors are
/// below it).
fn color_outputs(fs: Option<&StageInterface>) -> Result<u32, Error> {
    let mut outputs = fs
        .into_iter()
        .flat_map(|f| &f.io.outputs)
        .filter_map(|o| match o.role {
            crate::pipeline::stage_io::IoRole::Color {
                attachment,
                index: 0,
            } => Some(attachment),
            _ => None,
        });
    outputs.try_fold(0u32, |mask, color| {
        1u32.checked_shl(color)
            .map(|bit| mask | bit)
            .ok_or_else(|| {
                Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    "a color output past the 32 attachments a mask holds",
                ))
            })
    })
}

fn missing_stage(stage: Stage) -> Error {
    Error::InvalidDescriptor(DescriptorError::MissingStage { stage })
}

fn mismatch(expected: Stage, found: Stage) -> Error {
    Error::InvalidDescriptor(DescriptorError::StageMismatch { expected, found })
}

/// The stages match the pipeline kind: one kernel; a vertex stage and a fragment stage exactly
/// when rasterization is enabled; an optional object stage, a mesh stage, and a fragment stage
/// exactly when rasterization is enabled; or any one stage alone. A rasterizing render
/// pipeline's vertex stage writes its position (`DescriptorError::RasterizedVoidVertex`).
fn check_stages(ifaces: &[&StageInterface], inputs: &LinkInputs) -> Result<(), Error> {
    let stages: Vec<Stage> = ifaces.iter().map(|i| i.stage).collect();
    match inputs {
        LinkInputs::Standalone => match stages.as_slice() {
            [_] => Ok(()),
            [] => Err(missing_stage(Stage::Kernel)),
            [first, rest @ ..] => Err(mismatch(*first, rest[0])),
        },
        LinkInputs::Compute => match stages.as_slice() {
            [Stage::Kernel] => Ok(()),
            [] => Err(missing_stage(Stage::Kernel)),
            [Stage::Kernel, extra, ..] => Err(mismatch(Stage::Kernel, *extra)),
            [other, ..] => Err(mismatch(Stage::Kernel, *other)),
        },
        // Metal asserts on a mesh pipeline without its mesh function, or without a fragment
        // function where it rasterizes.
        LinkInputs::Mesh(r) => {
            let geometry = match stages.first() {
                Some(Stage::Object) => &stages[1..],
                _ => &stages[..],
            };
            let expected: &[Stage] = if r.rasterization_enabled {
                &[Stage::Mesh, Stage::Fragment]
            } else {
                &[Stage::Mesh]
            };
            for (i, want) in expected.iter().enumerate() {
                match geometry.get(i) {
                    Some(s) if s == want => {}
                    Some(s) => return Err(mismatch(*want, *s)),
                    None => return Err(missing_stage(*want)),
                }
            }
            match geometry.get(expected.len()) {
                Some(extra) => Err(mismatch(*expected.last().unwrap_or(&Stage::Mesh), *extra)),
                None => Ok(()),
            }
        }
        LinkInputs::Render(r) => {
            let expected: &[Stage] = if r.rasterization_enabled {
                &[Stage::Vertex, Stage::Fragment]
            } else {
                &[Stage::Vertex]
            };
            for (i, want) in expected.iter().enumerate() {
                match stages.get(i) {
                    Some(s) if s == want => {}
                    Some(s) => return Err(mismatch(*want, *s)),
                    // A render pipeline with rasterization on may omit the fragment function.
                    None if *want == Stage::Fragment => {}
                    None => return Err(missing_stage(*want)),
                }
            }
            if let Some(extra) = stages.get(expected.len()) {
                return Err(mismatch(*expected.last().unwrap_or(&Stage::Vertex), *extra));
            }
            // Metal refuses a rasterizing pipeline whose vertex function returns `void`, the one
            // vertex function without a position, which the compile read from its entry. Under
            // OpenGL mode Metal makes it, and the compile links it with rasterization disabled
            // (`private_state::unrasterized_void_vertex`).
            let positioned = |iface: &StageInterface| {
                (iface.io.builtins.iter()).any(|b| matches!(b, StageBuiltin::Position { .. }))
            };
            match ifaces.first() {
                Some(vertex) if r.rasterization_enabled && !positioned(vertex) => Err(
                    Error::InvalidDescriptor(DescriptorError::RasterizedVoidVertex),
                ),
                _ => Ok(()),
            }
        }
    }
}

/// What feeds the binding of `slot`.
fn binding_source(slot: ResourceSlot) -> BindingSource {
    let metal = |class| SlotRef {
        stage: slot.stage,
        class,
        index: slot.index,
    };
    match slot.kind {
        ResourceKind::Buffer => BindingSource::Buffer(metal(SlotClass::Buffer)),
        ResourceKind::Heap(_) => BindingSource::IdentityArray,
        ResourceKind::Synthetic(binding) => BindingSource::Synthetic {
            stage: slot.stage,
            binding,
        },
        ResourceKind::AccelerationStructure(level) => BindingSource::AccelerationStructure {
            slot: metal(SlotClass::Buffer),
            level,
        },
        ResourceKind::TileAttachment(color) => BindingSource::TileAttachment(color),
        ResourceKind::InputAttachment(color) => BindingSource::InputAttachment(color),
    }
}

/// Set each binding's `variables` (`DescriptorBinding::variables`): the most variables one of
/// `stages`' entry points uses at it. A module's variables are its `Binding` relocations' targets
/// (the decoration's word two before the relocated literal), which `table` resolves to their
/// bindings; those its entry point uses are those its `OpEntryPoint` lists, where a module lists
/// every global variable its entry point's call tree references: from SPIR-V 1.4 on ("the
/// interface's storage classes are all storage classes used in declaring all global variables
/// referenced by the entry point's call tree"). The serializer writes 1.5 (`SPIRV_VERSION`); a
/// module of an earlier version, whose interface lists its inputs and outputs alone, counts each
/// variable it declares.
fn count_variables(layout: &mut PipelineLayout, stages: &[&FunctionArtifact], table: &LinkTable) {
    for a in stages {
        let used = used_variables(&a.module.words, &a.module.relocs, table);
        for set in &mut layout.sets {
            for b in &mut set.bindings {
                if let Some(&n) = used.get(&(set.set, b.binding)) {
                    b.variables = b.variables.max(n);
                }
            }
        }
    }
}

/// The variables the entry point of module `words` uses at each `(set, binding)`, its `Binding`
/// relocations `relocs` resolved through `table` ([`count_variables`]): every variable a module
/// before SPIR-V 1.4 declares there.
fn used_variables(
    words: &[u32],
    relocs: &[(Symbol, u32)],
    table: &LinkTable,
) -> BTreeMap<(u32, u32), u32> {
    let listed = words.get(1).is_some_and(|&version| version >= 0x0001_0400);
    let interface = entry_interface(words);
    let mut used = BTreeMap::new();
    for (sym, at) in relocs {
        let Symbol::Binding(slot) = sym else {
            continue;
        };
        let id = (*at as usize).checked_sub(2).and_then(|i| words.get(i));
        if let (Some(&binding), Some(id)) = (table.bindings.get(slot), id) {
            if !listed || interface.contains(id) {
                *used.entry(binding).or_default() += 1;
            }
        }
    }
    used
}

/// The interface of the first `OpEntryPoint` of module `words`: the ids after its execution model,
/// its function and its name (a string of words, the last holding its NUL byte).
fn entry_interface(words: &[u32]) -> BTreeSet<u32> {
    let entry_point = crate::spv::Op::EntryPoint as u32;
    let mut at = 5;
    while let Some(&word) = words.get(at) {
        let len = (word >> 16) as usize;
        let Some(inst) = words.get(at..at + len).filter(|_| len > 0) else {
            break;
        };
        if word & 0xFFFF == entry_point {
            let name = inst
                .iter()
                .skip(3)
                .position(|w| w.to_le_bytes().contains(&0));
            return name
                .map(|end| inst[3 + end + 1..].iter().copied().collect())
                .unwrap_or_default();
        }
        at += len;
    }
    BTreeSet::new()
}

/// The stages declaring one heap class, and its descriptor type.
struct HeapDecl {
    ty: vk::DescriptorType,
    stages: vk::ShaderStageFlags,
    slots: Vec<ResourceSlot>,
}

/// Number every binding symbol densely in set 0, every heap array in set 1, the second-plane
/// array in set 2 and each input attachment in set 3, build the layout, and check the
/// pipeline-wide limits.
fn layout(
    ifaces: &[&StageInterface],
    table: &mut LinkTable,
    p: &DeviceProfile,
) -> Result<PipelineLayout, Error> {
    let mut decls: BTreeMap<ResourceSlot, (StageDescriptor, vk::ShaderStageFlags)> =
        BTreeMap::new();
    let mut heap: BTreeMap<HandleClass, HeapDecl> = BTreeMap::new();
    let mut inputs: BTreeMap<u32, ResourceSlot> = BTreeMap::new();
    for i in ifaces {
        for d in &i.descriptors {
            if d.slot.stage != i.stage {
                return Err(Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    format!("{:?} declares a binding of {:?}", i.stage, d.slot.stage),
                )));
            }
            if d.ty == vk::DescriptorType::COMBINED_IMAGE_SAMPLER {
                return Err(Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    format!("binding {:?} declared as {:?}", d.slot, d.ty),
                )));
            }
            if let ResourceKind::Heap(class) = d.slot.kind {
                // A heap array's count is link's (the contract states 0).
                if d.count != 0 {
                    return Err(Error::Internal(InternalError::new(
                        InternalKind::Invariant,
                        format!("heap binding {:?} with count {}", d.slot, d.count),
                    )));
                }
                let e = heap.entry(class).or_insert(HeapDecl {
                    ty: d.ty,
                    stages: vk::ShaderStageFlags::empty(),
                    slots: Vec::new(),
                });
                if e.ty != d.ty || e.slots.contains(&d.slot) {
                    return Err(Error::Internal(InternalError::new(
                        InternalKind::Invariant,
                        format!("heap binding {:?} declared twice or as {:?}", d.slot, d.ty),
                    )));
                }
                e.stages |= i.vk_stage().flags();
                e.slots.push(d.slot);
                continue;
            }
            if let ResourceKind::InputAttachment(color) = d.slot.kind {
                let one = d.ty == vk::DescriptorType::INPUT_ATTACHMENT && d.count == 1;
                if !one || i.stage != Stage::Fragment || inputs.insert(color, d.slot).is_some() {
                    return Err(Error::Internal(InternalError::new(
                        InternalKind::Invariant,
                        format!(
                            "input attachment {:?} declared twice or as {:?}",
                            d.slot, d.ty
                        ),
                    )));
                }
                continue;
            }
            let stage = i.vk_stage().flags();
            match decls.get_mut(&d.slot) {
                Some(_) => {
                    return Err(Error::Internal(InternalError::new(
                        InternalKind::Invariant,
                        format!("binding {:?} declared twice", d.slot),
                    )))
                }
                None => {
                    decls.insert(d.slot, (*d, stage));
                }
            }
        }
    }
    let mut bindings = Vec::with_capacity(decls.len());
    for (n, (slot, (d, stages))) in decls.into_iter().enumerate() {
        let binding = u32::try_from(n)
            .map_err(|_| Error::from(crate::spirv::error::BuildError::IdSpaceExhausted))?;
        // A kernel's constant-space argument bound as a uniform buffer
        // (`DeviceProfile::binds_constant_buffers`) takes the uniform binding of its place, the
        // storage binding's plus `KERNEL_BUFFER_BINDINGS`, as the device's set 0 lays them out.
        let uniform = d.ty == vk::DescriptorType::UNIFORM_BUFFER
            && slot.kind == ResourceKind::Buffer
            && slot.stage == Stage::Kernel
            && p.binds_constant_buffers();
        let binding = match uniform {
            true => binding + crate::device::KERNEL_BUFFER_BINDINGS,
            false => binding,
        };
        table.bindings.insert(slot, (0, binding));
        bindings.push(DescriptorBinding {
            binding,
            ty: d.ty,
            count: d.count,
            stages,
            source: binding_source(slot),
            flags: vk::DescriptorBindingFlags::empty(),
            variables: 0,
        });
    }
    check_set_limits(&bindings, p)?;
    let planes_set = second_plane_set(&heap, table, p)?;
    let heap_set = match heap.is_empty() {
        true => None,
        false => Some(identity_set(&heap, table)?),
    };
    if planes_set.is_some() && heap_set.is_none() {
        return Err(Error::Internal(InternalError::new(
            InternalKind::Invariant,
            "a second-plane array without set 1's arrays".to_owned(),
        )));
    }
    let input_set = input_attachment_set(&inputs, table);
    let limits = &p.fields().limits;
    // One set, two with the heap, three with the second planes, four with the input attachments
    // (sets 1 and 2 then held empty where no stage reads a heap array or a second plane):
    // `maxBoundDescriptorSets` is at least 4 on every Vulkan device; checked anyway.
    let sets = match input_set.is_some() {
        true => INPUT_ATTACHMENT_SET + 1,
        false => 1 + u32::from(heap_set.is_some()) + u32::from(planes_set.is_some()),
    };
    if sets > limits.max_bound_descriptor_sets {
        return Err(limit_error(
            VkLimit::MaxBoundDescriptorSets,
            u64::from(sets),
            u64::from(limits.max_bound_descriptor_sets),
        ));
    }
    let mut push_constants = Vec::new();
    for i in ifaces {
        if let Some((offset, size)) = i.push.push_range {
            let end = u64::from(offset) + u64::from(size);
            if size == 0 || end > u64::from(limits.max_push_constants_size) {
                return Err(Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    format!(
                        "{:?} push range [{offset}, {end}) outside the device's push-constant range",
                        i.stage
                    ),
                )));
            }
            push_constants.push(PushConstantRange {
                stages: i.vk_stage().flags(),
                offset,
                size,
            });
        }
    }
    let mut sets = vec![DescriptorSetLayout {
        set: 0,
        bindings,
        flags: vk::DescriptorSetLayoutCreateFlags::empty(),
    }];
    sets.extend(heap_set);
    sets.extend(planes_set);
    // An ordered blend can read set 3 without a sampled texture in set 1.
    if input_set.is_some() {
        while sets.len() < INPUT_ATTACHMENT_SET as usize {
            sets.push(DescriptorSetLayout {
                set: sets.len() as u32,
                bindings: Vec::new(),
                flags: vk::DescriptorSetLayoutCreateFlags::empty(),
            });
        }
    }
    sets.extend(input_set);
    Ok(PipelineLayout {
        sets,
        push_constants,
    })
}

/// Each texture array of the identity domains' set 1, the sampled-image array (binding 0), the
/// storage-image array (binding 1), the uniform texel-buffer array (binding 5) and the storage
/// texel-buffer array (binding 6): one element per index a texture's resource ID may hold, the
/// same index in each (`docs/RESOURCE-ID.md`). A power of two, so an argument buffer's texture
/// index masked below it (`lower::access::handle`) is an element of each.
pub(crate) const IDENTITY_TEXTURES: u32 = 65_536;
const _: () = assert!(IDENTITY_TEXTURES.is_power_of_two());

/// The sampled images of a layout with the second-plane array, sets 1 and 2
/// ([`DeviceProfile::second_planes`](crate::device::DeviceProfile::second_planes)): the
/// sampled-image array's textures and second elements, the uniform texel buffers, which count as
/// sampled images, and the second planes, [`IDENTITY_TEXTURES`] each, and 256 elements more, which
/// a consumer's second-plane array may hold past the textures' for elements of its own.
pub(crate) const SECOND_PLANE_SAMPLED_IMAGES: u32 = 4 * IDENTITY_TEXTURES + 256;

/// Set 1's storage images: the storage-image array's textures and the level elements past them, and
/// the storage texel buffers, which count as storage images, [`IDENTITY_TEXTURES`] each.
pub(crate) const IDENTITY_STORAGE_IMAGES: u32 = 3 * IDENTITY_TEXTURES;

/// Set 1's sampler descriptors: each of the three sampler arrays' indices
/// ([`IDENTITY_SAMPLERS`]) and the variants past them, as many.
pub(crate) const IDENTITY_SAMPLER_DESCRIPTORS: u32 = 3 * 2 * IDENTITY_SAMPLERS;

/// The set of the second-plane array, its binding 0, where the device holds it
/// ([`DeviceProfile::second_planes`](crate::device::DeviceProfile::second_planes)): element `i`
/// the sampled view of the second plane of the texture at index `i` whose format Metal holds in
/// two planes, a null descriptor elsewhere. Only a layout whose stages read a second plane
/// (`HandleClass::SecondPlane`) has it, after set 1; every other layout ends at set 1.
pub const SECOND_PLANE_SET: u32 = 2;

/// The set of a fragment function's input attachments, where its render pipeline is made against
/// a render pass object that takes its colour attachments as input attachments too
/// (`VariantKey::input_attachments`): binding `c` colour `c`'s input attachment, of input
/// attachment index `c`, below [`IN_PLACE_COLORS`]. Only a layout whose fragment function reads
/// one has it, after sets 1 and 2, which such a layout holds empty where its stages read no heap
/// array or second plane.
pub const INPUT_ATTACHMENT_SET: u32 = 3;

/// The colour attachments a render pass object takes as input attachments of their own index
/// (`VariantKey::input_attachments`): colours 0 to 3. Four is Vulkan's least
/// `maxPerStageDescriptorInputAttachments` and `maxDescriptorSetInputAttachments`, so every device
/// holds them and no limit decides it; a colour past them is read as without the input.
pub const IN_PLACE_COLORS: u32 = 4;

/// Bit 31 of a word a consumer pushes for an in-place read (`StageInterface::in_place_colors`,
/// `StageInterface::in_place_textures`): set, the read takes the input attachment of its colour
/// (`docs/RESOURCE-ID.md`, "In-place reads"); clear, the element the word names, as without it.
pub const IN_PLACE: u32 = 1 << 31;

/// Where an in-place texture slot's word holds the colour whose input attachment it reads: bits 24
/// to 26, below [`IN_PLACE`]. Bits 0 to 23 still hold the slot's element's index, which its size,
/// level and sample-count queries read (`docs/RESOURCE-ID.md`).
pub const IN_PLACE_COLOR_SHIFT: u32 = 24;

/// The low word of an in-place texture slot's resource ID, which a consumer pushes for a slot of
/// `StageInterface::in_place_textures` whose texture reads colour `color`'s input attachment in
/// place: [`IN_PLACE`], `color` at [`IN_PLACE_COLOR_SHIFT`], and the texture's own `index` below
/// them, which the slot's queries read (`docs/RESOURCE-ID.md`, "In-place reads"). A guest's
/// resource ID never holds it.
pub const fn in_place_word(index: u32, color: u32) -> u32 {
    IN_PLACE | color << IN_PLACE_COLOR_SHIFT | index
}

/// Set 3, the input attachments ([`INPUT_ATTACHMENT_SET`]), where the fragment stage reads one
/// (`ResourceKind::InputAttachment`): binding `c` colour `c`'s input attachment, one descriptor of
/// the fragment stage, partially bound, since a consumer writes only those its render pass takes.
fn input_attachment_set(
    inputs: &BTreeMap<u32, ResourceSlot>,
    table: &mut LinkTable,
) -> Option<DescriptorSetLayout> {
    if inputs.is_empty() {
        return None;
    }
    let bindings = (inputs.iter())
        .map(|(&color, slot)| {
            table.bindings.insert(*slot, (INPUT_ATTACHMENT_SET, color));
            DescriptorBinding {
                binding: color,
                ty: vk::DescriptorType::INPUT_ATTACHMENT,
                count: 1,
                stages: vk::ShaderStageFlags::FRAGMENT,
                source: BindingSource::InputAttachment(color),
                flags: vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                variables: 0,
            }
        })
        .collect();
    Some(DescriptorSetLayout {
        set: INPUT_ATTACHMENT_SET,
        bindings,
        flags: vk::DescriptorSetLayoutCreateFlags::empty(),
    })
}

/// Each sampler array of the identity domains' set 1: bindings 2, 3 and 4, one element per index a
/// sampler's resource ID may hold (`docs/RESOURCE-ID.md`). An argument buffer's sampler index not
/// below it reads element 0 (`lower::access::handle`).
pub(crate) const IDENTITY_SAMPLERS: u32 = 4_000;

/// Set 1 under the identity domains: the same layout for every pipeline, so the consumer binds one
/// set for every command. Binding 0 is the sampled-image array and binding 1 the storage-image
/// array, each element the texture whose resource ID holds its index; bindings 5 and 6 are the
/// uniform and storage texel-buffer arrays, each element the texture buffer whose resource ID
/// holds its index. Every heap class the pipeline's stages declare is a variable of its descriptor
/// type's binding, as the variables of one set and binding may be (Vulkan's "DescriptorSet and
/// Binding Assignment"). Bindings 2, 3 and 4 are the sampler arrays of the three uses, each element
/// the device's sampler of that use made of the sampler whose resource ID holds its index: plain
/// (2), with depth comparison (3), and for an integer texture (4), every filter nearest. Every
/// stage sees every array, partially bound, updated after binding and while unused elements are
/// pending: the floor's features. A second-plane class is set 2's ([`second_plane_set`]).
fn identity_set(
    heap: &BTreeMap<HandleClass, HeapDecl>,
    table: &mut LinkTable,
) -> Result<DescriptorSetLayout, Error> {
    for (class, h) in heap {
        let binding = match (h.ty, class) {
            (_, HandleClass::SecondPlane(_)) => continue,
            (vk::DescriptorType::SAMPLED_IMAGE, HandleClass::Image(_)) => 0,
            (vk::DescriptorType::STORAGE_IMAGE, _) => 1,
            (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, _) => 5,
            (vk::DescriptorType::STORAGE_TEXEL_BUFFER, _) => 6,
            (
                vk::DescriptorType::SAMPLER,
                HandleClass::Sampler {
                    compare: false,
                    integer: false,
                },
            ) => 2,
            (
                vk::DescriptorType::SAMPLER,
                HandleClass::Sampler {
                    compare: true,
                    integer: false,
                },
            ) => 3,
            (
                vk::DescriptorType::SAMPLER,
                HandleClass::Sampler {
                    compare: false,
                    integer: true,
                },
            ) => 4,
            _ => return Err(Unsupported::identity(IdentityCause::HeapResource).into()),
        };
        for slot in &h.slots {
            table.bindings.insert(*slot, (1, binding));
        }
    }
    let flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND
        | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
    let array = |binding, ty, count| DescriptorBinding {
        binding,
        ty,
        count,
        stages: vk::ShaderStageFlags::ALL,
        source: BindingSource::IdentityArray,
        flags,
        variables: 0,
    };
    Ok(DescriptorSetLayout {
        set: 1,
        bindings: vec![
            array(0, vk::DescriptorType::SAMPLED_IMAGE, IDENTITY_TEXTURES),
            array(1, vk::DescriptorType::STORAGE_IMAGE, IDENTITY_TEXTURES),
            array(2, vk::DescriptorType::SAMPLER, IDENTITY_SAMPLERS),
            array(3, vk::DescriptorType::SAMPLER, IDENTITY_SAMPLERS),
            array(4, vk::DescriptorType::SAMPLER, IDENTITY_SAMPLERS),
            array(
                5,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                IDENTITY_TEXTURES,
            ),
            array(
                6,
                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                IDENTITY_TEXTURES,
            ),
        ],
        flags: vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
    })
}

/// Set 2, the second-plane array ([`SECOND_PLANE_SET`]), where a stage declares a second-plane
/// class: binding 0 one element per index a texture's resource ID may hold, element `i` the
/// second plane of the texture at index `i`, and every second-plane class a stage declares a
/// variable of it, every stage seeing it, partially bound, updated after binding and while unused
/// elements are pending, as set 1's arrays are. None where no stage declares one. A device whose
/// limits do not hold the array beside set 1's
/// ([`DeviceProfile::second_planes`](crate::device::DeviceProfile::second_planes)) is refused it,
/// naming the first limit it misses; the format mapping makes it no texture such a stage reads.
fn second_plane_set(
    heap: &BTreeMap<HandleClass, HeapDecl>,
    table: &mut LinkTable,
    p: &DeviceProfile,
) -> Result<Option<DescriptorSetLayout>, Error> {
    let mut declared = false;
    for (class, h) in heap {
        if !matches!(class, HandleClass::SecondPlane(_)) {
            continue;
        }
        if h.ty != vk::DescriptorType::SAMPLED_IMAGE {
            return Err(Unsupported::identity(IdentityCause::HeapResource).into());
        }
        for slot in &h.slots {
            table.bindings.insert(*slot, (SECOND_PLANE_SET, 0));
        }
        declared = true;
    }
    if !declared {
        return Ok(None);
    }
    if let Some(missed) = p.second_plane_limit() {
        return Err(Unsupported::needs(Feature::DescriptorCount, missed).into());
    }
    Ok(Some(DescriptorSetLayout {
        set: SECOND_PLANE_SET,
        bindings: vec![DescriptorBinding {
            binding: 0,
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            count: IDENTITY_TEXTURES,
            stages: vk::ShaderStageFlags::ALL,
            source: BindingSource::IdentityArray,
            flags: vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
            variables: 0,
        }],
        flags: vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
    }))
}

/// The features a set-1 array of descriptor type `ty` needs in its layout that `p` lacks (the
/// module docs), in the order they are refused: `runtimeDescriptorArray`,
/// `descriptorBindingPartiallyBound`, then the type's update-after-bind feature. `None` for a type
/// no heap array has.
fn heap_layout_lacks(p: &DeviceProfile, ty: vk::DescriptorType) -> Option<Vec<VkFeature>> {
    let d = &p.fields().descriptors;
    let typed = match ty {
        vk::DescriptorType::SAMPLER | vk::DescriptorType::SAMPLED_IMAGE => (
            d.update_after_bind_sampled_image,
            VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
        ),
        vk::DescriptorType::STORAGE_IMAGE => (
            d.update_after_bind_storage_image,
            VkFeature::DescriptorBindingStorageImageUpdateAfterBind,
        ),
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER => (
            d.update_after_bind_uniform_texel_buffer,
            VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind,
        ),
        vk::DescriptorType::STORAGE_TEXEL_BUFFER => (
            d.update_after_bind_storage_texel_buffer,
            VkFeature::DescriptorBindingStorageTexelBufferUpdateAfterBind,
        ),
        _ => return None,
    };
    let needs = [
        (
            d.runtime_descriptor_array,
            VkFeature::RuntimeDescriptorArray,
        ),
        (
            d.partially_bound,
            VkFeature::DescriptorBindingPartiallyBound,
        ),
        typed,
    ];
    Some(
        needs
            .into_iter()
            .filter(|(has, _)| !has)
            .map(|(_, f)| f)
            .collect(),
    )
}

/// The most elements a set-1 sampler array has on `p`. Element 0 holds the neutral sampler, so
/// the array holds at most one sampler state fewer.
///
/// It is the heap capacity (the module docs) of a pipeline whose heap is one sampler array and
/// whose set 0 counts no sampler, which no pipeline's exceeds: the least of
/// `IDENTITY_TEXTURES` (65536), `maxDescriptorSetUpdateAfterBindSamplers`
/// and `maxPerStageDescriptorUpdateAfterBindSamplers`, by the same limits and arithmetic link
/// sizes every heap array with. A pipeline whose heap has more arrays of a kind, or whose set 0
/// counts descriptors of a kind its heap has, has fewer elements. 0 where `p` lacks a feature a
/// function reading a set-1 sampler array needs, so no pipeline has one: the layout's
/// (`runtimeDescriptorArray`, `descriptorBindingPartiallyBound`,
/// `descriptorBindingSampledImageUpdateAfterBind`) or the module's, which indexes the array by an
/// element it loads (`shaderSampledImageArrayNonUniformIndexing`).
pub fn heap_sampler_capacity(p: &DeviceProfile) -> u32 {
    let readable = heap_layout_lacks(p, vk::DescriptorType::SAMPLER)
        .is_some_and(|lacks| lacks.is_empty())
        && p.fields().descriptors.non_uniform_sampled_image;
    if !readable {
        return 0;
    }
    let capacity = heap_limits(&p.fields().limits, SAMPLERS)
        .into_iter()
        .map(|(_, available)| room(available, 0, 1))
        .fold(u64::from(IDENTITY_TEXTURES), u64::min);
    // At most `IDENTITY_TEXTURES`, a `u32`.
    capacity as u32
}

/// Whether set 1's heap arrays are `UPDATE_UNUSED_WHILE_PENDING` on `p`: where the profile has
/// `descriptorBindingUpdateUnusedWhilePending`, so a consumer keeping one heap set for every
/// command buffer can write an element no pending command buffer reads. A function that declares
/// a heap array requires the feature there.
pub fn heap_unused_while_pending(p: &DeviceProfile) -> bool {
    p.fields().descriptors.update_unused_while_pending
}

/// The update-after-bind limits on `l` of heap arrays of kind `k`: the
/// set's (`maxDescriptorSetUpdateAfterBind*`), then a stage's
/// (`maxPerStageDescriptorUpdateAfterBind*`), each with its value.
fn heap_limits(l: &crate::device::profile::Limits, k: usize) -> [(VkLimit, u32); 2] {
    match k {
        SAMPLERS => [
            (
                VkLimit::MaxDescriptorSetUpdateAfterBindSamplers,
                l.max_descriptor_set_update_after_bind_samplers,
            ),
            (
                VkLimit::MaxPerStageDescriptorUpdateAfterBindSamplers,
                l.max_per_stage_descriptor_update_after_bind_samplers,
            ),
        ],
        SAMPLED => [
            (
                VkLimit::MaxDescriptorSetUpdateAfterBindSampledImages,
                l.max_descriptor_set_update_after_bind_sampled_images,
            ),
            (
                VkLimit::MaxPerStageDescriptorUpdateAfterBindSampledImages,
                l.max_per_stage_descriptor_update_after_bind_sampled_images,
            ),
        ],
        _ => [
            (
                VkLimit::MaxDescriptorSetUpdateAfterBindStorageImages,
                l.max_descriptor_set_update_after_bind_storage_images,
            ),
            (
                VkLimit::MaxPerStageDescriptorUpdateAfterBindStorageImages,
                l.max_per_stage_descriptor_update_after_bind_storage_images,
            ),
        ],
    }
}

/// The most elements each of `arrays` heap arrays can have under a limit of `available` that
/// already counts `used` descriptors: `limit` holds `used + arrays · room`.
fn room(available: u32, used: u64, arrays: u64) -> u64 {
    u64::from(available).saturating_sub(used) / arrays
}

fn limit_error(limit: VkLimit, required: u64, available: u64) -> Error {
    Unsupported::needs(
        Feature::DescriptorCount,
        Capability::Limit {
            limit,
            required,
            available,
        },
    )
    .into()
}

const SAMPLERS: usize = 0;
const UNIFORM: usize = 1;
const STORAGE: usize = 2;
const SAMPLED: usize = 3;
const IMAGES: usize = 4;

/// The descriptors of `bindings` per kind (samplers, uniform buffers, storage buffers, sampled
/// images, storage images), counted as Vulkan counts them: combined image
/// samplers count as samplers and sampled images, uniform texel buffers as sampled images,
/// storage texel buffers as storage images.
fn kind_counts<'a>(
    bindings: impl Iterator<Item = &'a DescriptorBinding>,
) -> Result<[u64; 5], Error> {
    let mut n = [0u64; 5];
    for b in bindings {
        let c = u64::from(b.count);
        let kinds: &[usize] = match b.ty {
            vk::DescriptorType::SAMPLER => &[SAMPLERS],
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => &[SAMPLERS, SAMPLED],
            vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                &[SAMPLED]
            }
            vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                &[IMAGES]
            }
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => {
                &[UNIFORM]
            }
            vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                &[STORAGE]
            }
            // Counted by their own limits ([`check_set_limits`]), none of these.
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => &[],
            other => {
                return Err(Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    format!("descriptor type {other:?} outside the link contract"),
                )))
            }
        };
        for k in kinds {
            n[*k] = n[*k].saturating_add(c);
        }
    }
    Ok(n)
}

/// The `maxDescriptorSet*` sums of one set ([`kind_counts`], and the acceleration structures).
fn check_set_limits(bindings: &[DescriptorBinding], p: &DeviceProfile) -> Result<(), Error> {
    let l = &p.fields().limits;
    let n = kind_counts(bindings.iter())?;
    let accel: u64 = bindings
        .iter()
        .filter(|b| b.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        .map(|b| u64::from(b.count))
        .sum();
    let checks = [
        (
            VkLimit::MaxDescriptorSetAccelerationStructures,
            accel,
            l.max_descriptor_set_acceleration_structures,
        ),
        (
            VkLimit::MaxDescriptorSetSamplers,
            n[SAMPLERS],
            l.max_descriptor_set_samplers,
        ),
        (
            VkLimit::MaxDescriptorSetUniformBuffers,
            n[UNIFORM],
            l.max_descriptor_set_uniform_buffers,
        ),
        (
            VkLimit::MaxDescriptorSetStorageBuffers,
            n[STORAGE],
            l.max_descriptor_set_storage_buffers,
        ),
        (
            VkLimit::MaxDescriptorSetSampledImages,
            n[SAMPLED],
            l.max_descriptor_set_sampled_images,
        ),
        (
            VkLimit::MaxDescriptorSetStorageImages,
            n[IMAGES],
            l.max_descriptor_set_storage_images,
        ),
    ];
    match checks
        .into_iter()
        .find(|(_, need, max)| *need > u64::from(*max))
    {
        Some((limit, need, max)) => Err(limit_error(limit, need, u64::from(max))),
        None => Ok(()),
    }
}

/// Number every specialization key densely over the pipeline and give each stage its layout.
/// Two stages declaring one key must agree on its size and default; stages that disagree were
/// compiled for another pipeline or profile (`SpecializationConflict`).
fn specialize(
    ifaces: &[&StageInterface],
    table: &mut LinkTable,
) -> Result<Vec<(Stage, SpecializationLayout)>, Error> {
    let mut keys = BTreeMap::new();
    for i in ifaces {
        for s in &i.spec {
            if let Some(prev) = keys.insert(s.key, (s.size, s.default)) {
                if prev != (s.size, s.default) {
                    return Err(Error::InvalidDescriptor(
                        DescriptorError::SpecializationConflict { key: s.key },
                    ));
                }
            }
        }
    }
    for (n, key) in keys.keys().enumerate() {
        let id = u32::try_from(n)
            .map_err(|_| Error::from(crate::spirv::error::BuildError::IdSpaceExhausted))?;
        table.spec.insert(*key, id);
    }
    let mut out = Vec::with_capacity(ifaces.len());
    for i in ifaces {
        let mut constants = Vec::with_capacity(i.spec.len());
        for s in &i.spec {
            let id = table.spec.get(&s.key).copied().unwrap_or_default();
            constants.push(SpecConstant {
                id,
                key: s.key,
                size: s.size,
                default: s.default,
            });
        }
        constants.sort_by_key(|c| c.id);
        out.push((i.stage, SpecializationLayout { constants }));
    }
    Ok(out)
}

/// The union of the stages' interfaces.
fn pipeline_interface(ifaces: &[&StageInterface]) -> PipelineInterface {
    let mut out = PipelineInterface::default();
    let mut seen = BTreeSet::new();
    for i in ifaces {
        for (slot, s) in &i.slots {
            out.slots.insert(*slot, *s);
        }
        for t in &i.threadgroup {
            if seen.insert((t.stage, t.index)) {
                out.threadgroup.push(*t);
            }
        }
        out.reaches_command_buffers |= i.reaches_command_buffers;
        out.command_writes = out.command_writes.union(i.command_writes);
        if i.writes_textures {
            out.texture_writing_stages.push(i.stage);
        }
        out.reads_unbound_resources |= i.reads_unbound_resources;
        out.writes_unbound_resources |= i.writes_unbound_resources;
        out.unbound_storage_textures |= i.unbound_storage_textures;
        out.reaches_unbound_handles |= i.reaches_unbound_handles;
        out.writes_memory |= i.writes_memory;
        out.numbered_samplers
            .push((i.stage, i.numbered_samplers.clone()));
        out.push.push(i.push.clone());
        out.stage_in.extend(i.io.stage_in.iter().map(|s| s.fetch));
        out.handle_float_images |= i.handle_float_images;
        out.handle_float_writes |= i.handle_float_writes;
        out.handle_image_writes |= i.handle_image_writes;
    }
    out
}
