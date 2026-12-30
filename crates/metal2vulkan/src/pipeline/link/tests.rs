//! Link tests: the link contract read from typed modules, numbering and the layout, pipeline-wide
//! limits (the sweep over every committed profile), stage-interface locations and packing, vertex
//! input, graphics state, and the property over random pipelines.

mod property;
mod render;

use crate::pipeline::testing::{description, profile};
use std::collections::BTreeSet;

use super::*;
use crate::device::derive::vk_stage;
use crate::device::subgroup::SubgroupRequirement;
use crate::error::{Capability, Cause, InternalKind, Needs, RefusalBasis, VaryingCause};
use crate::library::FunctionCompileKey;
use crate::lower::push::MOST_BYTES as MOST;
use crate::pipeline::artifact::StrategyCensus;
use crate::pipeline::interface::{MeshOutputShape, StageDescriptor, StageSpec};
use crate::pipeline::stage_io::{
    Interpolation, IoNumeric, IoRole, IoType, IoVariable, Sampling, StageBuiltin, StageIo,
};
use crate::pipeline::sym::{AirUserKey, HandleClass, ImageAccess, ImageDim, PushField};
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::ids::{GlobalId, TypeId};
use crate::spirv::ir::{
    natural_layout, ConstBits, Constant, Dim, ExecMode, ExecModel, ImageType, ImageUsage, IoDecor,
    IoDir, LayoutRule, StorageClass, Type, TypedModule,
};
use crate::spirv::serialize::serialize;

// ---- Fixtures ----

/// Whether `r` is the refusal of an attribute fixed-function input cannot
/// fetch as laid out (`Feature::VertexInputLayout`).
pub(super) fn layout_refused<T>(r: &Result<T, Error>) -> bool {
    matches!(r, Err(Error::Unsupported(u)) if u.feature == crate::error::Feature::VertexInputLayout)
}

/// The key of user varying `name`.
pub(super) fn key(name: &str) -> VaryingKey {
    VaryingKey::user(name.as_bytes())
}

/// `components` lanes of `numeric` from a 32-bit source.
pub(super) fn io_ty(numeric: IoNumeric, components: u8) -> IoType {
    IoType {
        numeric,
        components,
        source_bits: 32,
        bfloat: false,
    }
}

/// `Unsupported{UnmatchedVarying}` needing `needs`, naming `cause`.
pub(super) fn unmatched(needs: Needs, cause: VaryingCause) -> Error {
    Unsupported {
        needs,
        cause: Some(Cause::UnmatchedVarying(cause)),
        ..Unsupported::not_representable(Feature::UnmatchedVarying)
    }
    .into()
}

/// Vertex attribute `index`, fetched by fixed-function vertex input.
pub(super) fn attr(index: u32, ty: IoType) -> IoVariable {
    IoVariable {
        key: VaryingKey::attribute(index),
        role: IoRole::Attribute { index },
        ty,
    }
}

/// User varying `name`: a vertex output (`interpolation` `None`) or a fragment input.
pub(super) fn varying(name: &str, ty: IoType, interpolation: Option<Interpolation>) -> IoVariable {
    IoVariable {
        key: key(name),
        role: IoRole::Varying {
            user: AirUserKey(name.as_bytes().into()),
            interpolation,
        },
        ty,
    }
}

/// Color output `attachment` with dual-source index `index`.
pub(super) fn color(attachment: u32, index: u32, ty: IoType) -> IoVariable {
    IoVariable {
        key: VaryingKey::color(attachment, index),
        role: IoRole::Color { attachment, index },
        ty,
    }
}

/// Perspective-correct center interpolation.
pub(super) const SMOOTH: Option<Interpolation> = Some(Interpolation::Smooth {
    sampling: Sampling::Center,
    perspective: true,
});

/// A stage-IO contract of `inputs` and `outputs`.
pub(super) fn stage_io(inputs: Vec<IoVariable>, outputs: Vec<IoVariable>) -> StageIo {
    StageIo {
        inputs,
        outputs,
        ..StageIo::default()
    }
}

pub(super) fn res(stage: Stage, kind: ResourceKind, index: u32) -> ResourceSlot {
    ResourceSlot { stage, kind, index }
}

/// `io` with a vertex stage's position written, as every vertex function a rasterizing pipeline
/// takes writes it (the link refuses one without, `DescriptorError::RasterizedVoidVertex`); any
/// other stage's as it is.
pub(super) fn positioned(stage: Stage, mut io: StageIo) -> StageIo {
    let writes = (io.builtins.iter()).any(|b| matches!(b, StageBuiltin::Position { .. }));
    if stage == Stage::Vertex && !writes {
        io.builtins
            .push(StageBuiltin::Position { invariant: false });
    }
    io
}

/// A stage interface with no slots, push fields, or stage IO but a vertex stage's position, and
/// these link symbols.
pub(super) fn iface(
    stage: Stage,
    descriptors: Vec<StageDescriptor>,
    spec: Vec<StageSpec>,
) -> StageInterface {
    StageInterface {
        stage,
        slots: BTreeMap::new(),
        push: crate::lower::push::place(stage, 0, MOST, &BTreeSet::new()),
        descriptors,
        spec,
        io: positioned(stage, StageIo::default()),
        tessellation: None,
        writes_memory: false,
        payload: None,
        mesh_outputs: (stage == Stage::Mesh).then_some(MeshOutputShape {
            vertices: 3,
            primitives: 1,
            vertex_builtins: 1,
            primitive_builtins: 2,
        }),
        reaches_command_buffers: false,
        writes_textures: false,
        reads_unbound_resources: false,
        writes_unbound_resources: false,
        unbound_storage_textures: false,
        writes_unbound_textures: false,
        reaches_unbound_handles: false,
        numbered_samplers: Vec::new(),
        own_pixel_textures: Vec::new(),
        in_place_colors: Vec::new(),
        in_place_textures: Vec::new(),
        private_bytes: 0,
        handle_float_images: false,
        handle_float_writes: false,
        handle_texel_reads: false,
        handle_samplers: false,
    }
}

/// An artifact of `interface` whose module is `module` (or an empty one).
pub(super) fn artifact(
    interface: StageInterface,
    module: Option<crate::spirv::serialize::RelocatableModule>,
) -> FunctionArtifact {
    let module = module.unwrap_or_else(|| crate::spirv::serialize::RelocatableModule {
        words: Vec::new(),
        relocs: Vec::new(),
        requirements: Default::default(),
    });
    let requirements = module.requirements.clone();
    FunctionArtifact {
        key: FunctionCompileKey::new([0; 32]),
        module,
        interface,
        facts: Vec::new(),
        subgroup: SubgroupRequirement::NONE,
        precision: Vec::new(),
        strategies: StrategyCensus::default(),
        stats: crate::pipeline::artifact::ModuleStats::default(),
        requirements,
        profile: [0; 32],
        kernel: Default::default(),
        reflection: None,
        constant_data: None,
    }
}

/// An artifact serialized from `m`, with the interface its link contract gives and stage IO
/// `io`.
pub(super) fn from_module(stage: Stage, m: TypedModule, io: StageIo) -> FunctionArtifact {
    let s = contract::stage_symbols(&m, &io).expect("contract");
    let module = serialize(m).expect("serialize");
    let mut i = iface(stage, s.descriptors, s.spec);
    i.io = positioned(stage, io);
    artifact(i, Some(module))
}

pub(super) fn u32_ty(b: &mut ModuleBuilder) -> TypeId {
    b.ty(Type::Int {
        width: 32,
        signed: false,
    })
    .expect("u32")
}

pub(super) fn f32_ty(b: &mut ModuleBuilder) -> TypeId {
    b.ty(Type::Float { width: 32 }).expect("f32")
}

pub(super) fn u32_const(b: &mut ModuleBuilder, v: u64) -> crate::spirv::ids::ConstId {
    let u = u32_ty(b);
    b.constant(Constant::Scalar {
        ty: u,
        bits: ConstBits(v),
    })
    .expect("constant")
}

/// A `Block { u32 data[]; }` storage buffer (std430) bound to `slot`.
pub(super) fn ssbo(b: &mut ModuleBuilder, slot: ResourceSlot) -> GlobalId {
    let u = u32_ty(b);
    let rta = b
        .ty(Type::RuntimeArray {
            elem: u,
            stride: Some(4),
        })
        .expect("runtime array");
    let layout = natural_layout(b.types(), LayoutRule::Std430, true, &[rta]).expect("layout");
    let block = b
        .ty(Type::Struct {
            members: [rta].into(),
            layout: Some(layout),
        })
        .expect("block");
    b.resource(slot, StorageClass::StorageBuffer, block)
        .expect("ssbo")
}

/// A `Block { uvec4 data[n]; }` uniform buffer bound to `slot`.
pub(super) fn ubo(b: &mut ModuleBuilder, slot: ResourceSlot, n: u64) -> GlobalId {
    let u = u32_ty(b);
    let uvec4 = b.ty(Type::Vector { elem: u, len: 4 }).expect("uvec4");
    let len = u32_const(b, n);
    let arr = b
        .ty(Type::Array {
            elem: uvec4,
            len,
            stride: Some(16),
        })
        .expect("array");
    let layout = natural_layout(b.types(), LayoutRule::Std430, true, &[arr]).expect("layout");
    let block = b
        .ty(Type::Struct {
            members: [arr].into(),
            layout: Some(layout),
        })
        .expect("block");
    b.resource(slot, StorageClass::Uniform, block).expect("ubo")
}

/// An image type over `f32`.
pub(super) fn image(b: &mut ModuleBuilder, dim: Dim, usage: ImageUsage) -> TypeId {
    let f = f32_ty(b);
    b.ty(Type::Image(ImageType {
        sampled_type: f,
        dim,
        depth: false,
        arrayed: false,
        multisampled: false,
        usage,
        format: match usage {
            ImageUsage::Sampled => crate::spv::ImageFormat::Unknown,
            _ => crate::spv::ImageFormat::Rgba32f,
        },
    }))
    .expect("image")
}

/// Finish `b` with an empty entry of `model` (a compute entry takes its local size from the
/// `LocalSize` spec composite).
pub(super) fn finish(mut b: ModuleBuilder, model: ExecModel) -> TypedModule {
    if model == ExecModel::GLCompute {
        let u = u32_ty(&mut b);
        let x = b
            .spec(
                SpecKey::LocalSize(crate::pipeline::sym::Axis::X),
                u,
                ConstBits(1),
            )
            .expect("sx");
        let y = b
            .spec(
                SpecKey::LocalSize(crate::pipeline::sym::Axis::Y),
                u,
                ConstBits(1),
            )
            .expect("sy");
        let z = b
            .spec(
                SpecKey::LocalSize(crate::pipeline::sym::Axis::Z),
                u,
                ConstBits(1),
            )
            .expect("sz");
        b.workgroup_size(x, y, z).expect("workgroup size");
    }
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    f.ret(None).expect("ret");
    let main = f.finish().expect("finish");
    let modes = match model {
        ExecModel::MeshEXT => vec![
            ExecMode::LocalSize { x: 1, y: 1, z: 1 },
            ExecMode::OutputVertices { n: 3 },
            ExecMode::OutputPrimitives { n: 1 },
            ExecMode::OutputTriangles,
        ],
        _ => Vec::new(),
    };
    b.entry(model, main, modes).expect("entry");
    b.finalize().expect("finalize")
}

fn stage_of(d: &StageDescriptor) -> vk::ShaderStageFlags {
    vk_stage(d.slot.stage).flags()
}

// ---- The link contract ----

/// Every descriptor kind reads back with the type its storage class and data type declare, a
/// heap array with count 0 (link's to set); spec constants carry their size and default.
#[test]
fn the_contract_reads_descriptor_types_counts_and_spec_constants() {
    let k = Stage::Kernel;
    let mut b = ModuleBuilder::new();
    ssbo(&mut b, res(k, ResourceKind::Buffer, 3));
    ubo(&mut b, res(k, ResourceKind::Buffer, 4), 2);
    let sampled = image(&mut b, Dim::D2, ImageUsage::Sampled);
    heap_array(
        &mut b,
        res(k, heap(ImageDim::D2, ImageAccess::Sampled), 0),
        sampled,
    );
    let texel = image(&mut b, Dim::Buffer, ImageUsage::Sampled);
    heap_array(
        &mut b,
        res(k, heap(ImageDim::Buffer, ImageAccess::Sampled), 0),
        texel,
    );
    let stexel = image(&mut b, Dim::Buffer, ImageUsage::Storage);
    heap_array(
        &mut b,
        res(k, heap(ImageDim::Buffer, ImageAccess::Storage), 0),
        stexel,
    );
    let sampler = b.ty(Type::Sampler).expect("sampler");
    let samplers = ResourceKind::Heap(HandleClass::Sampler {
        compare: false,
        integer: false,
    });
    heap_array(&mut b, res(k, samplers, 0), sampler);
    let u = u32_ty(&mut b);
    b.spec(SpecKey::TgLength(0), u, ConstBits(64))
        .expect("spec");
    let bool_ = b.ty(Type::Bool).expect("bool");
    b.spec(SpecKey::MultiRegion, bool_, ConstBits(0))
        .expect("spec");
    let m = finish(b, ExecModel::GLCompute);
    let s = contract::stage_symbols(&m, &StageIo::default()).expect("contract");
    use vk::DescriptorType as T;
    let got: Vec<(ResourceSlot, vk::DescriptorType, u32)> = s
        .descriptors
        .iter()
        .map(|d| (d.slot, d.ty, d.count))
        .collect();
    let mut want = vec![
        (res(k, ResourceKind::Buffer, 3), T::STORAGE_BUFFER, 1),
        (res(k, ResourceKind::Buffer, 4), T::UNIFORM_BUFFER, 1),
        (
            res(k, heap(ImageDim::D2, ImageAccess::Sampled), 0),
            T::SAMPLED_IMAGE,
            0,
        ),
        (
            res(k, heap(ImageDim::Buffer, ImageAccess::Sampled), 0),
            T::UNIFORM_TEXEL_BUFFER,
            0,
        ),
        (
            res(k, heap(ImageDim::Buffer, ImageAccess::Storage), 0),
            T::STORAGE_TEXEL_BUFFER,
            0,
        ),
        (res(k, samplers, 0), T::SAMPLER, 0),
    ];
    want.sort();
    assert_eq!(got, want);
    use crate::pipeline::sym::Axis;
    assert_eq!(
        s.spec,
        vec![
            StageSpec::new(SpecKey::LocalSize(Axis::X), 4, 1),
            StageSpec::new(SpecKey::LocalSize(Axis::Y), 4, 1),
            StageSpec::new(SpecKey::LocalSize(Axis::Z), 4, 1),
            StageSpec::new(SpecKey::MultiRegion, 4, 0),
            StageSpec::new(SpecKey::TgLength(0), 4, 64),
        ]
    );
}

/// A module of `model` declaring exactly the interface variables of `io`.
pub(super) fn io_module(model: ExecModel, io: &StageIo) -> TypedModule {
    let mut b = ModuleBuilder::new();
    declare_io(&mut b, io);
    finish(b, model)
}

/// Declare the interface variables of `io` (`float`/`uint` scalars and vectors; varyings
/// packable, integer fragment inputs flat, colors with their dual-source `Index`).
pub(super) fn declare_io(b: &mut ModuleBuilder, io: &StageIo) {
    for (vars, dir) in [(&io.inputs, IoDir::Input), (&io.outputs, IoDir::Output)] {
        for v in vars {
            let ty = io_decl_ty(b, v.ty);
            let deco = IoDecor {
                packed: matches!(v.role, IoRole::Varying { .. } | IoRole::ViewportIndex),
                interpolation: match v.role {
                    IoRole::Varying {
                        interpolation: Some(Interpolation::Flat),
                        ..
                    } => crate::spirv::ir::Interpolation::Flat,
                    IoRole::ViewportIndex if dir == IoDir::Input => {
                        crate::spirv::ir::Interpolation::Flat
                    }
                    _ => crate::spirv::ir::Interpolation::Smooth,
                },
                index: match v.role {
                    IoRole::Color { index, .. } if index > 0 => Some(index),
                    _ => None,
                },
                ..IoDecor::default()
            };
            b.io(v.key.clone(), dir, ty, deco).expect("io");
        }
    }
}

/// The declared SPIR-V type of an interface variable of type `t`.
pub(super) fn io_decl_ty(b: &mut ModuleBuilder, t: IoType) -> TypeId {
    let elem = match t.numeric {
        IoNumeric::Float => f32_ty(b),
        _ => u32_ty(b),
    };
    if t.components == 1 {
        elem
    } else {
        b.ty(Type::Vector {
            elem,
            len: t.components,
        })
        .expect("vector")
    }
}

/// The contract accepts a module whose interface variables are exactly the stage-IO contract's,
/// and refuses (as an invariant failure) one that declares a variable the contract omits, lacks
/// one it lists, or declares one with another direction or type.
#[test]
fn the_contract_checks_interface_variables_against_the_stage_io() {
    let f4 = io_ty(IoNumeric::Float, 4);
    let io = stage_io(
        vec![attr(2, io_ty(IoNumeric::Uint, 2))],
        vec![varying("uv", f4, None)],
    );
    let m = io_module(ExecModel::Vertex, &io);
    assert!(contract::stage_symbols(&m, &io).is_ok());
    let internal = |r: Result<contract::StageSymbols, Error>| matches!(r, Err(Error::Internal(ref i)) if i.kind == InternalKind::Invariant);
    // The contract omits a declared variable.
    assert!(internal(contract::stage_symbols(
        &m,
        &stage_io(vec![], vec![varying("uv", f4, None)])
    )));
    // The contract lists a variable the module lacks.
    let mut extra = io.clone();
    extra.outputs.push(varying("more", f4, None));
    assert!(internal(contract::stage_symbols(&m, &extra)));
    // Another type or direction.
    let other_ty = stage_io(
        vec![attr(2, io_ty(IoNumeric::Float, 2))],
        vec![varying("uv", f4, None)],
    );
    assert!(internal(contract::stage_symbols(&m, &other_ty)));
    let other_dir = stage_io(
        vec![attr(2, io_ty(IoNumeric::Uint, 2)), varying("uv", f4, None)],
        vec![],
    );
    assert!(internal(contract::stage_symbols(&m, &other_dir)));
}

// ---- Numbering and layout ----

/// Bindings are dense in set 0 in `ResourceSlot` order across stages, each listing exactly its
/// stage and its Metal or synthetic source; spec ids are dense over the pipeline, and a key two
/// stages share has one id and appears in both stages' layouts.
#[test]
fn bindings_and_spec_ids_are_dense_and_exact() {
    use vk::DescriptorType as T;
    let p = profile("moltenvk-m3").expect("profile");
    let (v, fr) = (Stage::Vertex, Stage::Fragment);
    let vs = iface(
        v,
        vec![
            StageDescriptor::new(res(v, ResourceKind::Buffer, 30), T::STORAGE_BUFFER, 1),
            StageDescriptor::new(res(v, ResourceKind::Buffer, 0), T::STORAGE_BUFFER, 1),
        ],
        vec![StageSpec::new(SpecKey::SampleCount, 4, 1)],
    );
    let fs = iface(
        fr,
        vec![
            StageDescriptor::new(res(fr, ResourceKind::Buffer, 0), T::UNIFORM_BUFFER, 1),
            StageDescriptor::new(res(fr, ResourceKind::Buffer, 2), T::STORAGE_BUFFER, 1),
            StageDescriptor::new(res(fr, ResourceKind::Buffer, 3), T::UNIFORM_BUFFER, 1),
        ],
        vec![
            StageSpec::new(SpecKey::SampleCount, 4, 1),
            StageSpec::new(SpecKey::TgLength(0), 4, 0),
        ],
    );
    let (va, fa) = (artifact(vs, None), artifact(fs, None));
    let l = link(&[&va, &fa], &render(), &p).expect("link");
    let set = &l.layout.sets[0];
    assert_eq!(l.layout.sets.len(), 1);
    let order: Vec<ResourceSlot> = l.table.bindings.keys().copied().collect();
    let mut sorted = order.clone();
    sorted.sort();
    assert_eq!(order, sorted);
    for (n, b) in set.bindings.iter().enumerate() {
        assert_eq!(b.binding, n as u32, "dense");
    }
    let all: Vec<&StageDescriptor> = va
        .interface
        .descriptors
        .iter()
        .chain(&fa.interface.descriptors)
        .collect();
    for d in all {
        let (s, n) = l.table.bindings[&d.slot];
        assert_eq!(s, 0);
        let b = &set.bindings[n as usize];
        assert_eq!((b.ty, b.count, b.stages), (d.ty, d.count, stage_of(d)));
        assert_eq!(b.source, binding_source(d.slot));
    }
    assert_eq!(
        set.bindings[4].source,
        BindingSource::Buffer(SlotRef {
            stage: fr,
            class: SlotClass::Buffer,
            index: 3
        })
    );
    assert_eq!(
        l.table.spec,
        BTreeMap::from([(SpecKey::TgLength(0), 0), (SpecKey::SampleCount, 1)])
    );
    assert_eq!(l.specialization.len(), 2);
    let ids = |i: usize| -> Vec<(u32, SpecKey)> {
        l.specialization[i]
            .1
            .constants
            .iter()
            .map(|c| (c.id, c.key))
            .collect()
    };
    assert_eq!(ids(0), vec![(1, SpecKey::SampleCount)]);
    assert_eq!(
        ids(1),
        vec![(0, SpecKey::TgLength(0)), (1, SpecKey::SampleCount)]
    );
}

/// Push constant ranges are each stage's placed fields: the vertex function's from 0, the fragment
/// function's from the vertex function's end, where it was placed.
#[test]
fn push_ranges_are_the_stage_windows() {
    let p = profile("moltenvk-m3").expect("profile");
    let sb = |stage| {
        PushField::SlotBindOffset(SlotRef {
            stage,
            class: SlotClass::Buffer,
            index: 0,
        })
    };
    let mut vs = iface(Stage::Vertex, Vec::new(), Vec::new());
    vs.push =
        crate::lower::push::place(Stage::Vertex, 0, MOST, &BTreeSet::from([sb(Stage::Vertex)]));
    assert_eq!(vs.push.push_range, Some((0, 4)));
    let mut fs = iface(Stage::Fragment, Vec::new(), Vec::new());
    fs.push = crate::lower::push::place(
        Stage::Fragment,
        4,
        MOST,
        &BTreeSet::from([PushField::ArgumentTableAddress, sb(Stage::Fragment)]),
    );
    let (start, size) = fs.push.push_range.expect("fragment fields");
    assert!(start >= 4, "{start}");
    let (va, fa) = (artifact(vs, None), artifact(fs, None));
    let l = link(&[&va, &fa], &render(), &p).expect("link");
    let ranges: Vec<(vk::ShaderStageFlags, u32, u32)> = l
        .layout
        .push_constants
        .iter()
        .map(|r| (r.stages, r.offset, r.size))
        .collect();
    assert_eq!(
        ranges,
        vec![
            (vk::ShaderStageFlags::VERTEX, 0, 4),
            (vk::ShaderStageFlags::FRAGMENT, start, size),
        ]
    );
    assert_eq!(l.interface.push.len(), 2);
}

/// The stage list must match the pipeline kind.
#[test]
fn stages_must_match_the_pipeline_kind() {
    let p = profile("moltenvk-m3").expect("profile");
    let k = artifact(iface(Stage::Kernel, vec![], vec![]), None);
    let v = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let f = artifact(iface(Stage::Fragment, vec![], vec![]), None);
    let bad = |r: Result<Linked, Error>| matches!(r, Err(Error::InvalidDescriptor(_)));
    assert!(link(&[&k], &LinkInputs::compute(), &p).is_ok());
    assert!(bad(link(&[&v], &LinkInputs::compute(), &p)));
    assert!(bad(link(&[], &LinkInputs::compute(), &p)));
    assert!(bad(link(&[&k, &k], &LinkInputs::compute(), &p)));
    let render = render();
    assert!(link(&[&v, &f], &render, &p).is_ok());
    assert!(link(&[&v], &render, &p).is_ok(), "no fragment function");
    assert!(bad(link(&[&f], &render, &p)));
    assert!(bad(link(&[&v, &k], &render, &p)));
    assert!(bad(link(&[&v, &f, &f], &render, &p)));
    let mut discard = RenderLinkInputs::new();
    discard.rasterization_enabled = false;
    let discard = LinkInputs::Render(Box::new(discard));
    assert!(link(&[&v], &discard, &p).is_ok());
    assert!(bad(link(&[&v, &f], &discard, &p)));
    for a in [&k, &v, &f] {
        assert!(link(&[a], &LinkInputs::standalone(), &p).is_ok());
    }
    assert!(bad(link(&[&v, &f], &LinkInputs::standalone(), &p)));
}

/// A mesh render pipeline takes an optional object stage, its mesh stage, and a fragment stage
/// exactly when it rasterizes: Metal asserts on one without its mesh function, or without a
/// fragment function where it rasterizes.
#[test]
fn a_mesh_pipeline_takes_its_stages_in_order() {
    let p = profile("lavapipe").expect("profile");
    let o = artifact(iface(Stage::Object, vec![], vec![]), None);
    let m = artifact(iface(Stage::Mesh, vec![], vec![]), None);
    let v = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let f = artifact(iface(Stage::Fragment, vec![], vec![]), None);
    let bad = |r: Result<Linked, Error>| matches!(r, Err(Error::InvalidDescriptor(_)));
    let mesh = LinkInputs::Mesh(Box::default());
    assert!(link(&[&m, &f], &mesh, &p).is_ok());
    assert!(link(&[&o, &m, &f], &mesh, &p).is_ok());
    assert!(bad(link(&[&m], &mesh, &p)), "no fragment function");
    assert!(bad(link(&[&o, &f], &mesh, &p)), "no mesh function");
    assert!(bad(link(&[&v, &f], &mesh, &p)));
    assert!(bad(link(&[&m, &o, &f], &mesh, &p)));
    assert!(bad(link(&[&m, &f, &f], &mesh, &p)));
    assert!(bad(link(&[&m, &f], &render(), &p)));
    let mut discard = RenderLinkInputs::new();
    discard.rasterization_enabled = false;
    let discard = LinkInputs::Mesh(Box::new(discard));
    assert!(link(&[&m], &discard, &p).is_ok());
    assert!(link(&[&o, &m], &discard, &p).is_ok());
    assert!(bad(link(&[&m, &f], &discard, &p)));
}

/// An artifact of `stage` with no slots and stage IO `io`.
fn with_io(stage: Stage, io: StageIo) -> FunctionArtifact {
    let mut i = iface(stage, vec![], vec![]);
    i.io = positioned(stage, io);
    artifact(i, None)
}

/// A mesh output read per primitive.
fn primitive_varying(name: &str, ty: IoType) -> IoVariable {
    IoVariable {
        key: key(name),
        role: IoRole::PrimitiveVarying {
            user: AirUserKey(name.as_bytes().into()),
        },
        ty,
    }
}

/// In a mesh render pipeline each fragment input takes the location of the mesh output of its key
/// and type; the fragment function reads per primitive exactly the inputs whose keys the mesh
/// function writes per primitive, and a render pipeline's none; an input no mesh output writes is
/// `UnmatchedVarying`.
#[test]
fn a_mesh_pipelines_fragment_reads_its_primitive_outputs_per_primitive() {
    use crate::error::RuntimeInput;
    let p = profile("lavapipe").expect("profile");
    let f4 = io_ty(IoNumeric::Float, 4);
    let u1 = io_ty(IoNumeric::Uint, 1);
    let flat = Some(Interpolation::Flat);
    let mesh_io = stage_io(
        vec![],
        vec![
            varying("shade", f4, None),
            primitive_varying("id", u1),
            primitive_varying("weight", f4),
        ],
    );
    let m = with_io(Stage::Mesh, mesh_io);
    let fragment = |inputs: Vec<IoVariable>, primitive: &[&str]| {
        let mut io = stage_io(inputs, vec![color(0, 0, f4)]);
        io.primitive_inputs = primitive.iter().map(|n| key(n)).collect();
        with_io(Stage::Fragment, io)
    };
    let mesh = LinkInputs::Mesh(Box::default());
    let f = fragment(
        vec![varying("weight", f4, flat), varying("shade", f4, SMOOTH)],
        &["weight"],
    );
    let l = link(&[&m, &f], &mesh, &p).expect("link");
    assert_eq!(
        l.table.locations,
        BTreeMap::from([
            (key("shade"), (0, 0)),
            (key("id"), (1, 0)),
            (key("weight"), (2, 0)),
            (VaryingKey::color(0, 0), (0, 0)),
        ])
    );
    let needs = |r: Result<Linked, Error>| {
        assert_eq!(
            r.err(),
            Some(Error::NeedsInput(RuntimeInput::PrimitiveVaryings))
        )
    };
    // Compiled for another pipeline: reading the primitive's weight per vertex, or the vertex's
    // shade per primitive.
    needs(link(
        &[&m, &fragment(vec![varying("weight", f4, flat)], &[])],
        &mesh,
        &p,
    ));
    needs(link(
        &[&m, &fragment(vec![varying("shade", f4, flat)], &["shade"])],
        &mesh,
        &p,
    ));
    // A render pipeline's fragment function reads nothing per primitive.
    let v = with_io(
        Stage::Vertex,
        stage_io(vec![], vec![varying("weight", f4, None)]),
    );
    needs(link(&[&v, &f], &render(), &p));
    // An input the mesh function does not write is Metal's link error. One it writes with another
    // type, which Metal links, is the gap, naming how it differs: the numeric class, the width and
    // the count. One of fewer components links.
    let mut h4 = f4;
    h4.source_bits = 16;
    let f2 = io_ty(IoNumeric::Float, 2);
    let narrower = fragment(vec![varying("weight", f2, flat)], &["weight"]);
    assert!(link(&[&m, &narrower], &mesh, &p).is_ok());
    for (name, ty, primitive, needs, cause) in [
        (
            "other",
            f4,
            &[][..],
            Needs::NotRepresentable,
            VaryingCause::KeyUnwritten,
        ),
        (
            "id",
            f4,
            &["id"][..],
            Needs::NotImplemented,
            VaryingCause::NumericClass,
        ),
        (
            "weight",
            h4,
            &["weight"][..],
            Needs::NotImplemented,
            VaryingCause::BitWidth,
        ),
    ] {
        let input = varying(name, ty, flat);
        let r = link(&[&m, &fragment(vec![input], primitive)], &mesh, &p);
        assert_eq!(r.err(), Some(unmatched(needs, cause)), "{name}: {cause:?}");
    }
}

/// A fragment input read at another component count than its producer writes is Metal's link
/// error behind a producer whose module does not state `agx.allow_mismatched_component_counts`
/// as 1 (`StageIo::mismatched_component_counts`, a vertex or mesh function's). Behind a vertex
/// function that does, Metal makes the pipeline: a narrower input reads the output's first lanes,
/// so it takes the output's location and component, which Vulkan matches under `maintenance4`
/// (one form, the floor's; a description without it is the gap), and a wider one, whose lanes
/// past the output's Metal leaves undefined, is this translator's gap. Behind a mesh function Metal
/// links whatever the flag says: the narrower input links the same way, and a wider one is the gap.
/// The flag on the fragment function alone, another
/// numeric class, or a key the producer does not write stays Metal's link error.
#[test]
fn behind_the_agx_flag_a_narrower_input_takes_its_output_s_location() {
    use crate::device::requirements::VkFeature;
    let p = profile("lavapipe").expect("profile");
    let [f2, f4] = [2, 4].map(|n| io_ty(IoNumeric::Float, n));
    let [u1, u2, u3] = [1, 2, 3].map(|n| io_ty(IoNumeric::Uint, n));
    let flat = Some(Interpolation::Flat);
    let link_error = unmatched(Needs::NotRepresentable, VaryingCause::ComponentCount);
    let gap = unmatched(Needs::NotImplemented, VaryingCause::ComponentCount);
    let producer = |stage: Stage, outputs: Vec<IoVariable>, flagged: bool| {
        let mut io = stage_io(vec![], outputs);
        io.mismatched_component_counts = flagged;
        with_io(stage, io)
    };
    let fragment = |inputs: Vec<IoVariable>, flagged: bool| {
        let mut io = stage_io(inputs, vec![color(0, 0, f4)]);
        io.mismatched_component_counts = flagged;
        with_io(Stage::Fragment, io)
    };
    // Narrower: each input at its output's location, component 0, beside matched varyings.
    let outputs = vec![
        varying("a", f4, None),
        varying("v", f4, None),
        varying("n", u3, None),
    ];
    let vs = producer(Stage::Vertex, outputs.clone(), true);
    for (v, n) in [(f2, u1), (io_ty(IoNumeric::Float, 1), u2)] {
        for interpolation in [SMOOTH, flat] {
            let fs = fragment(
                vec![
                    varying("n", n, flat),
                    varying("v", v, interpolation),
                    varying("a", f4, SMOOTH),
                ],
                false,
            );
            let l = link(&[&vs, &fs], &render(), &p).expect("a narrower input links");
            for (k, at) in [("a", (0, 0)), ("v", (1, 0)), ("n", (2, 0))] {
                assert_eq!(l.table.locations[&key(k)], at, "{k}");
            }
        }
    }
    // Without `maintenance4` in the description, the narrower input is the gap.
    let fs = fragment(vec![varying("v", f2, SMOOTH)], false);
    let p_without =
        crate::pipeline::testing::profile_without("lavapipe", &[VkFeature::Maintenance4])
            .expect("profile");
    assert_eq!(
        link(&[&vs, &fs], &render(), &p_without).err(),
        Some(gap.clone())
    );
    // Wider: the gap behind the flag; Metal's link error without it.
    let narrow_vs = |flagged| producer(Stage::Vertex, vec![varying("v", f2, None)], flagged);
    let wide_fs = fragment(vec![varying("v", f4, SMOOTH)], false);
    assert_eq!(
        link(&[&narrow_vs(true), &wide_fs], &render(), &p).err(),
        Some(gap.clone())
    );
    for (written, read) in [(f4, f2), (f2, f4)] {
        let fs = fragment(vec![varying("v", read, SMOOTH)], false);
        let plain = producer(Stage::Vertex, vec![varying("v", written, None)], false);
        assert_eq!(
            link(&[&plain, &fs], &render(), &p).err(),
            Some(link_error.clone())
        );
        let fs_flagged = fragment(vec![varying("v", read, SMOOTH)], true);
        assert_eq!(
            link(&[&plain, &fs_flagged], &render(), &p).err(),
            Some(link_error.clone())
        );
        // Behind a mesh function the narrower input links with the flag and without it.
        for flagged in [false, true] {
            let mesh = producer(Stage::Mesh, vec![varying("v", written, None)], flagged);
            let refused = link(&[&mesh, &fs], &LinkInputs::Mesh(Box::default()), &p).err();
            let wider = read.components > written.components;
            assert_eq!(refused, wider.then(|| gap.clone()), "flagged {flagged}");
        }
    }
    // Behind the flag: another numeric class, another width, or a key the vertex function does
    // not write, each named.
    let mut h2 = f2;
    h2.source_bits = 16;
    for (input, cause) in [
        (varying("v", u2, flat), VaryingCause::NumericClass),
        (varying("v", h2, SMOOTH), VaryingCause::BitWidth),
        (varying("w", f2, SMOOTH), VaryingCause::KeyUnwritten),
    ] {
        assert_eq!(
            link(&[&vs, &fragment(vec![input], false)], &render(), &p).err(),
            Some(unmatched(Needs::NotRepresentable, cause)),
            "{cause:?}"
        );
    }
}

/// Metal's own link error, each of the four ways the conformance case `unmatched-varyings` reads
/// a vertex function's `float4` otherwise (an `int4`, a `half4`, a `float2`, an unwritten key),
/// is Metal's refusal (`MetalMeasured`), not a device's lack; a wider input behind a vertex
/// function whose module states `agx.allow_mismatched_component_counts`, which Metal links and a
/// vertex function compiled alone does not, is this translator's gap (`Ours`).
#[test]
fn metals_link_errors_are_metals_and_the_flagged_count_is_ours() {
    let p = profile("lavapipe").expect("profile");
    let [f2, f4] = [2, 4].map(|n| io_ty(IoNumeric::Float, n));
    let mut h4 = f4;
    h4.source_bits = 16;
    let vertex = |ty: IoType, flagged: bool| {
        let mut io = stage_io(vec![], vec![varying("v", ty, None)]);
        io.mismatched_component_counts = flagged;
        with_io(Stage::Vertex, io)
    };
    let basis = |vs: &FunctionArtifact, input: IoVariable| {
        let fs = with_io(
            Stage::Fragment,
            stage_io(vec![input], vec![color(0, 0, f4)]),
        );
        let refused = link(&[vs, &fs], &render(), &p).expect_err("refused");
        refused.basis()
    };
    let flat = Some(Interpolation::Flat);
    for input in [
        varying("v", io_ty(IoNumeric::Sint, 4), flat),
        varying("v", h4, SMOOTH),
        varying("v", f2, SMOOTH),
        varying("w", f4, SMOOTH),
    ] {
        let name = input.key.clone();
        assert_eq!(
            basis(&vertex(f4, false), input),
            Some(RefusalBasis::MetalMeasured),
            "{name:?}"
        );
    }
    assert_eq!(
        basis(&vertex(f2, true), varying("v", f4, SMOOTH)),
        Some(RefusalBasis::Ours)
    );
}

/// Vertex-to-fragment `halfN -> floatN` (`1..=4` lanes) widens under every interpolation mode and
/// packs under tight limits, and `bfloat -> bfloat` still links. Reverse `float -> half`,
/// `bfloat -> float`, `bfloat` vs `half`, integer/bool width mismatches, lane-count mismatches
/// and numeric-class mismatches stay refused with their `VaryingCause`. Behind a mesh function
/// `half -> float` widens too, and the reverse is the translator's gap.
#[test]
fn half_to_float_varyings_link_across_vertex_to_fragment_stages() {
    use IoNumeric::{Float, Uint};
    use VaryingCause::{BitWidth, NumericClass};
    let p = profile("lavapipe").expect("profile");
    let f4 = io_ty(Float, 4);
    let flat = Some(Interpolation::Flat);
    let nopersp = Some(Interpolation::Smooth {
        sampling: Sampling::Center,
        perspective: false,
    });
    let ty = |n, c, b, bf| IoType {
        numeric: n,
        components: c,
        source_bits: b,
        bfloat: bf,
    };
    let (h1, h2, h3, h4) = (
        ty(Float, 1, 16, false),
        ty(Float, 2, 16, false),
        ty(Float, 3, 16, false),
        ty(Float, 4, 16, false),
    );
    let (bf1, bf2, f1, f2) = (
        ty(Float, 1, 16, true),
        ty(Float, 2, 16, true),
        io_ty(Float, 1),
        io_ty(Float, 2),
    );
    let mk_fs = |v| with_io(Stage::Fragment, stage_io(vec![v], vec![color(0, 0, f4)]));

    for lanes in 1..=4 {
        let (half, float) = (ty(Float, lanes, 16, false), io_ty(Float, lanes));
        for interp in [SMOOTH, nopersp, flat] {
            let outs = vec![varying("pad", f4, None), varying("user(slot8)", half, None)];
            let vs = with_io(Stage::Vertex, stage_io(vec![], outs));
            let fs = mk_fs(varying("user(slot8)", float, interp));
            let l = link(&[&vs, &fs], &render(), &p).expect("half->float links");
            assert_eq!(l.table.locations[&key("user(slot8)")], (1, 0));
        }
    }

    // Tight packing: two `half2 -> float2` varyings share one 4-component location.
    let vs = io_stage(
        Stage::Vertex,
        stage_io(vec![], vec![varying("a", h2, None), varying("b", h2, None)]),
    );
    let fs = io_stage(
        Stage::Fragment,
        stage_io(
            vec![varying("a", f2, SMOOTH), varying("b", f2, SMOOTH)],
            vec![color(0, 0, f4)],
        ),
    );
    let mut tight = p.clone();
    tight.edit(|x| {
        x.limits.max_vertex_output_components = 4;
        x.limits.max_fragment_input_components = 4;
    });
    let packed = link(&[&vs, &fs], &render(), &tight).expect("packed half2->float2");
    assert_eq!(
        (
            packed.table.locations[&key("a")],
            packed.table.locations[&key("b")]
        ),
        ((0, 0), (0, 2))
    );

    // Exact `bfloat2 -> bfloat2` still links.
    let bf_vs = with_io(
        Stage::Vertex,
        stage_io(vec![], vec![varying("v", bf2, None)]),
    );
    assert!(link(&[&bf_vs, &mk_fs(varying("v", bf2, SMOOTH))], &render(), &p).is_ok());

    let (u16x2, u32x2, u8x4, u32x4) = (
        ty(Uint, 2, 16, false),
        ty(Uint, 2, 32, false),
        ty(Uint, 4, 8, false),
        ty(Uint, 4, 32, false),
    );
    let (b1, u32x1) = (ty(Uint, 1, 1, false), ty(Uint, 1, 32, false));
    let refused = [
        (f1, h1, SMOOTH, BitWidth),
        (f2, h2, SMOOTH, BitWidth),
        (f4, h4, SMOOTH, BitWidth),
        (bf1, f1, SMOOTH, BitWidth),
        (bf2, f2, SMOOTH, BitWidth),
        (f2, bf2, SMOOTH, BitWidth),
        (bf2, h2, SMOOTH, BitWidth),
        (h2, bf2, SMOOTH, BitWidth),
        (u16x2, u32x2, flat, BitWidth),
        (u32x2, u16x2, flat, BitWidth),
        (u8x4, u32x4, flat, BitWidth),
        (b1, u32x1, flat, BitWidth),
        (h2, f4, SMOOTH, BitWidth),
        (h4, f2, SMOOTH, BitWidth),
        (h3, f2, flat, BitWidth),
        (f4, h2, SMOOTH, BitWidth),
        (h2, u32x2, flat, NumericClass),
        (u32x2, h2, SMOOTH, NumericClass),
    ];
    for (out_ty, in_ty, interp, cause) in refused {
        let (want, want_basis) = if out_ty.bfloat || in_ty.bfloat {
            (
                unmatched(Needs::NotImplemented, cause),
                Some(RefusalBasis::Ours),
            )
        } else {
            (
                unmatched(Needs::NotRepresentable, cause),
                Some(RefusalBasis::MetalMeasured),
            )
        };
        for flagged in [false, true] {
            let mut vio = stage_io(vec![], vec![varying("v", out_ty, None)]);
            vio.mismatched_component_counts = flagged;
            let vs = with_io(Stage::Vertex, vio);
            let fs = mk_fs(varying("v", in_ty, interp));
            let err = link(&[&vs, &fs], &render(), &p).expect_err("mismatched varying refused");
            assert_eq!(err.basis(), want_basis);
            assert_eq!(err, want);
        }
    }

    // Mesh-to-fragment `half -> float` widens, and `float -> half`, which Metal links, is the gap.
    let gap = unmatched(Needs::NotImplemented, BitWidth);
    for (out_ty, in_ty, want) in [(h2, f2, None), (f2, h2, Some(gap))] {
        let ms = with_io(
            Stage::Mesh,
            stage_io(vec![], vec![varying("v", out_ty, None)]),
        );
        let fs = mk_fs(varying("v", in_ty, SMOOTH));
        let err = link(&[&ms, &fs], &LinkInputs::Mesh(Box::default()), &p).err();
        assert_eq!(err, want);
    }
}

/// An acceleration structure binding is an `ACCELERATION_STRUCTURE_KHR` descriptor fed by its
/// buffer slot and level, counted against `maxDescriptorSetAccelerationStructures` only.
#[test]
fn acceleration_structures_bind_at_their_buffer_slot() {
    use crate::pipeline::sym::AccelerationStructureLevel as Level;
    let k = Stage::Kernel;
    let descs = |n: u32| {
        (0..n)
            .map(|i| {
                StageDescriptor::new(
                    res(k, ResourceKind::AccelerationStructure(Level::Instance), i),
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    1,
                )
            })
            .collect::<Vec<_>>()
    };
    let p = profile("lavapipe").expect("profile");
    let a = artifact(iface(k, descs(1), vec![]), None);
    let l = link(&[&a], &LinkInputs::compute(), &p).expect("link");
    let b = &l.layout.sets[0].bindings[0];
    assert_eq!(b.ty, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
    assert_eq!(
        b.source,
        BindingSource::AccelerationStructure {
            slot: SlotRef {
                stage: k,
                class: SlotClass::Buffer,
                index: 0,
            },
            level: Level::Instance,
        }
    );
    let mut small = p.clone();
    small.edit(|x| x.limits.max_descriptor_set_acceleration_structures = 2);
    let a = artifact(iface(k, descs(3), vec![]), None);
    let e = link(&[&a], &LinkInputs::compute(), &small).expect_err("over the set limit");
    let crate::error::Error::Unsupported(u) = e else {
        panic!("{e:?}")
    };
    assert!(
        matches!(
            u.needs,
            crate::error::Needs::AnyOf(ref alts) if alts.iter().flatten().any(|c| matches!(
                c,
                Capability::Limit {
                    limit: VkLimit::MaxDescriptorSetAccelerationStructures,
                    required: 3,
                    available: 2,
                }
            ))
        ),
        "{u:?}"
    );
}

/// A 2D float heap class, sampled or storage (formatless).
/// The heap kind of a float, single-sampled, non-arrayed image of `dim` and `access`.
fn heap(dim: ImageDim, access: ImageAccess) -> ResourceKind {
    use crate::pipeline::sym::{ImageHandleClass, SampledType, StorageFormatClass};
    ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
        dim,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access,
        format: match access {
            ImageAccess::Storage => StorageFormatClass::Unknown,
            _ => StorageFormatClass::NotStorage,
        },
    }))
}

/// Declare a heap array of `slot`: a runtime array of `ty`.
fn heap_array(b: &mut ModuleBuilder, slot: ResourceSlot, ty: TypeId) {
    let array = b
        .ty(Type::RuntimeArray {
            elem: ty,
            stride: None,
        })
        .expect("runtime array");
    b.resource(slot, StorageClass::UniformConstant, array)
        .expect("heap array");
}

fn heap_class(access: ImageAccess) -> HandleClass {
    use crate::pipeline::sym::{ImageHandleClass, SampledType, StorageFormatClass};
    HandleClass::Image(ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access,
        format: match access {
            ImageAccess::Storage => StorageFormatClass::Unknown,
            _ => StorageFormatClass::NotStorage,
        },
    })
}

/// Heap arrays are set 1, the same layout for every pipeline (`identity_set`): the sampled- and
/// storage-image arrays (bindings 0 and 1) and the two texel-buffer arrays (5 and 6) of
/// `IDENTITY_TEXTURES` elements, the three sampler arrays (2, 3 and 4) of `IDENTITY_SAMPLERS`, each
/// seen by every stage, `PARTIALLY_BOUND | UPDATE_AFTER_BIND | UPDATE_UNUSED_WHILE_PENDING` in an
/// `UPDATE_AFTER_BIND_POOL` set. A class's symbols in every stage that declares it name its
/// descriptor type's binding; set 0 is numbered as before.
#[test]
fn heap_arrays_are_set_one_s_identity_arrays() {
    use vk::DescriptorType as T;
    let p = profile("moltenvk-m3").expect("profile");
    let (v, fr) = (Stage::Vertex, Stage::Fragment);
    let (sampled, storage) = (
        heap_class(ImageAccess::Sampled),
        heap_class(ImageAccess::Storage),
    );
    let table = |s| StageDescriptor::new(res(s, ResourceKind::Buffer, 0), T::STORAGE_BUFFER, 1);
    let vs = iface(
        v,
        vec![
            table(v),
            StageDescriptor::new(res(v, ResourceKind::Heap(sampled), 0), T::SAMPLED_IMAGE, 0),
        ],
        vec![],
    );
    let fs = iface(
        fr,
        vec![
            table(fr),
            StageDescriptor::new(res(fr, ResourceKind::Buffer, 1), T::STORAGE_BUFFER, 1),
            StageDescriptor::new(res(fr, ResourceKind::Heap(sampled), 0), T::SAMPLED_IMAGE, 0),
            StageDescriptor::new(res(fr, ResourceKind::Heap(storage), 0), T::STORAGE_IMAGE, 0),
        ],
        vec![],
    );
    let (va, fa) = (artifact(vs, None), artifact(fs, None));
    let l = link(&[&va, &fa], &render(), &p).expect("link");
    assert_eq!(l.layout.sets.len(), 2);
    let (set0, set1) = (&l.layout.sets[0], &l.layout.sets[1]);
    assert_eq!(set0.bindings.len(), 3);
    assert!(set0.flags.is_empty());
    assert_eq!(set1.set, 1);
    assert_eq!(
        set1.flags,
        vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
    );
    let (textures, samplers) = (IDENTITY_TEXTURES, IDENTITY_SAMPLERS);
    let want = [
        (T::SAMPLED_IMAGE, textures),
        (T::STORAGE_IMAGE, textures),
        (T::SAMPLER, samplers),
        (T::SAMPLER, samplers),
        (T::SAMPLER, samplers),
        (T::UNIFORM_TEXEL_BUFFER, textures),
        (T::STORAGE_TEXEL_BUFFER, textures),
        (T::SAMPLER, samplers),
    ];
    let got: Vec<_> = (set1.bindings.iter())
        .map(|b| (b.binding, b.ty, b.count, b.stages, b.source, b.flags))
        .collect();
    let want: Vec<_> = (0u32..)
        .zip(want)
        .map(|(n, (ty, count))| {
            (
                n,
                ty,
                count,
                vk::ShaderStageFlags::ALL,
                BindingSource::IdentityArray,
                vk::DescriptorBindingFlags::PARTIALLY_BOUND
                    | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                    | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
            )
        })
        .collect();
    assert_eq!(got, want);
    // Both stages' symbols of the shared class name one binding.
    assert_eq!(
        l.table.bindings[&res(v, ResourceKind::Heap(sampled), 0)],
        (1, 0)
    );
    assert_eq!(
        l.table.bindings[&res(fr, ResourceKind::Heap(sampled), 0)],
        (1, 0)
    );
    assert_eq!(
        l.table.bindings[&res(fr, ResourceKind::Heap(storage), 0)],
        (1, 1)
    );
    // Set-0 bindings keep set 0.
    assert!(l
        .table
        .bindings
        .iter()
        .filter(|(s, _)| !matches!(s.kind, ResourceKind::Heap(_)))
        .all(|(_, (set, _))| *set == 0));
}

/// A second-plane class a stage declares is set 2's one array ([`SECOND_PLANE_SET`]): binding 0,
/// `IDENTITY_TEXTURES` sampled images seen by every stage, `PARTIALLY_BOUND | UPDATE_AFTER_BIND |
/// UPDATE_UNUSED_WHILE_PENDING` in an `UPDATE_AFTER_BIND_POOL` set after set 1, where the texture's
/// own class stays; a layout of no such class ends at set 1. A device whose limits do not hold
/// the array beside set 1's is refused the layout, naming the first limit it misses.
#[test]
fn a_second_plane_class_is_set_two_s_array() {
    use crate::device::requirements::VkLimit;
    use vk::DescriptorType as T;
    let p = profile("amd-780m-radv").expect("profile");
    assert!(p.second_planes());
    let (v, fr) = (Stage::Vertex, Stage::Fragment);
    let sampled = heap_class(ImageAccess::Sampled);
    let HandleClass::Image(image) = sampled else {
        unreachable!("an image class");
    };
    let plane = HandleClass::SecondPlane(image);
    let table = |s| StageDescriptor::new(res(s, ResourceKind::Buffer, 0), T::STORAGE_BUFFER, 1);
    let vs = iface(v, vec![table(v)], vec![]);
    let fs = |plane: bool| {
        let mut d = vec![
            table(fr),
            StageDescriptor::new(res(fr, ResourceKind::Heap(sampled), 0), T::SAMPLED_IMAGE, 0),
        ];
        if plane {
            let at = res(fr, ResourceKind::Heap(HandleClass::SecondPlane(image)), 0);
            d.push(StageDescriptor::new(at, T::SAMPLED_IMAGE, 0));
        }
        iface(fr, d, vec![])
    };
    let va = artifact(vs, None);
    let (plain, planes) = (artifact(fs(false), None), artifact(fs(true), None));
    let l = link(&[&va, &plain], &render(), &p).expect("link");
    assert_eq!(l.layout.sets.len(), 2);
    let l = link(&[&va, &planes], &render(), &p).expect("link");
    assert_eq!(l.layout.sets.len(), 3);
    let set2 = &l.layout.sets[2];
    assert_eq!(set2.set, SECOND_PLANE_SET);
    assert_eq!(
        set2.flags,
        vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
    );
    let got: Vec<_> = (set2.bindings.iter())
        .map(|b| (b.binding, b.ty, b.count, b.stages, b.source, b.flags))
        .collect();
    let flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND
        | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
    let all = vk::ShaderStageFlags::ALL;
    let want = (
        0,
        T::SAMPLED_IMAGE,
        IDENTITY_TEXTURES,
        all,
        BindingSource::IdentityArray,
        flags,
    );
    assert_eq!(got, [want]);
    assert_eq!(l.layout.sets[1].bindings.len(), 8);
    assert_eq!(
        l.table.bindings[&res(fr, ResourceKind::Heap(plane), 0)],
        (SECOND_PLANE_SET, 0)
    );
    assert_eq!(
        l.table.bindings[&res(fr, ResourceKind::Heap(sampled), 0)],
        (1, 0)
    );
    let mut below = description("amd-780m-radv").expect("profile");
    below
        .limits
        .max_per_stage_descriptor_update_after_bind_sampled_images = 196_608;
    let below = (crate::device::Device::from_queries(below).expect("device"))
        .profile()
        .clone();
    assert!(!below.second_planes());
    let refused = link(&[&va, &planes], &render(), &below);
    let limit = VkLimit::MaxPerStageDescriptorUpdateAfterBindSampledImages;
    assert!(
        matches!(
            &refused,
            Err(Error::Unsupported(u)) if u.feature == Feature::DescriptorCount
                && format!("{:?}", u.needs).contains(&format!("{limit:?}"))
        ),
        "{:?}",
        refused.err()
    );
}

// ---- Stage-interface locations ----

/// A stage artifact of `io` whose module declares exactly its variables.
pub(super) fn io_stage(stage: Stage, io: StageIo) -> FunctionArtifact {
    let model = match stage {
        Stage::Vertex => ExecModel::Vertex,
        Stage::Fragment => ExecModel::Fragment,
        Stage::Kernel => ExecModel::GLCompute,
        Stage::Object => ExecModel::TaskEXT,
        Stage::Mesh => ExecModel::MeshEXT,
    };
    let m = io_module(model, &io);
    from_module(stage, m, io)
}

/// Attributes are dense in attribute order, colors sit at their attachment, the vertex outputs the
/// fragment function reads come before the one it does not, and each fragment input takes its
/// key's location; alone, a fragment function's inputs are placed the widest first.
#[test]
fn locations_follow_the_stage_io_contract() {
    // The attributes are fixed function and so take locations.
    let p = profile("moltenvk-m3").expect("profile");
    let f4 = io_ty(IoNumeric::Float, 4);
    let u1 = io_ty(IoNumeric::Uint, 1);
    let vs = io_stage(
        Stage::Vertex,
        stage_io(
            vec![attr(7, f4), attr(2, u1)],
            vec![
                varying("a", f4, None),
                varying("b", f4, None),
                varying("c", u1, None),
            ],
        ),
    );
    let fs = io_stage(
        Stage::Fragment,
        stage_io(
            vec![
                varying("c", u1, Some(Interpolation::Flat)),
                varying("a", f4, SMOOTH),
            ],
            vec![color(3, 0, f4), color(0, 1, f4)],
        ),
    );
    let mut d = crate::pipeline::descriptor::VertexDescriptor::new();
    d.layouts.insert(
        0,
        crate::pipeline::descriptor::VertexBufferLayoutDescriptor::new(Some(32)),
    );
    for (index, format, offset) in [
        (2, crate::metal::VertexFormat::UInt, 0),
        (7, crate::metal::VertexFormat::Float4, 16),
    ] {
        d.attributes.insert(
            index,
            crate::pipeline::descriptor::VertexAttributeDescriptor::new(format, offset, 0),
        );
    }
    let mut r = RenderLinkInputs::new();
    r.vertex_descriptor = Some(d);
    let l = link(&[&vs, &fs], &LinkInputs::Render(Box::new(r)), &p).expect("link");
    let located: Vec<(u32, vk::Format)> = l
        .vertex_input
        .attributes
        .iter()
        .map(|a| (a.location, a.format))
        .collect();
    assert_eq!(
        located,
        vec![
            (0, vk::Format::R32_UINT),
            (1, vk::Format::R32G32B32A32_SFLOAT)
        ]
    );
    assert_eq!(
        l.table.locations,
        BTreeMap::from([
            (VaryingKey::attribute(2), (0, 0)),
            (VaryingKey::attribute(7), (1, 0)),
            (key("a"), (0, 0)),
            (key("c"), (1, 0)),
            (key("b"), (2, 0)),
            (VaryingKey::color(3, 0), (3, 0)),
            (VaryingKey::color(0, 1), (0, 0)),
        ])
    );
    for a in [&vs, &fs] {
        let words = crate::pipeline::relocate::relocate(a, &l).expect("relocate");
        let opts = crate::spirv::testing::ValOptions::for_requirements(&a.requirements);
        crate::spirv::testing::spirv_val_with(
            &words,
            crate::spirv::testing::TargetEnv::Vulkan1_2,
            opts,
        )
        .unwrap_or_else(|e| panic!("spirv-val: {e}"));
    }
    let alone = link(&[&fs], &LinkInputs::standalone(), &p).expect("alone");
    assert_eq!(alone.table.locations[&key("a")], (0, 0));
    assert_eq!(alone.table.locations[&key("c")], (1, 0));
    // A missing producer or a type mismatch is Metal's link error, naming which.
    for (input, cause) in [
        (varying("zz", f4, SMOOTH), VaryingCause::KeyUnwritten),
        (varying("c", f4, SMOOTH), VaryingCause::NumericClass),
    ] {
        let fs = io_stage(Stage::Fragment, stage_io(vec![input], vec![]));
        assert_eq!(
            link(&[&vs, &fs], &render(), &p).unwrap_err(),
            unmatched(Needs::NotRepresentable, cause)
        );
    }
}

/// The raw viewport index is a varying of its own key, numbered with the vertex outputs and read
/// flat; a fragment function reads it exactly behind a vertex function that writes the index
/// (`ViewportIndex`). One compiled for the other kind of vertex function, which reads the builtin
/// behind such a function or the varying behind another, is `NeedsInput(ViewportIndex)`.
#[test]
fn the_raw_viewport_index_links_behind_a_vertex_function_that_writes_it() {
    use crate::error::RuntimeInput;
    use crate::pipeline::stage_io::StageBuiltin;
    let p = profile("moltenvk-m3").expect("profile");
    let f4 = io_ty(IoNumeric::Float, 4);
    let raw = IoVariable {
        key: VaryingKey::viewport_index(),
        role: IoRole::ViewportIndex,
        ty: io_ty(IoNumeric::Uint, 1),
    };
    let vertex = |writes: bool| {
        let mut io = stage_io(vec![], vec![varying("a", f4, None)]);
        if writes {
            io.outputs.push(raw.clone());
            io.builtins.push(StageBuiltin::ViewportIndex);
        }
        io_stage(Stage::Vertex, io)
    };
    let fragment = |inputs: Vec<IoVariable>, builtin: bool| {
        let mut io = stage_io(inputs, vec![color(0, 0, f4)]);
        if builtin {
            io.builtins.push(StageBuiltin::ViewportIndex);
        }
        io_stage(Stage::Fragment, io)
    };
    let (writes, plain) = (vertex(true), vertex(false));
    let reads_varying = fragment(vec![raw.clone(), varying("a", f4, SMOOTH)], false);
    let l = link(&[&writes, &reads_varying], &render(), &p).expect("link");
    assert_eq!(l.table.locations[&key("a")], (0, 0));
    assert_eq!(l.table.locations[&VaryingKey::viewport_index()], (1, 0));
    for a in [&writes, &reads_varying] {
        let words = crate::pipeline::relocate::relocate(a, &l).expect("relocate");
        let opts = crate::spirv::testing::ValOptions::for_requirements(&a.requirements);
        crate::spirv::testing::spirv_val_with(
            &words,
            crate::spirv::testing::TargetEnv::Vulkan1_2,
            opts,
        )
        .unwrap_or_else(|e| panic!("spirv-val: {e}"));
    }
    let reads_builtin = fragment(vec![], true);
    let reads_nothing = fragment(vec![], false);
    for (v, f) in [
        (&plain, &reads_builtin),
        (&writes, &reads_nothing),
        (&plain, &reads_nothing),
    ] {
        link(&[v, f], &render(), &p).expect("link");
    }
    for (v, f) in [(&writes, &reads_builtin), (&plain, &reads_varying)] {
        assert_eq!(
            link(&[v, f], &render(), &p).unwrap_err(),
            Error::NeedsInput(RuntimeInput::ViewportIndex)
        );
    }
}

/// The varyings share locations by numeric class and interpolation, fragment reads first, whatever
/// the limits; the packed modules pass `spirv-val`. Beyond what packing fits, the pipeline is
/// refused naming the limit.
#[test]
fn varyings_share_locations_by_class_and_interpolation() {
    let mut p = profile("moltenvk-m3").expect("profile");
    let f = |n| io_ty(IoNumeric::Float, n);
    let u = |n| io_ty(IoNumeric::Uint, n);
    let flat = Some(Interpolation::Flat);
    let outputs = vec![
        varying("a", f(1), None),
        varying("b", f(2), None),
        varying("c", u(1), None),
        varying("d", f(3), None),
        varying("e", f(1), None),
        varying("f", u(2), None),
    ];
    let vs = io_stage(Stage::Vertex, stage_io(vec![], outputs));
    let inputs = vec![
        varying("a", f(1), SMOOTH),
        varying("c", u(1), flat),
        varying("d", f(3), SMOOTH),
        varying("f", u(2), flat),
    ];
    let fs = io_stage(Stage::Fragment, stage_io(inputs, vec![]));
    // Six varyings in three locations, where six would fit too and where only three do. Reads first
    // by decreasing width: d(3) a(1) | f(2) c(1) (uint, flat); then b(2) e(1) as unread float.
    let roomy = link(&[&vs, &fs], &render(), &p).expect("packed");
    p.edit(|x| {
        x.limits.max_vertex_output_components = 4 * 4;
        x.limits.max_fragment_input_components = 2 * 4;
    });
    let l = link(&[&vs, &fs], &render(), &p).expect("packed");
    assert_eq!(
        l.table.locations,
        BTreeMap::from([
            (key("d"), (0, 0)),
            (key("a"), (0, 3)),
            (key("f"), (1, 0)),
            (key("c"), (1, 2)),
            (key("b"), (2, 0)),
            (key("e"), (2, 2)),
        ])
    );
    assert_eq!(roomy.table.locations, l.table.locations);
    for a in [&vs, &fs] {
        let words = crate::pipeline::relocate::relocate(a, &l).expect("relocate");
        let opts = crate::spirv::testing::ValOptions::for_requirements(&a.requirements);
        crate::spirv::testing::spirv_val_with(
            &words,
            crate::spirv::testing::TargetEnv::Vulkan1_2,
            opts,
        )
        .unwrap_or_else(|e| panic!("packed spirv-val: {e}"));
    }
    // Even packed, three locations are needed out.
    p.edit(|x| x.limits.max_vertex_output_components = 2 * 4);
    match link(&[&vs, &fs], &render(), &p) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::InterfaceComponents);
            assert_eq!(
                u.needs,
                crate::error::Needs::AnyOf(vec![vec![Capability::Limit {
                    limit: VkLimit::MaxVertexOutputComponents,
                    required: 12,
                    available: 8
                }]])
            );
        }
        other => panic!("{other:?}"),
    }
    // A module without relocatable components is never packed: the dense refusal stands.
    let mut b = ModuleBuilder::new();
    let f4 = f32_ty(&mut b);
    for name in ["x", "y"] {
        b.io(key(name), IoDir::Output, f4, IoDecor::default())
            .expect("io");
    }
    let unpackable = from_module(
        Stage::Vertex,
        finish(b, ExecModel::Vertex),
        stage_io(
            vec![],
            vec![varying("x", f(1), None), varying("y", f(1), None)],
        ),
    );
    p.edit(|x| x.limits.max_vertex_output_components = 4);
    match link(&[&unpackable], &LinkInputs::standalone(), &p) {
        Err(Error::Unsupported(u)) => assert_eq!(
            u.needs,
            crate::error::Needs::AnyOf(vec![vec![Capability::Limit {
                limit: VkLimit::MaxVertexOutputComponents,
                required: 8,
                available: 4
            }]])
        ),
        other => panic!("{other:?}"),
    }
}

/// A post-tessellation vertex function's outputs are an evaluation shader's, so they must fit
/// `maxTessellationEvaluationOutputComponents / 4` locations (the Vulkan specification's table of
/// shader input and output locations), not the vertex limit. Three four-component varyings, which
/// no packing shares, take three locations: they link where the evaluation limit holds them and
/// the vertex limit does not, and are refused naming the evaluation limit where it does not.
#[test]
fn an_evaluation_stage_s_outputs_fit_the_evaluation_output_limit() {
    let mut p = profile("moltenvk-m3").expect("profile");
    let f4 = io_ty(IoNumeric::Float, 4);
    let names = ["a", "b", "c"];
    let outputs = names.iter().map(|&n| varying(n, f4, None)).collect();
    let inputs = names.iter().map(|&n| varying(n, f4, SMOOTH)).collect();
    let mut es = io_stage(Stage::Vertex, stage_io(vec![], outputs));
    es.interface.tessellation = Some(crate::pipeline::interface::TessellationStage::new(
        crate::pipeline::interface::PatchDomain::Triangle,
        3,
    ));
    let fs = io_stage(Stage::Fragment, stage_io(inputs, vec![]));
    p.edit(|x| {
        x.limits.max_vertex_output_components = 2 * 4;
        x.limits.max_tessellation_evaluation_output_components = 3 * 4;
        x.limits.max_fragment_input_components = 3 * 4;
    });
    let placed = varyings::assign(&[&es, &fs], &p).expect("within the evaluation limit");
    for (n, &name) in names.iter().enumerate() {
        assert_eq!(placed[&key(name)], (n as u32, 0), "{name}");
    }
    p.edit(|x| {
        x.limits.max_vertex_output_components = 3 * 4;
        x.limits.max_tessellation_evaluation_output_components = 2 * 4;
    });
    match varyings::assign(&[&es, &fs], &p) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::InterfaceComponents);
            assert_eq!(
                u.needs,
                crate::error::Needs::AnyOf(vec![vec![Capability::Limit {
                    limit: VkLimit::MaxTessellationEvaluationOutputComponents,
                    required: 12,
                    available: 8
                }]])
            );
        }
        other => panic!("{other:?}"),
    }
}

/// A mesh function's outputs share locations as a vertex function's do, its per-vertex and its
/// per-primitive ones never one: Vulkan decorates a whole location `PerPrimitiveEXT` or not.
/// Beyond what packing fits, the pipeline is refused naming the limit.
#[test]
fn a_mesh_functions_outputs_share_locations_by_vertex_and_by_primitive() {
    let mut p = profile("lavapipe").expect("profile");
    let f = |n| io_ty(IoNumeric::Float, n);
    let flat = Some(Interpolation::Flat);
    let outputs = vec![
        varying("a", f(1), None),
        varying("b", f(1), None),
        varying("c", f(2), None),
        primitive_varying("d", f(1)),
        primitive_varying("e", f(3)),
        primitive_varying("g", f(1)),
        varying("h", f(1), None),
    ];
    let ms = io_stage(Stage::Mesh, stage_io(vec![], outputs));
    let mut io = stage_io(
        ["a", "c", "d", "e"]
            .into_iter()
            .zip([f(1), f(2), f(1), f(3)])
            .map(|(name, ty)| varying(name, ty, flat))
            .collect(),
        vec![],
    );
    io.primitive_inputs = vec![key("d"), key("e")];
    let fs = io_stage(Stage::Fragment, io);
    let mesh = LinkInputs::Mesh(Box::default());
    // Reads first by decreasing width: e(3) d(1) per primitive, c(2) a(1) per vertex; then the
    // unread b and h per vertex, and g per primitive.
    let packed = BTreeMap::from([
        (key("e"), (0, 0)),
        (key("d"), (0, 3)),
        (key("c"), (1, 0)),
        (key("a"), (1, 2)),
        (key("b"), (2, 0)),
        (key("h"), (2, 1)),
        (key("g"), (3, 0)),
    ]);
    p.edit(|x| {
        x.limits.mesh.max_mesh_output_components = 4 * 4;
        x.limits.max_fragment_input_components = 2 * 4;
    });
    let l = link(&[&ms, &fs], &mesh, &p).expect("packed");
    assert_eq!(l.table.locations, packed);
    p.edit(|x| x.limits.mesh.max_mesh_output_components = 3 * 4);
    match link(&[&ms, &fs], &mesh, &p) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::InterfaceComponents);
            assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Limit {
                    limit: VkLimit::MaxMeshOutputComponents,
                    required: 16,
                    available: 12,
                }]])
            );
        }
        other => panic!("{other:?}"),
    }
}

/// A mesh function's outputs fit the device's output memory: 16 bytes for each location of its
/// user outputs and its built-in ones, at each vertex and at each primitive it declares, each count
/// rounded up to the device's granularity (the specification's mesh shader output size); and with
/// its payload the limit on the two. One byte past either is refused naming it.
#[test]
fn a_mesh_functions_outputs_fit_the_devices_output_memory() {
    let f = |n| io_ty(IoNumeric::Float, n);
    let outputs = vec![
        varying("a", f(4), None),
        varying("b", f(3), None),
        varying("c", f(1), None),
        primitive_varying("d", f(2)),
    ];
    let mut ms = io_stage(Stage::Mesh, stage_io(vec![], outputs));
    ms.interface.mesh_outputs = Some(MeshOutputShape {
        vertices: 33,
        primitives: 5,
        vertex_builtins: 4,
        primitive_builtins: 2,
    });
    ms.interface.payload = Some(64);
    let mut discard = RenderLinkInputs::new();
    discard.rasterization_enabled = false;
    let discard = LinkInputs::Mesh(Box::new(discard));
    // Two user locations at each vertex and one at each primitive.
    for (granularity, vertices, primitives) in [(0, 33, 5), (1, 33, 5), (8, 40, 8), (32, 64, 32)] {
        let bytes = (2 + 4) * 16 * vertices + (1 + 2) * 16 * primitives;
        let refused = |output: u32, payload: u32| {
            let mut p = profile("lavapipe").expect("profile");
            p.edit(|x| {
                let mesh = &mut x.limits.mesh;
                mesh.mesh_output_per_vertex_granularity = granularity;
                mesh.mesh_output_per_primitive_granularity = granularity;
                mesh.max_mesh_output_memory_size = output;
                mesh.max_mesh_payload_and_output_memory_size = payload;
            });
            match link(&[&ms], &discard, &p) {
                Ok(_) => None,
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, Feature::MeshShading);
                    Some(u.needs)
                }
                Err(other) => panic!("granularity {granularity}: {other:?}"),
            }
        };
        let past = |limit, required: u32| {
            Some(Needs::AnyOf(vec![vec![Capability::Limit {
                limit,
                required: u64::from(required),
                available: u64::from(required - 1),
            }]]))
        };
        assert_eq!(refused(bytes, bytes + 64), None, "{granularity}");
        assert_eq!(
            refused(bytes - 1, bytes + 64),
            past(VkLimit::MaxMeshOutputMemorySize, bytes),
            "{granularity}"
        );
        assert_eq!(
            refused(bytes, bytes + 63),
            past(VkLimit::MaxMeshPayloadAndOutputMemorySize, bytes + 64),
            "{granularity}"
        );
    }
}

/// The outputs the fragment stage does not read share the last locations, apart from what it reads.
/// A pipeline one of whose modules carries no relocatable `Component` keeps a location for each.
#[test]
fn unread_outputs_share_the_last_locations() {
    let mut p = profile("moltenvk-m3").expect("profile");
    let f = |n| io_ty(IoNumeric::Float, n);
    let u = |n| io_ty(IoNumeric::Uint, n);
    let outputs = vec![
        varying("b", f(1), None),
        varying("a", f(1), None),
        varying("c", f(2), None),
        varying("d", f(1), None),
        varying("e", u(1), None),
        varying("g", f(3), None),
    ];
    let vs = io_stage(Stage::Vertex, stage_io(vec![], outputs));
    let inputs = vec![varying("a", f(1), SMOOTH), varying("g", f(3), SMOOTH)];
    let fs = io_stage(Stage::Fragment, stage_io(inputs.clone(), vec![]));
    let l = link(&[&vs, &fs], &render(), &p).expect("packed");
    // Reads first: g(3) a(1). Then the unread by decreasing width, first fit per numeric class:
    // c(2) b d | e (uint).
    assert_eq!(
        l.table.locations,
        BTreeMap::from([
            (key("g"), (0, 0)),
            (key("a"), (0, 3)),
            (key("c"), (1, 0)),
            (key("b"), (1, 2)),
            (key("d"), (1, 3)),
            (key("e"), (2, 0)),
        ])
    );
    for a in [&vs, &fs] {
        let words = crate::pipeline::relocate::relocate(a, &l).expect("relocate");
        let opts = crate::spirv::testing::ValOptions::for_requirements(&a.requirements);
        crate::spirv::testing::spirv_val_with(
            &words,
            crate::spirv::testing::TargetEnv::Vulkan1_2,
            opts,
        )
        .unwrap_or_else(|e| panic!("packed spirv-val: {e}"));
    }
    // A fragment module whose inputs carry no relocatable `Component`.
    let mut b = ModuleBuilder::new();
    let f32_ = f32_ty(&mut b);
    let f3 = b.ty(Type::Vector { elem: f32_, len: 3 }).expect("vec3");
    b.io(key("a"), IoDir::Input, f32_, IoDecor::default())
        .expect("a");
    b.io(key("g"), IoDir::Input, f3, IoDecor::default())
        .expect("g");
    let fixed = from_module(
        Stage::Fragment,
        finish(b, ExecModel::Fragment),
        stage_io(inputs, vec![]),
    );
    let l = link(&[&vs, &fixed], &render(), &p).expect("fixed fragment inputs");
    for (n, name) in ["b", "a", "c", "d", "e", "g"].into_iter().enumerate() {
        assert_eq!(l.table.locations[&key(name)], (n as u32, 0), "{name}");
    }
    // Three locations hold the packed form alone.
    p.edit(|x| x.limits.max_vertex_output_components = 3 * 4);
    link(&[&vs, &fs], &render(), &p).expect("packed in three");
    assert!(link(&[&vs, &fixed], &render(), &p).is_err());
}

/// A role outside its stage (a kernel with stage IO, a vertex color output) is an invariant
/// failure; too many attributes is refused naming the limit.
#[test]
fn stage_io_roles_and_attribute_limits_are_checked() {
    let mut p = profile("moltenvk-m3").expect("profile");
    let f4 = io_ty(IoNumeric::Float, 4);
    let mut k = iface(Stage::Kernel, vec![], vec![]);
    k.io = stage_io(vec![], vec![varying("x", f4, None)]);
    let mut v = iface(Stage::Vertex, vec![], vec![]);
    v.io = stage_io(vec![], vec![color(0, 0, f4)]);
    for i in [k, v] {
        let a = artifact(i, None);
        assert!(matches!(
            link(&[&a], &LinkInputs::standalone(), &p),
            Err(Error::Internal(_))
        ));
    }
    p.edit(|x| x.limits.max_vertex_input_attributes = 1);
    let mut v = iface(Stage::Vertex, vec![], vec![]);
    v.io = stage_io(vec![attr(0, f4), attr(5, f4)], vec![]);
    let a = artifact(v, None);
    match link(&[&a], &LinkInputs::standalone(), &p) {
        Err(Error::Unsupported(u)) => assert_eq!(
            u.needs,
            crate::error::Needs::AnyOf(vec![vec![Capability::Limit {
                limit: VkLimit::MaxVertexInputAttributes,
                required: 2,
                available: 1
            }]])
        ),
        other => panic!("{other:?}"),
    }
}

/// Two stages declaring one specialization constant differently were compiled for another
/// pipeline: a descriptor error naming the key.
#[test]
fn specialization_disagreements_are_descriptor_errors() {
    let p = profile("moltenvk-m3").expect("profile");
    let vs = iface(
        Stage::Vertex,
        vec![],
        vec![StageSpec::new(SpecKey::SampleCount, 4, 1)],
    );
    let fs = iface(
        Stage::Fragment,
        vec![],
        vec![StageSpec::new(SpecKey::SampleCount, 4, 4)],
    );
    let (va, fa) = (artifact(vs, None), artifact(fs, None));
    assert_eq!(
        link(&[&va, &fa], &render(), &p).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::SpecializationConflict {
            key: SpecKey::SampleCount
        })
    );
}

/// Render inputs with Metal's defaults.
pub(super) fn render() -> LinkInputs {
    LinkInputs::Render(Box::default())
}
