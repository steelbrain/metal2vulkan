//! `lower::mesh`: an object function's mesh grid and a mesh function's outputs.
//!
//! An object function is a `TaskEXT` entry and a mesh function a `MeshEXT` entry. Both run in
//! threadgroups like a kernel: their builtins and local size are `lower::dispatch`'s (the workgroup
//! is the pipeline's stated maximum, specialized once at its creation, and Metal's threadgroup of
//! each draw is the region's within it, `lower::dispatch`'s threadgroups at the stated maximum).
//!
//! **The object function's grid.** `set_threadgroups_per_grid` stores into a workgroup `uvec3`
//! ([`Declared::grid`]). The entry is a wrapper around the walked body ([`wrap_entry`]): thread 0
//! zeroes the grid, the threadgroup synchronizes, the body runs, the threadgroup synchronizes
//! again, and every invocation ends with `OpEmitMeshTasksEXT` of the stored grid and the payload.
//! Metal's answers hold where one thread's store is the last: a grid never set, or set to zero
//! along an axis, launches no mesh threadgroup; the last call of one thread holds. Two threads
//! storing different grids race in Vulkan, where Metal's later call in program order holds
//! (recorded, not emulated). A grid past Metal's limits on a mesh grid launches none, as Metal's
//! does, and so does one past the device's mesh limits, which Vulkan requires of every emitted
//! grid ([`bounded_grid`]; every committed profile with the extension holds Metal's within its
//! own).
//!
//! **The payload** (`object_data`, `air.payload`). An object function's payload is an arena
//! (`memory::arena`, `Arena::Payload`): a `TaskPayloadWorkgroupEXT` array of whole words of its
//! parameter's `air.arg_type_size` (at least the smallest arena), which the object function's
//! threads read and write as threadgroup memory and its wrapper passes to
//! `OpEmitMeshTasksEXT`; a mesh function declares such an array of its own parameter's size, or
//! of its pipeline's object function's arena where that is larger ([`payload_extent`]: Metal sizes
//! the payload by the type the object function declares, and a mesh function reads past its own
//! type within it), and reads it (a store into it is refused: Vulkan's mesh payload is read-only,
//! and Metal's mesh function takes it `const`). A payload pointer is an offset into it, the
//! parameter's 0. Its accesses are word-composed as the
//! threadgroup arena's, under the Vulkan memory model as relaxed `Workgroup` word atomics (no
//! payload access may carry `NonPrivatePointer`); `mem_object_data` orders it with
//! `WorkgroupMemory`. Its arena lies within `maxTaskPayloadSize`, and with the entry's workgroup
//! memory within `maxTaskPayloadAndSharedMemorySize` or `maxMeshPayloadAndSharedMemorySize`
//! ([`check_payload`], [`workgroup_limit`]). A payload pointer stored to memory, or a volatile
//! payload access, is not implemented.
//!
//! **The mesh function's outputs.** A mesh entry declares its outputs at the mesh type's `NV`
//! vertices and `NP` primitives (`OutputVertices`, `OutputPrimitivesEXT`, and the topology), each
//! output an array of one element per vertex or per primitive, and its entry wrapper:
//!
//! - calls `OpSetMeshOutputsEXT(NV, NP)` first, in uniform control flow;
//! - zeroes every primitive's indices, a line or triangle mesh's in its staged words (below)
//!   (Metal's unwritten index reads 0, so a slot whose indices were not all written draws only
//!   if the indices it holds make a primitive), clears every
//!   primitive's `CullPrimitiveEXT`, which every mesh entry has (it culls the slots past the
//!   count, known only after the body), and gives every primitive its slot number as its
//!   `PrimitiveId` (Metal's fragment `[[primitive_id]]` where the mesh function writes none: the
//!   primitive's slot in its threadgroup, culled slots keeping their numbers), which an entry
//!   whose pipeline's fragment function does not read it leaves out, `set_primitive_id` with it
//!   (`LoweringInputs::unread_primitive_id`), each invocation
//!   taking every `N`-th slot from its own index, `N` the workgroup's invocations (the stated
//!   maximum's, `lower::dispatch`, Metal's threads and those past them alike);
//! - zeroes the primitive count, a workgroup word ([`Declared::count`]), which
//!   `set_primitive_count` stores (never called: nothing draws; the last call of one thread
//!   holds);
//! - synchronizes, runs the body, synchronizes again, writes a line or triangle mesh's staged
//!   indices to its slots, and culls every slot at or past the count, so a count past the slots
//!   written draws the written slots and nothing else.
//!
//! A point mesh whose vertex type has no `point_size` culls every primitive (Metal draws none);
//! it still writes `PointSize = 1.0` for each vertex, which a point topology needs.
//!
//! **Staged indices.** A line or triangle mesh keeps its indices in workgroup words, one per
//! index ([`Declared::staged`]): the wrapper zeroes them where it zeroes a slot, `set_index` and
//! `set_indices` store into them, and after the body each invocation writes each of its slots'
//! indices whole, one vector store per primitive. Metal lets any thread write any one index, and
//! AMD's LLPC (AMDVLK 2025.Q2.1) takes a store into one component of an index vector as the whole
//! element (GLSL's rule that each element is written whole, which neither SPIR-V nor Vulkan
//! states), so the words are where the threads' indices meet: every device takes this one form.
//! They count among the wrapper's workgroup words ([`workgroup_limit`]), 4 bytes an index.
//!
//! The wrapper's words (the grid, the count, the staged indices) take the function's coherence of
//! shared memory (`NonPrivatePointer` under the Vulkan model), so its barriers order them.
//!
//! Each `set_*` writes straight to its output array: `set_position`, `set_point_size`,
//! `set_clip_distance` and `set_vertex_data` at their vertex, `set_primitive_culled`,
//! `set_primitive_id` and `set_primitive_data` at their primitive, `set_index` at its index (a
//! point mesh's index is its primitive's; a line or triangle mesh's is its staged word), and
//! `set_indices` its `n` indices from the index rounded down to a multiple of `n`. A vertex,
//! primitive, index or clip distance outside the declared arrays is not stored (Metal does not
//! define it; Vulkan's out-of-bounds output store is undefined behavior): a computed one by a test
//! of it, a constant one by no store at all ([`constant_outside`]). `set_point_size` stores
//! a size past Metal's largest point, 511 pixels, as 511 and one not greater than 0 as 1.0, as a
//! vertex function's `[[point_size]]` is stored (`stage_io::metal_point_size`). A point of a size
//! not greater than 0 draws nothing, as an Apple M3 Max draws one of size 0 or NaN: a point mesh
//! whose sizes are not all constants above 0 has one clip distance past its own
//! ([`MeshPlan::point_clip`]), which `set_point_size` stores at its vertex, -1 where the point draws
//! nothing and 0 where it draws. The position cannot say it, as a vertex function's does: threads
//! set a vertex's size and position in any order. Vertex data and
//! primitive data are user outputs keyed by their field's user key (a fragment input with the same
//! key reads them, the Metal linking rule); primitive data is decorated `PerPrimitiveEXT` and
//! listed as `IoRole::PrimitiveVarying`.
//!
//! `set_render_target_array_index` and `set_viewport_array_index` write the primitive's `Layer` and
//! `ViewportIndex` by the vertex function's rules for an index past the pass's layers or the
//! draw's viewports: 0 at or past the pass's length or the draw's viewport count, which the
//! function reads from push fields, and the index as written to a raw per-primitive varying, which
//! Metal's fragment function reads ([`target_index`]).
//!
//! Its hooks into `select` and `lower::emit`: the entry ([`plan_entry`]), the handle parameters
//! ([`select_param`]), the operations ([`select`], [`emit`]), the module-scope objects and
//! execution modes ([`declare`]), and the entry wrapper ([`wrap_entry`]).

use crate::air::abi::{
    MeshField, MeshFieldRole, MeshOutputs, MeshTopology, ParamBinding, ParamRole,
};
use crate::air::intrinsics::{AirIntrinsic, Elem, MemFlags, Mesh as MeshOp, NumTy};
use crate::air::ir::{Callee, Const, Inst, InstId, InstKind, Value};
use crate::air::Entry;
use crate::bind::mesh_arguments::{METAL_MESH_GRID_AXIS, METAL_MESH_GRID_TOTAL};
use crate::device::requirements::{VkExtension, VkFeature, VkLimit};
use crate::device::DeviceProfile;
use crate::error::{
    Capability, Error, Feature, LowerFamily, PartialThreadgroupsCause, Unsupported,
};
use crate::lower::arith::{ops, Form, Held};
use crate::lower::dispatch::KernelBuiltin;
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx};
use crate::lower::strategy::FamilyStrategy;
use crate::lower::sync::barrier::{memory_model, semantics};
use crate::lower::sync::memory_model::coherence;
use crate::memory::arena::{self, WorkgroupLimit};
use crate::memory::leaf::Coherence;
use crate::pipeline::interface::MeshOutputShape;
use crate::pipeline::stage_io::{IoNumeric, IoRole, IoType, IoVariable, StageBuiltin};
use crate::pipeline::sym::{AirUserKey, PushField, Stage, VaryingKey};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, Constant, ExecMode, GlslOp, IoDecor, IoDir, MemAccess, MemoryOrder, Scope, StorageClass,
    Type,
};
use crate::spv::BuiltIn as B;
use std::borrow::Cow;

fn not_lowered() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Mesh)).into()
}

/// What a mesh function's outputs hold: its mesh type's counts and topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshShape {
    /// `NV`.
    pub vertices: u32,
    /// `NP`.
    pub primitives: u32,
    pub topology: MeshTopology,
}

impl MeshShape {
    /// The indices of one primitive: 1, 2 or 3.
    pub fn per_primitive(self) -> u32 {
        match self.topology {
            MeshTopology::Point => 1,
            MeshTopology::Line => 2,
            MeshTopology::Triangle => 3,
        }
    }
}

/// The element of an output array: a 32-bit scalar or vector, or a `float` array (a vertex's
/// clip distances).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Element {
    /// `lanes` lanes of `numeric`.
    Num {
        numeric: IoNumeric,
        lanes: u8,
    },
    Bool,
    /// A `float` array of this length.
    Floats(u32),
}

impl Element {
    fn spirv_type(self, mb: &mut ModuleBuilder) -> BResult<TypeId> {
        let scalar = |mb: &mut ModuleBuilder, n: IoNumeric| -> BResult<TypeId> {
            match n {
                IoNumeric::Float => mb.f32_ty(),
                IoNumeric::Sint => mb.ty(Type::Int {
                    width: 32,
                    signed: true,
                }),
                _ => mb.uint_ty(32),
            }
        };
        match self {
            Element::Num { numeric, lanes: 1 } => scalar(mb, numeric),
            Element::Num { numeric, lanes } => {
                let elem = scalar(mb, numeric)?;
                mb.ty(Type::Vector { elem, len: lanes })
            }
            Element::Bool => mb.ty(Type::Bool),
            Element::Floats(n) => {
                let elem = mb.f32_ty()?;
                array(mb, elem, n)
            }
        }
    }
}

/// What one output array of a mesh entry is.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OutputKind {
    Builtin(crate::spv::BuiltIn),
    /// A user output whose `Location` link relocates by `key`.
    User(VaryingKey),
}

/// One output array of a mesh entry: one element per vertex, or per primitive.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Output {
    pub kind: OutputKind,
    pub element: Element,
    pub per_primitive: bool,
}

/// The mesh family's part of the per-function plan (`select::FamilyPlans`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshPlan {
    /// An object function that sets its mesh grid: it declares the grid and its wrapper emits
    /// the mesh tasks. An object function that never sets it emits none.
    pub object: bool,
    /// The limits an object function's wrapper bounds the grid it emits by, along each axis and
    /// in all: Metal's, within the device's mesh limits where the stages are native
    /// ([`bounded_grid`]).
    pub grid_limits: Option<([u32; 3], u32)>,
    /// A mesh function's output shape.
    pub mesh: Option<MeshShape>,
    /// A mesh function's output arrays, in declaration order: [`CULLED`] first, then its
    /// `PrimitiveId` where it has one, then what its operations write.
    pub outputs: Vec<Output>,
    /// A point mesh whose vertex type has no `point_size`: it draws nothing (the module docs).
    pub unsized_points: bool,
    /// The element of the clip distances that drops a point whose size is not greater than 0, the
    /// one past the function's own (the module docs); `None` where no size of the entry can be
    /// that, where nothing draws points, and where the function's own take every one the device
    /// has.
    pub point_clip: Option<u32>,
    /// An object or mesh function's payload arena's bytes (`arena::payload_bytes` of
    /// [`payload_extent`]), `None` without a payload (`StageInterface::payload`).
    pub payload: Option<u32>,
    /// An object function, or a kernel under `LoweringInputs::partial_threadgroups`: it runs a
    /// partial threadgroup's threads alone where its region says so ([`plan_partial_groups`]).
    pub partial_groups: bool,
}

/// The index in [`MeshPlan::outputs`] of every mesh entry's `CullPrimitiveEXT`.
pub const CULLED: usize = 0;

impl MeshPlan {
    /// The index of an output equal to `o`, adding it when there is none.
    fn output(&mut self, o: Output) -> usize {
        match self.outputs.iter().position(|x| *x == o) {
            Some(i) => i,
            None => {
                self.outputs.push(o);
                self.outputs.len() - 1
            }
        }
    }

    /// The mesh entry's declared vertices and primitives and the locations its built-in outputs
    /// take at each (`StageInterface::mesh_outputs`): one each, and an array of clip distances one
    /// for each element, as Vulkan's location assignment rules give an array.
    pub fn output_shape(&self) -> Option<MeshOutputShape> {
        let shape = self.mesh?;
        let locations = |per_primitive: bool| {
            (self.outputs.iter())
                .filter(|o| {
                    o.per_primitive == per_primitive && matches!(o.kind, OutputKind::Builtin(_))
                })
                .map(|o| match o.element {
                    Element::Floats(n) => n,
                    Element::Num { .. } | Element::Bool => 1,
                })
                .sum::<u32>()
        };
        Some(MeshOutputShape {
            vertices: shape.vertices,
            primitives: shape.primitives,
            vertex_builtins: locations(false),
            primitive_builtins: locations(true),
        })
    }

    /// The index of builtin output `b`, if the plan has it.
    fn builtin(&self, b: crate::spv::BuiltIn) -> Option<usize> {
        self.outputs
            .iter()
            .position(|o| o.kind == OutputKind::Builtin(b))
    }
}

/// The lowering of one object or mesh operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshStrategy {
    /// `set_threadgroups_per_grid`: the grid is stored into the entry's grid variable.
    Grid,
    /// A per-vertex or per-primitive output's element written whole (position, point size,
    /// vertex or primitive data, culled, primitive id): the output's index in
    /// [`MeshPlan::outputs`].
    Element { output: usize },
    /// A `bool` of a vertex's or a primitive's data, of `lanes` lanes, held as `uint`s of 0 or 1.
    Bool { output: usize, lanes: u8 },
    /// `set_point_size` of a point mesh with a [`MeshPlan::point_clip`]: the vertex's size
    /// (`output`) and its element `index` of the clip distances (`clip`), which drops a point whose
    /// size is not greater than 0.
    PointSize {
        output: usize,
        clip: usize,
        index: u32,
    },
    /// `set_clip_distance(index, vertex, value)`: element `index` of the vertex's clip distances.
    ClipDistance { output: usize, count: u32 },
    /// `set_render_target_array_index` or `set_viewport_array_index`: the primitive's `Layer` or
    /// `ViewportIndex` builtin (`output`) holds the index where it is below the `u32` push field
    /// `count` and 0 where it is not, and its raw varying (`raw`) the index as written.
    TargetIndex {
        output: usize,
        raw: usize,
        count: PushField,
    },
    /// `set_index` (`lanes` 1) or `set_indices` (`lanes` 2 or 4).
    Indices { lanes: u32 },
    /// `set_primitive_count`.
    Count,
    /// A write to a field its function-constant predicate gates off: Metal's mesh type has no
    /// such field, and the write stores nothing.
    GatedOff,
    /// `set_primitive_id` where the pipeline's fragment function does not read it
    /// (`LoweringInputs::unread_primitive_id`): the entry has no `PrimitiveId`.
    Unread,
}

impl FamilyStrategy for MeshStrategy {
    fn name(&self, _: &crate::lower::select::FamilyPlans) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            MeshStrategy::Grid => "mesh.grid",
            MeshStrategy::Element { .. } => "mesh.element",
            MeshStrategy::Bool { .. } => "mesh.bool",
            MeshStrategy::PointSize { .. } => "mesh.point_size",
            MeshStrategy::ClipDistance { .. } => "mesh.clip_distance",
            MeshStrategy::TargetIndex { .. } => "mesh.target_index",
            MeshStrategy::Indices { lanes: 1 } => "mesh.index",
            MeshStrategy::Indices { .. } => "mesh.indices",
            MeshStrategy::Count => "mesh.count",
            MeshStrategy::GatedOff => "mesh.gated_off",
            MeshStrategy::Unread => "mesh.unread",
        })
    }

    fn words(&self) -> u32 {
        match self {
            MeshStrategy::GatedOff | MeshStrategy::Unread => 0,
            MeshStrategy::Grid | MeshStrategy::Count => 8,
            MeshStrategy::Element { .. } => 32,
            // The element's store and the select of its value.
            MeshStrategy::Bool { .. } => 40,
            // Two element stores and the select of the distance.
            MeshStrategy::PointSize { .. } => 80,
            MeshStrategy::ClipDistance { .. } => 40,
            // Two element stores, the push word's load, and the compare and select.
            MeshStrategy::TargetIndex { .. } => 88,
            MeshStrategy::Indices { lanes } => 48u32.saturating_mul(*lanes),
        }
    }

    fn yields_value(&self) -> bool {
        false
    }
}

/// The mesh output type of the entry's `air.mesh` parameter.
fn mesh_outputs<'e>(cx: &SelectCx<'e>) -> Option<&'e MeshOutputs> {
    cx.entry.ep.params.iter().find_map(|b| match &b.role {
        ParamRole::Mesh(m) => Some(&**m),
        _ => None,
    })
}

/// The features object and mesh functions need enabled with `VK_EXT_mesh_shader`, all of them for
/// either stage: `taskShader` and `meshShader` (a mesh render pipeline holds a mesh stage and may
/// hold an object stage), and `multiDrawIndirect`, which an object grid's pieces past the task
/// limits take (one multi-draw of host-written records).
pub const FEATURES: [VkFeature; 3] = [
    VkFeature::TaskShader,
    VkFeature::MeshShader,
    VkFeature::MultiDrawIndirect,
];

/// What profile `p` lacks of what an object (`TaskEXT`) or mesh (`MeshEXT`) entry needs enabled,
/// `VK_EXT_mesh_shader` and every one of [`FEATURES`], as the refusal names them.
fn missing_caps(p: &DeviceProfile) -> Vec<Capability> {
    let enabled = p.enabled();
    let mut missing = Vec::new();
    if !enabled.extensions.contains(&VkExtension::ExtMeshShader) {
        missing.push(Capability::Extension(VkExtension::ExtMeshShader));
    }
    for feature in FEATURES {
        if !enabled.features.contains(&feature) {
            missing.push(Capability::Feature(feature));
        }
    }
    missing
}

/// The bytes of the entry's payload (`air.payload`'s `air.arg_type_size`), if it has one.
pub fn payload_size(e: &Entry) -> Option<u64> {
    e.ep.params.iter().find_map(|b| match b.role {
        ParamRole::Payload { .. } => b.ty.size.map(u64::from),
        _ => None,
    })
}

/// The bytes the entry's payload arena holds, if it has a payload: its own ([`payload_size`]),
/// and an object or mesh function's at least its pipeline's (`LoweringInputs::object_payload`).
/// Metal sizes a pipeline's payload by the type its object function declares
/// (`payloadMemoryLength` 0), and a mesh function's read of its payload past the type it declares
/// itself reads the object function's within it (measured on the M3 Max under macOS 27.0.1); a
/// descriptor's `payloadMemoryLength` sizes the payload of both stages (Metal's header).
pub fn payload_extent(cx: &SelectCx<'_>) -> Option<u64> {
    let own = payload_size(cx.entry)?;
    let object = match cx.stage {
        Stage::Object | Stage::Mesh => cx.inputs.object_payload.map_or(0, u64::from),
        _ => 0,
    };
    Some(own.max(object))
}

/// The workgroup memory limit of the entry ([`stage_workgroup_limit`] of its stage and payload),
/// its wrapper's words with a line or triangle mesh's staged indices ([`staged_index_bytes`]).
pub fn workgroup_limit(cx: &SelectCx<'_>) -> WorkgroupLimit {
    let w = stage_workgroup_limit(cx.stage, cx.profile, payload_extent(cx));
    WorkgroupLimit {
        wrapper: w.wrapper.saturating_add(staged_index_bytes(cx)),
        ..w
    }
}

/// The bytes of the workgroup words a line or triangle mesh keeps its indices in (the module
/// docs): a `uint` per index of its `NP` primitives, and none for a point mesh or another stage.
fn staged_index_bytes(cx: &SelectCx<'_>) -> u64 {
    if cx.stage != Stage::Mesh {
        return 0;
    }
    let Some(out) = mesh_outputs(cx) else {
        return 0;
    };
    let k: u64 = match out.topology {
        MeshTopology::Point => return 0,
        MeshTopology::Line => 2,
        MeshTopology::Triangle => 3,
    };
    u64::from(out.max_primitives)
        .saturating_mul(k)
        .saturating_mul(4)
}

/// The workgroup memory limit of a `stage` entry on `profile` ([`arena::workgroup_limit`]), with
/// its payload arena's bytes where it has a payload of `payload` bytes (`arena::payload_bytes`):
/// an object or mesh entry's workgroup memory and payload share a limit. The consumer is to check
/// an object function's arena with the encoder's lengths against it
/// (`RuntimeFact::ObjectThreadgroupArena`).
pub fn stage_workgroup_limit(
    stage: Stage,
    profile: &DeviceProfile,
    payload: Option<u64>,
) -> WorkgroupLimit {
    let w = arena::workgroup_limit(stage, &profile.fields().limits);
    match payload {
        Some(size) => w.with_payload(arena::payload_bytes(size)),
        None => w,
    }
}

/// The check of a payload of `size` bytes: its arena within `maxTaskPayloadSize`, and, with the
/// wrapper's workgroup words, within the stage's limit on its workgroup memory and payload together
/// (the function's own workgroup memory joins that check where it is planned).
pub fn check_payload(cx: &SelectCx<'_>, size: u64) -> Result<(), Error> {
    let bytes = arena::payload_bytes(size);
    (cx.profile).within(Feature::MeshShading, VkLimit::MaxTaskPayloadSize, bytes)?;
    workgroup_limit(cx).check(0)
}

/// Plan an object or mesh function's threadgroups, and a kernel's partial threadgroups under
/// `LoweringInputs::partial_threadgroups`: it reads its region (`PushField::DispatchRegion`) and
/// answers Metal's threadgroup of each draw, the region's nominal size within its workgroup of the
/// stated maximum (`lower::dispatch`'s threadgroups at the stated maximum), and a partial
/// threadgroup of a `drawMeshThreads`, or of a `dispatchThreads`, as Metal runs it, with the
/// threads left (`lower::dispatch`'s partial threadgroups). Its invocations
/// past them return before the body where the body holds no workgroup barrier; where it holds
/// one, the body is walked predicated from its threadgroup's threads
/// (`simd::divergent::barriers`, `Predication::partial_groups`), so they walk to each barrier
/// without running anything else of it. A kernel's `[[stage_in]]` attributes are fetched at entry
/// after the returns, and a walked invocation's fetch reads a grid thread's element
/// (`lower::stage_io::stage_in`). A cooperative imageblock slice write (`texture::cooperative`) is
/// one of the walk's synchronizations: Metal's threads write the slice's cells among them, and
/// every invocation reaches its barrier. A tile function is refused the kernel's input,
/// `Unsupported{PartialThreadgroups, NotImplemented}` naming the structure
/// (`PartialThreadgroupsCause`). Called before the push fields are placed.
pub fn plan_partial_groups(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    match cx.stage {
        Stage::Object | Stage::Mesh => {}
        Stage::Kernel if cx.inputs.partial_threadgroups => {
            if crate::lower::access::tile::is_tile(cx) {
                let cause = PartialThreadgroupsCause::TileFunction;
                return Err(Unsupported::partial_threadgroups(cause).into());
            }
        }
        _ => return Ok(()),
    }
    cx.families.mesh.partial_groups = true;
    cx.push.insert(PushField::DispatchRegion);
    Ok(())
}

/// Plan the entry: an object or mesh function needs `VK_EXT_mesh_shader` and every one of
/// [`FEATURES`] enabled (`Unsupported{MeshShading}` naming the missing ones); a mesh function's
/// shape, its [`CULLED`] output, and its `PrimitiveId` but under
/// `LoweringInputs::unread_primitive_id`. Nothing for any other stage.
pub fn plan_entry(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    if !matches!(cx.stage, Stage::Object | Stage::Mesh) {
        return Ok(());
    }
    let missing = missing_caps(cx.profile);
    if !missing.is_empty() {
        return Err(Unsupported::needs_any_of(Feature::MeshShading, vec![missing]).into());
    }
    let payload = payload_extent(cx)
        .map(|size| u32::try_from(arena::payload_bytes(size)))
        .transpose()
        .map_err(|_| cx.invariant("a payload past a u32's bytes"))?;
    cx.families.mesh.payload = payload;
    if cx.stage != Stage::Mesh {
        return Ok(());
    }
    let Some(out) = mesh_outputs(cx) else {
        return Err(cx.invariant("a mesh function without its mesh parameter"));
    };
    let shape = MeshShape {
        vertices: out.max_vertices,
        primitives: out.max_primitives,
        topology: out.topology,
    };
    if shape.vertices == 0 || shape.primitives == 0 {
        return Err(cx.invariant("a mesh type without vertices or primitives"));
    }
    // `OutputVertices` and `OutputPrimitivesEXT` are the type's `NV` and `NP`, each within the
    // device's limit.
    for (limit, required) in [
        (VkLimit::MaxMeshOutputVertices, shape.vertices),
        (VkLimit::MaxMeshOutputPrimitives, shape.primitives),
    ] {
        (cx.profile).within(Feature::MeshShading, limit, u64::from(required))?;
    }
    let point_size = out
        .vertex
        .iter()
        .any(|f| matches!(f.role, MeshFieldRole::PointSize) && !f.gated_off);
    // The rasterizer reads a vertex's size for points alone: a line or triangle mesh's size draws
    // nothing, whatever the device's largest point.
    if point_size && shape.topology == MeshTopology::Point {
        crate::lower::stage_io::note_device_point_size(cx);
    }
    // Staged indices are the wrapper's workgroup words, held to the stage's limits whether or not
    // the function has threadgroup memory of its own (`Unsupported{ThreadgroupMemorySize}`).
    if staged_index_bytes(cx) > 0 {
        workgroup_limit(cx).check(0)?;
    }
    let point_clip = match point_size && shape.topology == MeshTopology::Point {
        true => point_clip(cx, out),
        false => None,
    };
    let plan = &mut cx.families.mesh;
    plan.point_clip = point_clip;
    plan.mesh = Some(shape);
    plan.unsized_points = shape.topology == MeshTopology::Point && !point_size;
    let culled = plan.output(Output {
        kind: OutputKind::Builtin(B::CullPrimitiveEXT),
        element: Element::Bool,
        per_primitive: true,
    });
    if culled != CULLED {
        return Err(cx.invariant("the mesh outputs were planned twice"));
    }
    if !cx.inputs.unread_primitive_id {
        plan.output(Output {
            kind: OutputKind::Builtin(B::PrimitiveId),
            element: uint(1),
            per_primitive: true,
        });
        contract(cx, StageBuiltin::PrimitiveId);
    }
    // A point mesh writes `PointSize` for each vertex: its own, or 1.0 where it draws nothing.
    if cx.families.mesh.unsized_points {
        size_output(cx);
    }
    Ok(())
}

fn uint(lanes: u8) -> Element {
    Element::Num {
        numeric: IoNumeric::Uint,
        lanes,
    }
}

/// The clip distances mesh type `out` declares, 0 without any or with them gated off.
fn own_clip_distances(out: &MeshOutputs) -> u32 {
    (out.vertex.iter())
        .find_map(|f| match f.role {
            MeshFieldRole::ClipDistance { array_size } if !f.gated_off => {
                Some(array_size.unwrap_or(1))
            }
            _ => None,
        })
        .unwrap_or(0)
}

/// [`MeshPlan::point_clip`] of a point mesh of type `out` whose vertices have a size.
fn point_clip(cx: &SelectCx<'_>, out: &MeshOutputs) -> Option<u32> {
    let above_zero = |size: Option<&Value>| {
        let Some(Value::Const(size)) = size else {
            return false;
        };
        match cx.entry.module.consts().get(*size).map(|c| &c.value) {
            Some(Const::Float(bits)) => f32::from_bits(*bits as u32) > 0.0,
            _ => false,
        }
    };
    let may_drop = cx.body.insts.iter().any(|(_, inst)| match &inst.kind {
        InstKind::Call(call) => {
            matches!(
                call.callee,
                Callee::Air {
                    op: AirIntrinsic::Mesh(MeshOp::PointSize),
                    ..
                }
            ) && !above_zero(call.args.get(2))
        }
        _ => false,
    });
    let p = cx.profile.fields();
    let own = own_clip_distances(out);
    (may_drop && p.fragment.clip_distance && own < p.limits.max_clip_distances).then_some(own)
}

/// The per-vertex clip distances of a mesh function whose type declares `own`, with the one that
/// drops a point ([`MeshPlan::point_clip`]) past them.
fn clip_output(cx: &mut SelectCx<'_>, own: u32) -> usize {
    let count = cx.families.mesh.point_clip.map_or(own, |at| at + 1);
    contract(cx, StageBuiltin::ClipDistance { count });
    cx.families.mesh.output(Output {
        kind: OutputKind::Builtin(B::ClipDistance),
        element: Element::Floats(count),
        per_primitive: false,
    })
}

/// The per-vertex `PointSize` output.
fn size_output(cx: &mut SelectCx<'_>) -> usize {
    contract(cx, StageBuiltin::PointSize { default: false });
    cx.families.mesh.output(Output {
        kind: OutputKind::Builtin(B::PointSize),
        element: Element::Num {
            numeric: IoNumeric::Float,
            lanes: 1,
        },
        per_primitive: false,
    })
}

/// List `b` among the stage interface's builtins.
fn contract(cx: &mut SelectCx<'_>, b: StageBuiltin) {
    let list = &mut cx.families.stage_io.interface.builtins;
    if !list.contains(&b) {
        list.push(b);
        list.sort();
    }
}

/// Plan a used handle parameter: an object function's mesh grid, or a mesh function's mesh.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    match (&b.role, cx.stage) {
        (ParamRole::MeshGridProperties, Stage::Object) | (ParamRole::Mesh(_), Stage::Mesh) => {
            Ok(())
        }
        _ => Err(cx.invariant("a mesh handle outside its stage")),
    }
}

/// The element of a user output of `ty`, a 32-bit interface value: floats held as `float`
/// (narrow ones widened), integers as `uint` (narrow ones zero-extended, a `bool` 0 or 1), as a
/// vertex function's
/// varyings are.
fn data_element(ty: NumTy) -> Result<(Element, IoType), Error> {
    let (numeric, bits) = match ty.elem {
        Elem::F16 => (IoNumeric::Float, 16),
        Elem::F32 => (IoNumeric::Float, 32),
        Elem::I1 => (IoNumeric::Uint, 1),
        Elem::I8 => (IoNumeric::Uint, 8),
        Elem::I16 => (IoNumeric::Uint, 16),
        Elem::I32 => (IoNumeric::Uint, 32),
        _ => return Err(not_lowered()),
    };
    let lanes = u8::try_from(ty.lanes)
        .ok()
        .filter(|l| (1..=4).contains(l))
        .ok_or_else(not_lowered)?;
    Ok((
        Element::Num { numeric, lanes },
        IoType {
            numeric,
            components: lanes,
            source_bits: bits,
            bfloat: false,
        },
    ))
}

/// The user output of the data field in slot `slot` of `fields` (a vertex's, or with
/// `per_primitive` a primitive's), written as `ty`; `None` for a field gated off.
fn data_output(
    cx: &mut SelectCx<'_>,
    fields: &[MeshField],
    slot: u32,
    ty: NumTy,
    per_primitive: bool,
) -> Result<Option<usize>, Error> {
    let field = fields.iter().find_map(|f| match &f.role {
        MeshFieldRole::VertexData { slot: s, key } if !per_primitive && *s == slot => {
            Some((key, f.gated_off))
        }
        MeshFieldRole::PrimitiveData { slot: s, key } if per_primitive && *s == slot => {
            Some((key, f.gated_off))
        }
        _ => None,
    });
    let Some((key, gated_off)) = field else {
        return Err(cx.invariant("a mesh data slot its type does not have"));
    };
    if gated_off {
        return Ok(None);
    }
    let (element, ty) = data_element(ty)?;
    let user = AirUserKey(key.0.clone());
    let vkey = VaryingKey::user(&key.0);
    let role = if per_primitive {
        IoRole::PrimitiveVarying { user }
    } else {
        IoRole::Varying {
            user,
            interpolation: None,
        }
    };
    let var = IoVariable {
        key: vkey.clone(),
        role,
        ty,
    };
    let list = &mut cx.families.stage_io.interface.outputs;
    // One key per output: a second, different write of the same key is not a Metal interface.
    if list.iter().any(|v| v.key == var.key && *v != var) {
        return Err(not_lowered());
    }
    if !list.contains(&var) {
        list.push(var);
    }
    Ok(Some(cx.families.mesh.output(Output {
        kind: OutputKind::User(vkey),
        element,
        per_primitive,
    })))
}

/// Whether the field of `fields` that `is` picks exists and its predicate gates it off.
fn gated_off(fields: &[MeshField], is: impl Fn(&MeshFieldRole) -> bool) -> bool {
    fields.iter().any(|f| is(&f.role) && f.gated_off)
}

/// A primitive's render target slice index or viewport index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetIndex {
    /// `[[render_target_array_index]]`.
    Layer,
    /// `[[viewport_array_index]]`.
    Viewport,
}

/// The strategy of a write of a primitive's render target slice index or viewport index: the
/// vertex function's rules, per primitive. `Layer` holds the index below the pass's length
/// (`PushField::RenderTargetArrayLength`) and 0 at or past it, where Metal renders the pass's first
/// layer; `ViewportIndex` holds it below the draw's viewport count (`PushField::ViewportCount`) and
/// 0 at or past it, where Metal draws through viewport 0. A mesh pipeline draws without multiview,
/// so `Layer` is written in every variant, and in a pass of one layer it holds 0. The raw
/// per-primitive varying holds the index as written, which Metal's fragment function reads.
fn target_index(cx: &mut SelectCx<'_>, which: TargetIndex) -> Result<MeshStrategy, Error> {
    let frag = cx.profile.fields().fragment;
    let (b, contracted, key, role, count) = match which {
        TargetIndex::Layer => {
            if !frag.output_layer {
                return Err(Unsupported::needs(
                    Feature::LayeredRendering,
                    Capability::Feature(VkFeature::ShaderOutputLayer),
                )
                .into());
            }
            (
                B::Layer,
                StageBuiltin::Layer,
                VaryingKey::render_target_array_index(),
                IoRole::RenderTargetArrayIndex,
                PushField::RenderTargetArrayLength,
            )
        }
        TargetIndex::Viewport => {
            if !frag.output_viewport_index {
                return Err(Unsupported::needs(
                    Feature::LayeredRendering,
                    Capability::Feature(VkFeature::ShaderOutputViewportIndex),
                )
                .into());
            }
            (
                B::ViewportIndex,
                StageBuiltin::ViewportIndex,
                VaryingKey::viewport_index(),
                IoRole::ViewportIndex,
                PushField::ViewportCount,
            )
        }
    };
    cx.push.insert(count);
    contract(cx, contracted);
    let output = cx.families.mesh.output(Output {
        kind: OutputKind::Builtin(b),
        element: uint(1),
        per_primitive: true,
    });
    let var = IoVariable {
        key: key.clone(),
        role,
        ty: IoType {
            numeric: IoNumeric::Uint,
            components: 1,
            source_bits: 32,
            bfloat: false,
        },
    };
    let list = &mut cx.families.stage_io.interface.outputs;
    if !list.contains(&var) {
        list.push(var);
    }
    let raw = cx.families.mesh.output(Output {
        kind: OutputKind::User(key),
        element: uint(1),
        per_primitive: true,
    });
    Ok(MeshStrategy::TargetIndex { output, raw, count })
}

/// Select the strategy of operation `inst`.
pub fn select(cx: &mut SelectCx<'_>, _at: InstId, inst: &Inst) -> Result<MeshStrategy, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Err(cx.invariant("a non-call routed to the mesh family"));
    };
    let Callee::Air {
        op: AirIntrinsic::Mesh(op),
        ..
    } = &call.callee
    else {
        return Err(cx.invariant("a call routed to the mesh family is no mesh operation"));
    };
    if *op == MeshOp::ThreadgroupsPerGrid {
        if cx.stage != Stage::Object {
            return Err(cx.invariant("a mesh grid outside an object function"));
        }
        let limits = &cx.profile.fields().limits.mesh;
        // Metal's own limits, within the device's mesh limits.
        cx.families.mesh.grid_limits = Some((
            limits
                .max_mesh_work_group_count
                .map(|axis| axis.min(METAL_MESH_GRID_AXIS)),
            limits
                .max_mesh_work_group_total_count
                .min(METAL_MESH_GRID_TOTAL),
        ));
        cx.families.mesh.object = true;
        return Ok(MeshStrategy::Grid);
    }
    let (Some(_), Some(out)) = (cx.families.mesh.mesh, mesh_outputs(cx)) else {
        return Err(cx.invariant("a mesh operation outside a mesh function"));
    };
    let builtin = |cx: &mut SelectCx<'_>, b, element, per_primitive| -> usize {
        cx.families.mesh.output(Output {
            kind: OutputKind::Builtin(b),
            element,
            per_primitive,
        })
    };
    let float = |lanes| Element::Num {
        numeric: IoNumeric::Float,
        lanes,
    };
    // A write to a field its predicate gates off stores nothing.
    let off = match op {
        MeshOp::Position => gated_off(&out.vertex, |r| matches!(r, MeshFieldRole::Position { .. })),
        MeshOp::PointSize => gated_off(&out.vertex, |r| matches!(r, MeshFieldRole::PointSize)),
        MeshOp::ClipDistance => gated_off(&out.vertex, |r| {
            matches!(r, MeshFieldRole::ClipDistance { .. })
        }),
        MeshOp::PrimitiveCulled => gated_off(&out.primitive, |r| {
            matches!(r, MeshFieldRole::PrimitiveCulled)
        }),
        MeshOp::PrimitiveId => {
            gated_off(&out.primitive, |r| matches!(r, MeshFieldRole::PrimitiveId))
        }
        MeshOp::RenderTargetArrayIndex(_) => gated_off(&out.primitive, |r| {
            matches!(r, MeshFieldRole::RenderTargetArrayIndex)
        }),
        MeshOp::ViewportArrayIndex(_) => gated_off(&out.primitive, |r| {
            matches!(r, MeshFieldRole::ViewportArrayIndex)
        }),
        _ => false,
    };
    if off {
        return Ok(MeshStrategy::GatedOff);
    }
    Ok(match op {
        MeshOp::ThreadgroupsPerGrid => return Err(cx.invariant("a grid past its arm")),
        MeshOp::Position => {
            let invariant = out
                .vertex
                .iter()
                .any(|f| matches!(f.role, MeshFieldRole::Position { invariant: true }));
            contract(cx, StageBuiltin::Position { invariant });
            MeshStrategy::Element {
                output: builtin(cx, B::Position, float(4), false),
            }
        }
        MeshOp::PointSize => {
            let output = size_output(cx);
            match cx.families.mesh.point_clip {
                Some(index) => MeshStrategy::PointSize {
                    output,
                    clip: clip_output(cx, own_clip_distances(out)),
                    index,
                },
                None => MeshStrategy::Element { output },
            }
        }
        MeshOp::ClipDistance => {
            let count = out.vertex.iter().find_map(|f| match f.role {
                MeshFieldRole::ClipDistance { array_size } => Some(array_size.unwrap_or(1)),
                _ => None,
            });
            let Some(count) = count.filter(|n| *n > 0) else {
                return Err(cx.invariant("a clip distance its vertex type does not have"));
            };
            if !cx.profile.fields().fragment.clip_distance {
                return Err(Unsupported::needs(
                    Feature::ClipDistance,
                    Capability::Feature(VkFeature::ShaderClipDistance),
                )
                .into());
            }
            cx.profile.within(
                Feature::ClipDistance,
                VkLimit::MaxClipDistances,
                u64::from(count),
            )?;
            MeshStrategy::ClipDistance {
                output: clip_output(cx, count),
                count,
            }
        }
        MeshOp::VertexData(ty) | MeshOp::PrimitiveData(ty) => {
            let per_primitive = matches!(op, MeshOp::PrimitiveData(_));
            let slot = call
                .args
                .get(1)
                .and_then(|v| u32::try_from(cx.entry.module.int(*v)?).ok());
            let Some(slot) = slot else {
                return Err(not_lowered());
            };
            let fields = if per_primitive {
                &out.primitive
            } else {
                &out.vertex
            };
            match data_output(cx, fields, slot, *ty, per_primitive)? {
                Some(output) if ty.elem == Elem::I1 => MeshStrategy::Bool {
                    output,
                    lanes: u8::try_from(ty.lanes).map_err(|_| not_lowered())?,
                },
                Some(output) => MeshStrategy::Element { output },
                None => MeshStrategy::GatedOff,
            }
        }
        MeshOp::Index => MeshStrategy::Indices { lanes: 1 },
        MeshOp::Indices(n @ (2 | 4)) => MeshStrategy::Indices { lanes: *n },
        MeshOp::Indices(_) => return Err(cx.invariant("an index vector of another length")),
        MeshOp::PrimitiveCulled => MeshStrategy::Element { output: CULLED },
        MeshOp::PrimitiveId => match cx.families.mesh.builtin(B::PrimitiveId) {
            Some(output) => MeshStrategy::Element { output },
            None => MeshStrategy::Unread,
        },
        MeshOp::RenderTargetArrayIndex(_) => target_index(cx, TargetIndex::Layer)?,
        MeshOp::ViewportArrayIndex(_) => target_index(cx, TargetIndex::Viewport)?,
        MeshOp::PrimitiveCount => MeshStrategy::Count,
    })
}

/// The family's module-scope objects.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    /// One global per [`MeshPlan::outputs`] entry.
    pub outputs: Vec<GlobalId>,
    /// The primitive indices (`PrimitivePoint/Line/TriangleIndicesEXT`).
    pub indices: Option<GlobalId>,
    /// The primitive count, a workgroup `uint`.
    pub count: Option<GlobalId>,
    /// The object function's mesh grid, a workgroup `uvec3`.
    pub grid: Option<GlobalId>,
    /// A line or triangle mesh's staged indices (the module docs): a workgroup `uint` per index,
    /// which the wrapper writes to the indices whole.
    pub staged: Option<GlobalId>,
}

/// `[elem; n]`, unstrided.
fn array(mb: &mut ModuleBuilder, elem: TypeId, n: u32) -> BResult<TypeId> {
    let u32_ = mb.uint_ty(32)?;
    let len = mb.scalar_const(u32_, u64::from(n))?;
    mb.ty(Type::Array {
        elem,
        len,
        stride: None,
    })
}

/// Declare the plan's grid, outputs, indices and count, and a mesh entry's execution modes.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let mp = &plan.families.mesh;
    let mut d = Declared::default();
    if mp.object {
        let u32_ = mb.uint_ty(32)?;
        let uvec3 = mb.ty(Type::Vector { elem: u32_, len: 3 })?;
        d.grid = Some(mb.plain_global(StorageClass::Workgroup, uvec3, None)?);
    }
    let Some(shape) = mp.mesh else {
        return Ok(d);
    };
    modes.push(ExecMode::OutputVertices { n: shape.vertices });
    modes.push(ExecMode::OutputPrimitives {
        n: shape.primitives,
    });
    modes.push(match shape.topology {
        MeshTopology::Point => ExecMode::OutputPoints,
        MeshTopology::Line => ExecMode::OutputLines,
        MeshTopology::Triangle => ExecMode::OutputTriangles,
    });
    for o in &mp.outputs {
        let n = if o.per_primitive {
            shape.primitives
        } else {
            shape.vertices
        };
        let elem = o.element.spirv_type(mb)?;
        let ty = array(mb, elem, n)?;
        let g = match &o.kind {
            OutputKind::Builtin(b) => mb.builtin(*b, IoDir::Output, ty)?,
            OutputKind::User(key) => {
                let deco = IoDecor {
                    packed: true,
                    ..IoDecor::default()
                };
                let g = mb.io(key.clone(), IoDir::Output, ty, deco)?;
                if o.per_primitive {
                    mb.per_primitive(g)?;
                }
                g
            }
        };
        d.outputs.push(g);
    }
    let invariant = plan
        .families
        .stage_io
        .interface
        .builtins
        .contains(&StageBuiltin::Position { invariant: true });
    if let (true, Some(i)) = (invariant, mp.builtin(B::Position)) {
        if let Some(g) = d.outputs.get(i) {
            mb.invariant(*g)?;
        }
    }
    let u32_ = mb.uint_ty(32)?;
    let (index, b) = match shape.topology {
        MeshTopology::Point => (u32_, B::PrimitivePointIndicesEXT),
        MeshTopology::Line => (
            mb.ty(Type::Vector { elem: u32_, len: 2 })?,
            B::PrimitiveLineIndicesEXT,
        ),
        MeshTopology::Triangle => (
            mb.ty(Type::Vector { elem: u32_, len: 3 })?,
            B::PrimitiveTriangleIndicesEXT,
        ),
    };
    let ty = array(mb, index, shape.primitives)?;
    d.indices = Some(mb.builtin(b, IoDir::Output, ty)?);
    d.count = Some(mb.plain_global(StorageClass::Workgroup, u32_, None)?);
    if shape.per_primitive() > 1 {
        let n = shape.primitives.saturating_mul(shape.per_primitive());
        let words = array(mb, u32_, n)?;
        d.staged = Some(mb.plain_global(StorageClass::Workgroup, words, None)?);
    }
    Ok(d)
}

/// The operands of call `id`.
fn call_args<'a>(cx: &EmitCx<'a>, id: InstId) -> Option<&'a [Value]> {
    let body: &'a crate::air::ir::Body = cx.body;
    match body.insts.get(id).map(|i| &i.kind) {
        Some(InstKind::Call(call)) => Some(&call.args),
        _ => None,
    }
}

/// The value of operand `i` of an operation's operands `args`.
fn arg(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    args: &[Value],
    i: usize,
) -> BResult<SValue> {
    let Some(v) = args.get(i).copied() else {
        return Err(cx.fail("a mesh operation without its operand"));
    };
    let Some(id) = cx.plan.values.id(v) else {
        return Err(cx.fail("a mesh operand out of range"));
    };
    cx.operand(fb, id)
}

/// The memory operands of a load or (`store`) a store of one of the wrapper's workgroup words
/// (the grid, the count, the staged indices), which other invocations read after a barrier: the
/// function's coherence of shared memory (`NonPrivatePointer` under the Vulkan model).
fn word_access(
    coherence: Coherence,
    fb: &mut FunctionBuilder<'_>,
    store: bool,
) -> BResult<MemAccess> {
    coherence.access(fb, MemAccess::default(), store)
}

/// Run `then` where `cond` holds.
fn when<'f, C>(
    fb: &mut FunctionBuilder<'_>,
    cx: &mut C,
    cond: SValue,
    then: impl FnOnce(&mut FunctionBuilder<'_>, &mut C) -> BResult<()> + 'f,
) -> BResult<()> {
    let arm: ArmFn<'f, C> = Box::new(move |fb, cx| {
        then(fb, cx)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(cx, cond, arm, None)?;
    Ok(())
}

/// Whether index `at` is a constant outside an array of `len` elements. Its store is left out: no
/// access chain may name such an element, not even under a test that never holds.
fn constant_outside(fb: &FunctionBuilder<'_>, at: SValue, len: u32) -> BResult<bool> {
    Ok(fb.const_scalar(at)?.is_some_and(|k| k >= u64::from(len)))
}

/// Store `value` at element `at` (and `inner`, a vector component or array element within it)
/// of output array `g` of `len` elements, where `at` is inside it.
fn store_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    g: GlobalId,
    len: u32,
    at: SValue,
    inner: Option<SValue>,
    value: SValue,
) -> BResult<()> {
    if constant_outside(fb, at, len)? {
        return Ok(());
    }
    let n = fb.u32_value(len)?;
    let inside = fb.binary(BinOp::ULessThan, at, n)?;
    when(fb, cx, inside, move |fb, _| {
        let base = fb.module().global_value(g)?;
        let ptr = match inner {
            Some(i) => fb.access_chain(base, &[at, i])?,
            None => fb.access_chain(base, &[at])?,
        };
        fb.store(ptr, value, MemAccess::default())
    })
}

/// Store `value` at element `at` (and `inner`, a vector component or array element within it)
/// of output `output`: its output array's element.
fn store_output(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    output: usize,
    at: SValue,
    inner: Option<SValue>,
    value: SValue,
) -> BResult<()> {
    let (g, len) = output_of(cx, output)?;
    store_element(cx, fb, g, len, at, inner, value)
}

/// The output array of `MeshPlan::outputs[output]` and its length.
fn output_of(cx: &mut EmitCx<'_>, output: usize) -> BResult<(GlobalId, u32)> {
    let mp = &cx.plan.families.mesh;
    let (Some(o), Some(g), Some(shape)) = (
        mp.outputs.get(output),
        cx.decl.families.mesh.outputs.get(output).copied(),
        mp.mesh,
    ) else {
        return Err(cx.fail("a mesh output that was not declared"));
    };
    let len = if o.per_primitive {
        shape.primitives
    } else {
        shape.vertices
    };
    Ok((g, len))
}

/// Store index `value` (a `u32`) at index `at` of the primitives' indices: a point mesh's
/// primitive, a line or triangle mesh's staged word (the module docs).
fn store_index(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: SValue,
    value: SValue,
) -> BResult<()> {
    let (Some(g), Some(shape)) = (cx.decl.families.mesh.indices, cx.plan.families.mesh.mesh) else {
        return Err(cx.fail("mesh indices that were not declared"));
    };
    let k = shape.per_primitive();
    let len = shape.primitives.saturating_mul(k);
    if k == 1 {
        return store_element(cx, fb, g, len, at, None, value);
    }
    let Some(w) = cx.decl.families.mesh.staged else {
        return Err(cx.fail("a line or triangle mesh without its staged indices"));
    };
    if constant_outside(fb, at, len)? {
        return Ok(());
    }
    // The index's own workgroup word, which the wrapper writes to the indices whole.
    let coherence = coherence(cx.plan);
    let n = fb.u32_value(len)?;
    let inside = fb.binary(BinOp::ULessThan, at, n)?;
    when(fb, cx, inside, move |fb, _| {
        let base = fb.module().global_value(w)?;
        let ptr = fb.access_chain(base, &[at])?;
        let access = word_access(coherence, fb, true)?;
        fb.store(ptr, value, access)
    })
}

/// Emit operation `id` under strategy `s`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    id: InstId,
    s: &MeshStrategy,
) -> BResult<()> {
    let Some(args) = call_args(cx, id) else {
        return Err(cx.fail(format!("{id:?} is not a mesh operation")));
    };
    match *s {
        MeshStrategy::GatedOff | MeshStrategy::Unread => Ok(()),
        MeshStrategy::Grid => {
            let Some(g) = cx.decl.families.mesh.grid else {
                return Err(cx.fail("a mesh grid that was not declared"));
            };
            let grid = arg(cx, fb, args, 1)?;
            let p = fb.module().global_value(g)?;
            let access = word_access(coherence(cx.plan), fb, true)?;
            fb.store(p, grid, access)
        }
        MeshStrategy::Count => {
            let Some(g) = cx.decl.families.mesh.count else {
                return Err(cx.fail("a primitive count that was not declared"));
            };
            let n = arg(cx, fb, args, 1)?;
            let p = fb.module().global_value(g)?;
            let access = word_access(coherence(cx.plan), fb, true)?;
            fb.store(p, n, access)
        }
        MeshStrategy::Element { output } => {
            // A data operation's slot precedes its vertex or primitive.
            let user = matches!(
                cx.plan.families.mesh.outputs.get(output).map(|o| &o.kind),
                Some(OutputKind::User(_))
            );
            let (at, value) = if user { (2, 3) } else { (1, 2) };
            let at = arg(cx, fb, args, at)?;
            let value = arg(cx, fb, args, value)?;
            let value = match cx.plan.families.mesh.outputs.get(output).map(|o| &o.kind) {
                Some(OutputKind::Builtin(B::PointSize)) => {
                    crate::lower::stage_io::metal_point_size(fb, value)?
                }
                _ => value,
            };
            store_output(cx, fb, output, at, None, value)
        }
        MeshStrategy::Bool { output, lanes } => {
            let at = arg(cx, fb, args, 2)?;
            let value = arg(cx, fb, args, 3)?;
            let form = Form {
                held: Held::Int {
                    bits: 32,
                    container: 32,
                },
                lanes,
            };
            let one = ops::splat(fb, form, 1)?;
            let zero = ops::splat(fb, form, 0)?;
            let value = fb.select(value, one, zero)?;
            store_output(cx, fb, output, at, None, value)
        }
        MeshStrategy::PointSize {
            output,
            clip,
            index,
        } => {
            let at = arg(cx, fb, args, 1)?;
            let size = arg(cx, fb, args, 2)?;
            let stored = crate::lower::stage_io::metal_point_size(fb, size)?;
            store_output(cx, fb, output, at, None, stored)?;
            let f32_ = fb.f32_ty()?;
            let zero = fb.scalar_value(f32_, 0)?;
            let outside = fb.scalar_value(f32_, u64::from((-1.0f32).to_bits()))?;
            let positive = fb.binary(BinOp::FOrdGreaterThan, size, zero)?;
            let distance = fb.select(positive, zero, outside)?;
            let index = fb.u32_value(index)?;
            store_output(cx, fb, clip, at, Some(index), distance)
        }
        MeshStrategy::ClipDistance { output, count } => {
            // A distance's index precedes its vertex.
            let index = arg(cx, fb, args, 1)?;
            let at = arg(cx, fb, args, 2)?;
            let value = arg(cx, fb, args, 3)?;
            if constant_outside(fb, index, count)? {
                return Ok(());
            }
            let n = fb.u32_value(count)?;
            let inside = fb.binary(BinOp::ULessThan, index, n)?;
            when(fb, cx, inside, move |fb, cx| {
                store_output(cx, fb, output, at, Some(index), value)
            })
        }
        MeshStrategy::TargetIndex { output, raw, count } => {
            let at = arg(cx, fb, args, 1)?;
            // The index, held zero-extended in its `u32` container.
            let value = arg(cx, fb, args, 2)?;
            let n = cx.push_field(fb, count)?;
            let below = fb.binary(BinOp::ULessThan, value, n)?;
            let zero = fb.u32_value(0)?;
            let selected = fb.select(below, value, zero)?;
            store_output(cx, fb, output, at, None, selected)?;
            store_output(cx, fb, raw, at, None, value)
        }
        MeshStrategy::Indices { lanes } => {
            let at = arg(cx, fb, args, 1)?;
            let value = arg(cx, fb, args, 2)?;
            if lanes == 1 {
                return store_index(cx, fb, at, value);
            }
            // `set_indices` writes at the index rounded down to a multiple of its length.
            let mask = fb.u32_value(!(lanes - 1))?;
            let first = fb.binary(BinOp::BitwiseAnd, at, mask)?;
            for j in 0..lanes {
                let lane = fb.composite_extract(value, &[j])?;
                let off = fb.u32_value(j)?;
                let at = fb.binary(BinOp::IAdd, first, off)?;
                store_index(cx, fb, at, lane)?;
            }
            Ok(())
        }
    }
}

/// The open block's workgroup barrier over threadgroup memory, which also orders the mesh
/// outputs' writes, as GLSL's `barrier()` in a mesh shader does.
pub(crate) fn barrier(cx: &EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let flags = MemFlags {
        threadgroup: true,
        ..Default::default()
    };
    let sem = semantics(flags, MemoryOrder::AcquireRelease, memory_model(cx.plan));
    fb.control_barrier(Scope::Workgroup, Scope::Workgroup, sem)
}

/// The mesh grid launched for grid `g`, which an object function set or a draw names: `g` where it
/// lies within the limits (`count` along each axis, `total` in all), and none past them. Those are Metal's limits on a mesh grid
/// (`bind::METAL_MESH_GRID_AXIS` along an axis, `bind::METAL_MESH_GRID_TOTAL` in all: past them
/// Metal launches no mesh threadgroup from the object threadgroup, measured on the M3 Max), held
/// within the device's mesh limits where the stages are native (`maxMeshWorkGroupCount` on each
/// axis, `maxMeshWorkGroupTotalCount` in all), which Vulkan requires of every grid a task shader
/// emits.
pub(crate) fn bounded_grid(
    fb: &mut FunctionBuilder<'_>,
    g: [SValue; 3],
    (count, total): ([u32; 3], u32),
) -> BResult<[SValue; 3]> {
    let one = fb.u32_value(1)?;
    let [x, y, z] = g;
    // `x·y ≤ total` as `x ≤ total / max(y, 1)`, then `x·y·z ≤ total` as `x·y ≤ total / max(z,
    // 1)`: the product compared wraps only where the first test fails.
    let total = fb.u32_value(total)?;
    let ny = fb.glsl(GlslOp::UMax, &[y, one])?;
    let room = fb.binary(BinOp::UDiv, total, ny)?;
    let mut all = fb.binary(BinOp::ULessThanEqual, x, room)?;
    let xy = fb.binary(BinOp::IMul, x, y)?;
    let nz = fb.glsl(GlslOp::UMax, &[z, one])?;
    let room = fb.binary(BinOp::UDiv, total, nz)?;
    let c = fb.binary(BinOp::ULessThanEqual, xy, room)?;
    all = fb.binary(BinOp::LogicalAnd, all, c)?;
    for (v, max) in g.into_iter().zip(count) {
        let max = fb.u32_value(max)?;
        let c = fb.binary(BinOp::ULessThanEqual, v, max)?;
        all = fb.binary(BinOp::LogicalAnd, all, c)?;
    }
    let zero = fb.u32_value(0)?;
    Ok([
        fb.select(all, x, zero)?,
        fb.select(all, y, zero)?,
        fb.select(all, z, zero)?,
    ])
}

/// A dispatch builtin the wrapper reads.
fn builtin(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, b: KernelBuiltin) -> BResult<SValue> {
    let decl: &crate::lower::emit::Declared = cx.decl;
    let Some(k) = decl.families.dispatch.kernel.as_ref() else {
        return Err(cx.fail("an object or mesh wrapper without its dispatch"));
    };
    k.value(fb, b, &mut |fb| {
        cx.push_field(fb, PushField::DispatchRegion)
    })
}

/// The builtins an entry wrapper reads (`dispatch::plan_kernel` derives them): its thread. Its
/// workgroup's invocations are the stated maximum's (`KernelDecl::running_threads`).
pub const BUILTINS: [KernelBuiltin; 1] = [KernelBuiltin::ThreadIndexInThreadgroup];

/// Whether the entry has a wrapper that reads [`BUILTINS`].
pub fn wraps(plan: &MeshPlan) -> bool {
    plan.object || plan.mesh.is_some()
}

/// The entry-wrapper hook: an object function's body between zeroing its grid and launching the
/// grid it stored, a mesh function's between initializing its outputs and culling the slots past
/// its count (the module docs); any other function's body is its entry. The body reads each
/// builtin input through a copy (`ModuleBuilder::copy_builtin_inputs`, which `lower::emit` starts
/// for such an entry), which the entry stores before anything else.
pub fn wrap_entry(cx: &mut EmitCx<'_>, mb: &mut ModuleBuilder, body: FuncId) -> BResult<FuncId> {
    let mp = &cx.plan.families.mesh;
    let (object, mesh) = (mp.object, mp.mesh);
    if !wraps(mp) {
        return Ok(body);
    }
    let copies = mb.end_input_copies();
    let void = mb.ty(Type::Void)?;
    let mut fb = mb.function(void)?;
    for (input, copy) in copies {
        let p = fb.module().global_value(input)?;
        let value = fb.load(p, MemAccess::default())?;
        let p = fb.module().global_value(copy)?;
        fb.store(p, value, MemAccess::default())?;
    }
    let lin = builtin(cx, &mut fb, KernelBuiltin::ThreadIndexInThreadgroup)?;
    let zero = fb.u32_value(0)?;
    let first = fb.binary(BinOp::IEqual, lin, zero)?;
    let coherence = coherence(cx.plan);
    if object {
        let Some(g) = cx.decl.families.mesh.grid else {
            return Err(cx.fail("an object wrapper without its grid"));
        };
        let u32_ = fb.uint_ty(32)?;
        let uvec3 = fb.module().ty(Type::Vector { elem: u32_, len: 3 })?;
        let none = fb.composite_construct(uvec3, &[zero, zero, zero])?;
        when(&mut fb, cx, first, move |fb, _| {
            let p = fb.module().global_value(g)?;
            let access = word_access(coherence, fb, true)?;
            fb.store(p, none, access)
        })?;
        barrier(cx, &mut fb)?;
        fb.call(body, &[])?;
        barrier(cx, &mut fb)?;
        let p = fb.module().global_value(g)?;
        let access = word_access(coherence, &mut fb, false)?;
        let grid = fb.load(p, access)?;
        let [x, y, z] = [0, 1, 2].map(|i| fb.composite_extract(grid, &[i]));
        let Some(limits) = mp.grid_limits else {
            return Err(cx.fail("an object wrapper without its grid limits"));
        };
        let [x, y, z] = bounded_grid(&mut fb, [x?, y?, z?], limits)?;
        let payload = cx.decl.families.access.local.payload.and_then(|d| d.global);
        fb.emit_mesh_tasks(x, y, z, payload)?;
        return fb.finish();
    }
    let Some(shape) = mesh else {
        return Err(cx.fail("a mesh wrapper without its shape"));
    };
    let d = &cx.decl.families.mesh;
    let (Some(indices), Some(count)) = (d.indices, d.count) else {
        return Err(cx.fail("a mesh wrapper without its indices or count"));
    };
    let culled = d.outputs.get(CULLED).copied();
    let ids = (cx.plan.families.mesh)
        .builtin(B::PrimitiveId)
        .and_then(|i| d.outputs.get(i).copied());
    let sizes = if cx.plan.families.mesh.unsized_points {
        let i = cx.plan.families.mesh.builtin(B::PointSize);
        i.and_then(|i| d.outputs.get(i).copied())
    } else {
        None
    };
    let Some(culled) = culled else {
        return Err(cx.fail("a mesh wrapper without its culled flags"));
    };
    // Every invocation of the workgroup runs the wrapper, those past Metal's threads at the stated
    // maximum too (`lower::dispatch`), so each takes every `N`-th slot, `N` the workgroup's.
    let threads = {
        let decl: &crate::lower::emit::Declared = cx.decl;
        let Some(k) = decl.families.dispatch.kernel.as_ref() else {
            return Err(cx.fail("a mesh wrapper without its dispatch"));
        };
        k.running_threads(&mut fb)?
    };
    let [tx, ty, tz] = [0, 1, 2].map(|i| fb.composite_extract(threads, &[i]));
    let txy = fb.binary(BinOp::IMul, tx?, ty?)?;
    let n = fb.binary(BinOp::IMul, txy, tz?)?;
    let nv = fb.u32_value(shape.vertices)?;
    let np = fb.u32_value(shape.primitives)?;
    fb.set_mesh_outputs(nv, np)?;
    let bool_ = fb.module().ty(Type::Bool)?;
    let (no, yes) = (fb.scalar_value(bool_, 0)?, fb.scalar_value(bool_, 1)?);
    let index_ty = match shape.per_primitive() {
        1 => fb.uint_ty(32)?,
        k => {
            let u32_ = fb.uint_ty(32)?;
            fb.module().ty(Type::Vector {
                elem: u32_,
                len: k as u8,
            })?
        }
    };
    let none = fb.module().constant(Constant::Null { ty: index_ty })?;
    let none = fb.module().const_value(none)?;
    // Staged indices are zeroed in their words and written to the indices after the body; a
    // point mesh's are zeroed in place.
    let staged = d.staged;
    let k = shape.per_primitive();
    let kk = fb.u32_value(k)?;
    fb.strided(cx, (lin, n), np, move |fb, _, p| {
        let unstaged = staged.is_none().then_some((indices, none));
        let ids = ids.map(|ids| (ids, p));
        for (g, v) in unstaged.into_iter().chain([(culled, no)]).chain(ids) {
            let base = fb.module().global_value(g)?;
            let ptr = fb.access_chain(base, &[p])?;
            fb.store(ptr, v, MemAccess::default())?;
        }
        if let Some(w) = staged {
            let at = fb.binary(BinOp::IMul, p, kk)?;
            for j in 0..k {
                let off = fb.u32_value(j)?;
                let at = fb.binary(BinOp::IAdd, at, off)?;
                let base = fb.module().global_value(w)?;
                let ptr = fb.access_chain(base, &[at])?;
                let access = word_access(coherence, fb, true)?;
                fb.store(ptr, zero, access)?;
            }
        }
        Ok(())
    })?;
    if let Some(g) = sizes {
        let f32_ = fb.f32_ty()?;
        let one = fb.scalar_value(f32_, u64::from(1f32.to_bits()))?;
        fb.strided(cx, (lin, n), nv, move |fb, _, v| {
            let base = fb.module().global_value(g)?;
            let ptr = fb.access_chain(base, &[v])?;
            fb.store(ptr, one, MemAccess::default())
        })?;
    }
    when(&mut fb, cx, first, move |fb, _| {
        let p = fb.module().global_value(count)?;
        let access = word_access(coherence, fb, true)?;
        fb.store(p, zero, access)
    })?;
    barrier(cx, &mut fb)?;
    fb.call(body, &[])?;
    barrier(cx, &mut fb)?;
    // A point mesh without point sizes draws nothing: every slot is past its count.
    let drawn = if cx.plan.families.mesh.unsized_points {
        zero
    } else {
        let p = fb.module().global_value(count)?;
        let access = word_access(coherence, &mut fb, false)?;
        fb.load(p, access)?
    };
    fb.strided(cx, (lin, n), np, move |fb, cx, p| {
        if let Some(w) = staged {
            // The primitive's staged indices, written whole.
            let at = fb.binary(BinOp::IMul, p, kk)?;
            let mut words = Vec::new();
            for j in 0..k {
                let off = fb.u32_value(j)?;
                let at = fb.binary(BinOp::IAdd, at, off)?;
                let base = fb.module().global_value(w)?;
                let ptr = fb.access_chain(base, &[at])?;
                let access = word_access(coherence, fb, false)?;
                words.push(fb.load(ptr, access)?);
            }
            let whole = fb.composite_construct(index_ty, &words)?;
            let base = fb.module().global_value(indices)?;
            let ptr = fb.access_chain(base, &[p])?;
            fb.store(ptr, whole, MemAccess::default())?;
        }
        let past = fb.binary(BinOp::UGreaterThanEqual, p, drawn)?;
        when(fb, cx, past, move |fb, _| {
            let base = fb.module().global_value(culled)?;
            let ptr = fb.access_chain(base, &[p])?;
            fb.store(ptr, yes, MemAccess::default())
        })
    })?;
    fb.ret(None)?;
    fb.finish()
}
