//! Metal's reflection of functions and pipelines: what each argument binds, in Metal's shape
//! (`MTLFunctionReflection`, `MTLComputePipelineReflection`, `MTLRenderPipelineReflection`,
//! `id<MTLBinding>` and its buffer, texture and threadgroup kinds, and the `MTLType` family that
//! describes a buffer's contents).
//!
//! [`Function::reflection`](crate::library::Function::reflection) answers for a library's
//! function, as `-[MTLLibrary reflectionForFunctionWithName:]` does,
//! [`Function::properties`](crate::library::Function::properties) and
//! [`Function::function_constants_dictionary`](crate::library::Function::function_constants_dictionary)
//! what `MTLFunction` states about it ([`FunctionProperties`] lists the rules), and each
//! pipeline
//! descriptor's `reflection` ([`ComputePipelineDescriptor::reflection`],
//! [`RenderPipelineDescriptor::reflection`], [`TileRenderPipelineDescriptor::reflection`]) for the
//! pipeline it describes, as the `reflection:` out-parameter of Metal's creation calls does. Every
//! answer comes from the functions'
//! AIR metadata and the descriptor, never from a guess: a binding whose shape Metal's answer has
//! not been measured for is refused (`Error::Unsupported` with [`Feature::Reflection`], naming the
//! argument's type).
//!
//! What Metal answers, measured on an M3 Max (macOS 26.7) and an M4 (macOS 27.0.1), identically,
//! over the fixtures in `validation/fixtures/public/reflection/` (their recorded answers are
//! `metal-answers.txt` there, which the tests compare against line for line):
//!
//! - **Presence.** A metallib function answers only when the library carries its reflection (the
//!   function's `RFLT` tag, which the compiler driver writes and `metallib` of `.air` files does
//!   not); otherwise Metal answers nil. A visible or an intersection function answers no bindings, and its
//!   user annotation.
//! - **Order.** Bindings come in the order the function declares its arguments. A library lists
//!   the ones function constants gate; a pipeline leaves out the ones its constants gate off. An
//!   argument the function never references is listed with [`Binding::is_used`] false.
//! - **Program scope.** A binding the program names at its own scope (`constant T *constant p
//!   [[buffer(n)]];`) is listed, used, behind the arguments of each function that reads it, itself
//!   or through a function it calls, by the names of
//!   their globals as the compiler writes them, also beside an argument of the same index; not
//!   where only a linked function reads it. A library lists none for a fragment function without a
//!   binding of its own, which its pipeline does.
//! - **Access.** A device buffer is read-write even when the function only reads or only writes
//!   it; a constant or `const` buffer is read-only. A texture read or sampled is read-only, one
//!   written is write-only, `read_write` is read-write. Samplers, function tables and
//!   acceleration structures are read-only; threadgroup memory is read-write. An imageblock, a
//!   tile function's implicit one and an explicit one in a tile function or a compute kernel, is
//!   an `Imageblock` binding at index 0, read-only, and a fragment function's imageblock data an
//!   `ImageblockData` binding at index 0, read-only.
//! - **Indices.** An argument's index is its `air.location_index`: a literal, also after
//!   arguments a function constant gates (Apple's compiler numbers implicit indices in declaration
//!   order whatever the constant). One a function constant computes (`[[buffer(base + 2)]]`) is
//!   answered by a pipeline from the specialized entry; a library's answer is refused, since
//!   Metal's states values the constant never gives (28, 4294967236 and 18 for `base`,
//!   `base + 2` and `base * 2`, on both chips).
//! - **Types.** A buffer's data type is `Struct` when its pointee is a struct (an atomic pointee is
//!   a struct with one member `__s`), else the pointee's scalar, vector or matrix type; a packed
//!   vector reports its unpacked type; `void` is data type `None` of size 0 and alignment 0 (4 in
//!   `constant`), and a type AIR does not name `None` of the size and alignment it states, for
//!   which Metal gives no answer; one it does not state is 0 likewise, and no size to bind by.
//!   Every buffer states itself as a pointer. A texture array argument (`array<texture2d<T>, N>`)
//!   has array length `N`; a `texture2d_array` has array length 1.
//! - **Argument buffers.** A member's argument index is its `[[id]]` (implicit ids count up in
//!   declaration order), relative to the struct that holds it; an array member's argument index
//!   stride is the number of ids one element takes. A pointer member's data size is its element's,
//!   and that of a reference to an array of a known length (`constant T (&)[4]`) the whole array's.
//!   An array's stride is its element size, except
//!   that a pipeline's answer gives an array of textures, samplers or pointers, or of structs
//!   that hold such resources alone, stride 0; an array of structs that hold a constant, of their
//!   own or in a struct they hold, keeps its element size. A render or compute pipeline state
//!   member is `RenderPipeline` or `ComputePipeline` data, a depth/stencil state member
//!   `DepthStencilState` data, a function table member `VisibleFunctionTable` or
//!   `IntersectionFunctionTable` data, and an acceleration structure member
//!   `InstanceAccelerationStructure` or `PrimitiveAccelerationStructure` data, an array of them
//!   strided as resources.
//! - **Descriptor buffers.** A pipeline's vertex descriptor (a compute pipeline's stage input
//!   descriptor) adds, before the function's bindings, one read-only buffer binding per buffer
//!   its attributes read, named `vertexBuffer.N` (`stageInBuffer.N`) with `N` counting from 0 in
//!   buffer index order: its index is the buffer index, its data size the layout's stride
//!   (`NSUIntegerMax` for a dynamic stride), its alignment 4, its data type `Struct` with no
//!   struct type, [`Binding::is_argument`] false, and [`Binding::is_used`] true exactly when one
//!   of its attributes is one the function reads: not one it declares and never reads, one a
//!   constant gates off, one it does not declare, or a post-tessellation function's control-point
//!   or patch input. A layout no attribute names is no binding. A set attribute whose buffer has
//!   no layout stops Metal at an assertion ("has no stride"), read or not and without API
//!   validation too: the crate's answer is the descriptor's error (`DescriptorError::VertexLayout`,
//!   `DescriptorError::StageInputLayout`).
//! - **Compiled stages.** A stage the compile layer already compiled (`StageSource::Compiled`)
//!   answers what its compile kept of the entry it compiled, the same as its function's stage.
//!
//! Not answered: tensor bindings and reference types (no tensor support). A tensor that a structure
//! of plain data holds answers `DataType::None`, as Metal's does.

mod derive;
mod function;
mod linked;
pub(crate) use linked::dropped_fragment_inputs;
mod live;
mod stitchable;
mod types;
pub(crate) use types::data_type as msl_data_type;

#[cfg(test)]
mod linked_tests;
#[cfg(test)]
mod tests;

pub(crate) use derive::{
    bindings, by_value, needs_resolution, read_attributes, specialization_decides_reads,
    specialized_reads, with_program_scope, Channel, UnspecializedReads,
};
pub(crate) use function::{
    entry_properties, intersection_properties, metallib_constants, metallib_properties,
    module_constants, visible_properties,
};
pub use function::{Attribute, FunctionConstant, FunctionProperties};
pub(crate) use stitchable::stitchable_reflection;
pub use stitchable::{
    StitchableArgument, StitchableKind, StitchableMember, StitchableReflection, StitchableType,
};

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::air;
use crate::budget::Meter;
use crate::error::{Error, Feature, Unsupported};
use crate::library::function::FunctionSource;
use crate::library::Function;
use crate::metal::{
    AttributeFormat, BindingAccess, BindingType, DataType, TextureType, VertexFormat,
};
use crate::pipeline::{
    ComputePipelineDescriptor, MeshPipelineDescriptor, RenderPipelineDescriptor, StageSource,
    TileRenderPipelineDescriptor,
};

/// `MTLFunctionReflection`: a function's bindings as its library answers them.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionReflection {
    bindings: Vec<Binding>,
    user_annotation: Option<String>,
}

impl FunctionReflection {
    /// `bindings`, in the order the function declares its arguments.
    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }

    /// `userAnnotation`: the string the function's `[[user_annotation("...")]]` passes
    /// (`air.user_annotation`), `None` (nil) for a function without one, as Metal answers on the
    /// M3 Max and the M4.
    pub fn user_annotation(&self) -> Option<&str> {
        self.user_annotation.as_deref()
    }
}

/// The reflection of function `f` from its AIR (whether its library carries one is the caller's
/// question): its entry's arguments and user annotation, and of a visible or an intersection
/// function, which is no stage, the annotation alone, as Metal answers (an M3 Max,
/// `reflection-linked-functions`).
pub(crate) fn function_reflection(
    f: &Function,
    m: &mut Meter,
) -> Result<FunctionReflection, Error> {
    let answer = |ep: &air::abi::EntryPoint, decoded: &air::Decoded, m: &mut Meter| {
        let structs = &decoded.abi.structs;
        let by_value = by_value(decoded, ep, m)?;
        let list = |ep| bindings(ep, structs, Channel::Library, &BTreeSet::new(), &by_value);
        let own = list(ep)?;
        // The library lists what a fragment function reads at program scope only behind a binding
        // of its own.
        let alone = matches!(ep.stage, air::abi::Stage::Fragment { .. }) && own.is_empty();
        let bindings = if alone || decoded.abi.global_bindings.is_empty() {
            own
        } else {
            let ep = Cow::Borrowed(ep);
            list(&*with_program_scope(ep, &decoded.module, &decoded.abi, m)?)?
        };
        Ok(FunctionReflection {
            bindings,
            user_annotation: ep.user_annotation.as_ref().map(ToString::to_string),
        })
    };
    let linked = crate::pipeline::compile::guarded(|| f.linked_annotation(m))?;
    if let Some(user_annotation) = linked {
        return Ok(FunctionReflection {
            bindings: Vec::new(),
            user_annotation,
        });
    }
    crate::pipeline::compile::guarded(|| match f.source()? {
        FunctionSource::Visible => Err(crate::error::invariant(
            "a visible function reflected as a stage",
        )),
        FunctionSource::Module { bitcode, index } => {
            let decoded = air::decode(bitcode, m)?;
            let ep = decoded
                .abi
                .entries
                .get(index as usize)
                .ok_or_else(|| crate::error::invariant("a library entry outside its module"))?;
            answer(ep, &decoded, m)
        }
        FunctionSource::Metallib(lf) => {
            let mut decoded = air::decode(lf.bitcode, m)?;
            decoded.abi.check_container(&decoded.module, &lf, m)?;
            let ep = air::canon::select(&decoded.module, &decoded.abi, lf.name)?;
            answer(ep, &decoded, m)
        }
    })
}

/// `MTLComputePipelineReflection`: a compute pipeline's bindings.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComputePipelineReflection {
    bindings: Vec<Binding>,
}

impl ComputePipelineReflection {
    /// `bindings`: the stage input descriptor's buffers first, then the kernel's arguments in
    /// declaration order.
    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }
}

/// `MTLRenderPipelineReflection`: a render pipeline's bindings, per stage. A stage the pipeline
/// does not have has none.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RenderPipelineReflection {
    pub(crate) vertex: Vec<Binding>,
    pub(crate) fragment: Vec<Binding>,
    pub(crate) tile: Vec<Binding>,
    pub(crate) object: Vec<Binding>,
    pub(crate) mesh: Vec<Binding>,
}

impl RenderPipelineReflection {
    /// `vertexBindings`: the vertex descriptor's buffers first, then the vertex function's
    /// arguments.
    pub fn vertex_bindings(&self) -> &[Binding] {
        &self.vertex
    }

    /// `fragmentBindings`.
    pub fn fragment_bindings(&self) -> &[Binding] {
        &self.fragment
    }

    /// `tileBindings`.
    pub fn tile_bindings(&self) -> &[Binding] {
        &self.tile
    }

    /// `objectBindings`: a mesh pipeline's object function's arguments; none for a pipeline
    /// without an object stage.
    pub fn object_bindings(&self) -> &[Binding] {
        &self.object
    }

    /// `meshBindings`: a mesh pipeline's mesh function's arguments; none for a pipeline without
    /// a mesh stage.
    pub fn mesh_bindings(&self) -> &[Binding] {
        &self.mesh
    }
}

/// What a pipeline's reflection takes of one stage: its bindings, and the attribute indices its
/// entry reads (`[[attribute(n)]]`), which decide whether a descriptor's buffer is used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StageReflection {
    pub bindings: Vec<Binding>,
    pub attributes: BTreeSet<u32>,
}

/// The reflection of stage `source` in a pipeline, its calls nesting `depth` deep through visible
/// functions. A stage the compile layer already compiled answers what its compile kept, from the
/// entry it compiled (`FunctionArtifact::reflection`); one whose answer was unmeasured kept none
/// and is refused (its library function's reflection names the binding).
fn stage(source: &StageSource, depth: u32, m: &mut Meter) -> Result<StageReflection, Error> {
    kernel_stage(source, depth, false, m)
}

/// [`stage`], a kernel of a compute pipeline of OpenCL mode where `open_cl_mode`
/// (`ComputePipelineDescriptor::open_cl_mode_enabled`).
fn kernel_stage(
    source: &StageSource,
    depth: u32,
    open_cl_mode: bool,
    m: &mut Meter,
) -> Result<StageReflection, Error> {
    match source {
        StageSource::Function(fd) => {
            crate::pipeline::compile::stage_reflection(fd, depth, open_cl_mode, m)
        }
        StageSource::Compiled(c) => {
            c.artifact().reflection.clone().ok_or_else(|| {
                Error::Unsupported(Unsupported::not_implemented(Feature::Reflection))
            })
        }
    }
}

/// The buffers a vertex or stage input descriptor adds before a stage's own bindings, named
/// `<prefix>.N`: one per buffer a set attribute (`(attribute index, buffer index)` in
/// `attributes`; the caller leaves out those of format `Invalid`, whose buffers Metal's
/// reflection does not list) reads, in buffer index order, its data size its layout's stride
/// (`strides`, by buffer index; `None` for a dynamic stride, whose data size is `u64::MAX`, Metal's
/// `NSUIntegerMax`), used when one of its attributes is one the stage reads (`read`). The caller
/// has checked the layouts (`check_layouts`): Metal stops at an assertion where a set attribute's
/// buffer "has no stride", whether the stage reads the attribute or not, without API validation
/// too.
fn descriptor_buffers(
    prefix: &str,
    attributes: impl IntoIterator<Item = (u32, u32)>,
    strides: &BTreeMap<u32, Option<u32>>,
    read: &BTreeSet<u32>,
) -> Vec<Binding> {
    let mut used: BTreeMap<u32, bool> = BTreeMap::new();
    for (attribute, buffer) in attributes {
        *used.entry(buffer).or_default() |= read.contains(&attribute);
    }
    let mut out = Vec::with_capacity(used.len());
    for (n, (index, used)) in used.into_iter().enumerate() {
        // Every buffer has a layout (checked), so `None` is a dynamic stride.
        let stride = strides
            .get(&index)
            .copied()
            .flatten()
            .map_or(u64::MAX, u64::from);
        let pointer = PointerBody {
            element_type: DataType::Struct,
            access: BindingAccess::ReadOnly,
            alignment: 4,
            data_size: stride,
            element_is_argument_buffer: false,
            element: TypeDetail::Plain,
        };
        let buffer = BufferBinding::new(
            4,
            stride,
            false,
            false,
            DataType::Struct,
            pointer,
            Vec::new(),
        );
        out.push(Binding::new(
            format!("{prefix}.{n}"),
            BindingType::Buffer,
            BindingAccess::ReadOnly,
            index,
            used,
            false,
            BindingKind::Buffer(buffer),
        ));
    }
    out
}

impl ComputePipelineDescriptor {
    /// The reflection of the pipeline this descriptor describes, as the `reflection:`
    /// out-parameter of `newComputePipelineStateWithDescriptor:options:reflection:error:` answers
    /// it (the rules are [`reflection`](crate::reflection)'s): the stage input descriptor's
    /// buffers, then the kernel's arguments, of the entry the kernel's constants specialize where
    /// they decide one; in OpenCL mode ([`open_cl_mode_enabled`](Self::open_cl_mode_enabled)) each
    /// buffer-indexed argument 3 past its index, then the three hidden buffers. It decodes the kernel's AIR under `budget`; a kernel the compile layer
    /// already compiled (`StageSource::Compiled`) answers what its compile kept of the same entry,
    /// decoding nothing.
    ///
    /// Refused: an argument whose answer Metal's has not been measured for (`Unsupported` with
    /// `Feature::Reflection`), a stage input attribute whose buffer has no layout
    /// (`InvalidDescriptor(StageInputLayout)`, where Metal stops at an assertion), and the
    /// decode's and specialization's own errors.
    pub fn reflection(&self, budget: &crate::Budget) -> Result<ComputePipelineReflection, Error> {
        let mut m = Meter::new(budget);
        let kernel = kernel_stage(
            &self.kernel,
            self.max_call_stack_depth,
            self.open_cl_mode_enabled,
            &mut m,
        )?;
        let mut bindings = match &self.stage_input {
            Some(s) => {
                s.check_layouts()?;
                descriptor_buffers(
                    "stageInBuffer",
                    s.attributes
                        .iter()
                        .filter(|(_, a)| a.format != AttributeFormat::Invalid)
                        .map(|(&i, a)| (i, a.buffer_index)),
                    &s.layouts.iter().map(|(&b, l)| (b, l.stride)).collect(),
                    &kernel.attributes,
                )
            }
            None => Vec::new(),
        };
        bindings.extend(kernel.bindings);
        Ok(ComputePipelineReflection { bindings })
    }
}

impl RenderPipelineDescriptor {
    /// The reflection of the drawing pipeline this descriptor describes, as the `reflection:`
    /// out-parameter of `newRenderPipelineStateWithDescriptor:options:reflection:error:` answers
    /// it: the vertex descriptor's buffers, then the vertex function's arguments, and the fragment
    /// function's, each of the entry its constants specialize where they decide one. It decodes the
    /// functions' AIR under `budget`. Refused as [`ComputePipelineDescriptor::reflection`] refuses,
    /// a vertex attribute whose buffer has no layout as `InvalidDescriptor(VertexLayout)`.
    pub fn reflection(&self, budget: &crate::Budget) -> Result<RenderPipelineReflection, Error> {
        let mut m = Meter::new(budget);
        let vertex_stage = stage(&self.vertex, self.max_vertex_call_stack_depth, &mut m)?;
        let mut vertex = match &self.vertex_descriptor {
            Some(d) => {
                d.check_layouts()?;
                descriptor_buffers(
                    "vertexBuffer",
                    d.attributes
                        .iter()
                        .filter(|(_, a)| a.format != VertexFormat::Invalid)
                        .map(|(&i, a)| (i, a.buffer_index)),
                    &d.layouts.iter().map(|(&b, l)| (b, l.stride)).collect(),
                    &vertex_stage.attributes,
                )
            }
            None => Vec::new(),
        };
        vertex.extend(vertex_stage.bindings);
        let fragment = match &self.fragment {
            Some(f) => stage(f, self.max_fragment_call_stack_depth, &mut m)?.bindings,
            None => Vec::new(),
        };
        Ok(RenderPipelineReflection {
            vertex,
            fragment,
            ..RenderPipelineReflection::default()
        })
    }
}

impl MeshPipelineDescriptor {
    /// The reflection of the mesh pipeline this descriptor describes, as the `reflection:`
    /// out-parameter of `newRenderPipelineStateWithMeshDescriptor:options:reflection:error:`
    /// answers it: the object function's arguments where it has one, the mesh function's, and the
    /// fragment function's where it rasterizes, an object or mesh function's payload among them;
    /// none for the vertex and tile stages. Each stage is the entry its constants specialize where
    /// they decide one, its calls nesting Metal's default depth of 1, as
    /// `Device::compile_mesh_pipeline` compiles it. It decodes the functions' AIR under `budget`.
    /// Refused as [`ComputePipelineDescriptor::reflection`] refuses.
    pub fn reflection(&self, budget: &crate::Budget) -> Result<RenderPipelineReflection, Error> {
        let mut m = Meter::new(budget);
        let object = match &self.object {
            Some(o) => stage(o, 1, &mut m)?.bindings,
            None => Vec::new(),
        };
        let mesh = stage(&self.mesh, 1, &mut m)?.bindings;
        let fragment = match &self.fragment {
            Some(f) => stage(f, 1, &mut m)?.bindings,
            None => Vec::new(),
        };
        Ok(RenderPipelineReflection {
            fragment,
            object,
            mesh,
            ..RenderPipelineReflection::default()
        })
    }
}

impl TileRenderPipelineDescriptor {
    /// The reflection of the tile pipeline this descriptor describes, as the `reflection:`
    /// out-parameter of `newRenderPipelineStateWithTileDescriptor:options:reflection:error:`
    /// answers it: the tile function's arguments, a tile function's implicit imageblock among them.
    /// It decodes the function's AIR under `budget`. Refused as
    /// [`ComputePipelineDescriptor::reflection`] refuses.
    pub fn reflection(&self, budget: &crate::Budget) -> Result<RenderPipelineReflection, Error> {
        let mut m = Meter::new(budget);
        let tile = stage(&self.tile, self.max_call_stack_depth, &mut m)?.bindings;
        Ok(RenderPipelineReflection {
            tile,
            ..RenderPipelineReflection::default()
        })
    }
}

/// `id<MTLBinding>`: one argument a function or pipeline binds, with the fields of the kind it
/// conforms to ([`Binding::buffer`], [`Binding::threadgroup`], [`Binding::texture`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Binding {
    pub(crate) name: String,
    pub(crate) binding_type: BindingType,
    pub(crate) access: BindingAccess,
    pub(crate) index: u32,
    pub(crate) used: bool,
    pub(crate) argument: bool,
    pub(crate) kind: BindingKind,
}

/// The kind-specific fields of a binding (the protocol it conforms to beyond `MTLBinding`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum BindingKind {
    /// `MTLBinding` alone: a sampler, a function table, an acceleration structure, an
    /// imageblock.
    Plain,
    Buffer(BufferBinding),
    Threadgroup(ThreadgroupBinding),
    Texture(TextureBinding),
    ObjectPayload(ObjectPayloadBinding),
}

impl Binding {
    pub(crate) fn new(
        name: String,
        binding_type: BindingType,
        access: BindingAccess,
        index: u32,
        used: bool,
        argument: bool,
        kind: BindingKind,
    ) -> Binding {
        Binding {
            name,
            binding_type,
            access,
            index,
            used,
            argument,
            kind,
        }
    }

    /// `name`: the argument's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `type`.
    pub fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    /// `access`.
    pub fn access(&self) -> BindingAccess {
        self.access
    }

    /// `index`: the argument table index.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// `isUsed`: whether the function references the argument.
    pub fn is_used(&self) -> bool {
        self.used
    }

    /// `isArgument`: whether the function declares the binding as an argument.
    pub fn is_argument(&self) -> bool {
        self.argument
    }

    /// The `MTLBufferBinding` fields, for a buffer.
    pub fn buffer(&self) -> Option<&BufferBinding> {
        match &self.kind {
            BindingKind::Buffer(b) => Some(b),
            _ => None,
        }
    }

    /// The `MTLThreadgroupBinding` fields, for threadgroup memory.
    pub fn threadgroup(&self) -> Option<&ThreadgroupBinding> {
        match &self.kind {
            BindingKind::Threadgroup(t) => Some(t),
            _ => None,
        }
    }

    /// The `MTLTextureBinding` fields, for a texture.
    pub fn texture(&self) -> Option<&TextureBinding> {
        match &self.kind {
            BindingKind::Texture(t) => Some(t),
            _ => None,
        }
    }

    /// The `MTLObjectPayloadBinding` fields, for an object or mesh function's payload.
    pub fn object_payload(&self) -> Option<&ObjectPayloadBinding> {
        match &self.kind {
            BindingKind::ObjectPayload(p) => Some(p),
            _ => None,
        }
    }
}

/// `MTLObjectPayloadBinding`'s fields: an object function's payload, which it writes and the mesh
/// functions it launches read (`[[payload]]`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ObjectPayloadBinding {
    pub(crate) alignment: u64,
    pub(crate) data_size: u64,
}

impl ObjectPayloadBinding {
    pub(crate) fn new(alignment: u64, data_size: u64) -> ObjectPayloadBinding {
        ObjectPayloadBinding {
            alignment,
            data_size,
        }
    }

    /// `objectPayloadAlignment`: the payload type's alignment.
    pub fn object_payload_alignment(&self) -> u64 {
        self.alignment
    }

    /// `objectPayloadDataSize`: the payload type's size.
    pub fn object_payload_data_size(&self) -> u64 {
        self.data_size
    }
}

/// `MTLBufferBinding`'s fields, and the struct types its pointer reaches.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BufferBinding {
    pub(crate) alignment: u64,
    pub(crate) data_size: u64,
    pub(crate) constant: bool,
    pub(crate) by_value: bool,
    pub(crate) data_type: DataType,
    pub(crate) pointer: PointerBody,
    pub(crate) structs: Vec<StructBody>,
}

impl BufferBinding {
    pub(crate) fn new(
        alignment: u64,
        data_size: u64,
        constant: bool,
        by_value: bool,
        data_type: DataType,
        pointer: PointerBody,
        structs: Vec<StructBody>,
    ) -> BufferBinding {
        BufferBinding {
            alignment,
            data_size,
            constant,
            by_value,
            data_type,
            pointer,
            structs,
        }
    }

    /// `bufferAlignment`: the pointee's alignment. 0 (4 of a `constant` buffer) of a `void` buffer,
    /// and where AIR states none, as Apple's OpenGL front end leaves it out.
    pub fn buffer_alignment(&self) -> u64 {
        self.alignment
    }

    /// `bufferDataSize`: the pointee's size. 0 of a `void` buffer, and where AIR states none, as
    /// Apple's OpenGL front end leaves it out: nothing then says how long the buffer has to be, so
    /// 0 is no length to bind it by.
    pub fn buffer_data_size(&self) -> u64 {
        self.data_size
    }

    /// Whether AIR puts this buffer in the constant address space. This includes arguments
    /// passed by value. Use [`Self::is_by_value`] to distinguish those from constant pointers.
    /// A read-only device pointer still belongs to the device address space. The implicit
    /// buffers in vertex and stage input descriptors return false.
    ///
    /// On an M4, an OpenCL value's pointer reports `isConstantBuffer` (Apple SPI) as false on the
    /// original function and true on the pipeline. This method reports AIR's address space in both
    /// cases.
    pub fn is_constant(&self) -> bool {
        self.constant
    }

    /// No Metal counterpart: whether the kernel takes this argument by value. Apple's OpenCL
    /// compiler describes a scalar, vector or structure parameter with the `air.constant` role. A
    /// Metal kernel's `constant T &` parameter refers to a buffer and returns false here.
    pub fn is_by_value(&self) -> bool {
        self.by_value
    }

    /// `bufferDataType`.
    pub fn buffer_data_type(&self) -> DataType {
        self.data_type
    }

    /// `bufferStructType`: the pointee's members, when it is a struct.
    pub fn buffer_struct_type(&self) -> Option<StructType<'_>> {
        self.walk().struct_type(&self.pointer.element)
    }

    /// `bufferPointerType`: the buffer as a pointer (every buffer the function declares has one).
    pub fn buffer_pointer_type(&self) -> Option<PointerType<'_>> {
        Some(PointerType {
            walk: self.walk(),
            body: &self.pointer,
        })
    }

    fn walk(&self) -> Walk<'_> {
        Walk {
            structs: &self.structs,
            through: Vec::new(),
        }
    }
}

/// `MTLThreadgroupBinding`'s fields.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThreadgroupBinding {
    pub(crate) alignment: u64,
    pub(crate) data_size: u64,
}

impl ThreadgroupBinding {
    pub(crate) fn new(alignment: u64, data_size: u64) -> ThreadgroupBinding {
        ThreadgroupBinding {
            alignment,
            data_size,
        }
    }

    /// `threadgroupMemoryAlignment`: the element's alignment, 0 where AIR states none.
    pub fn threadgroup_memory_alignment(&self) -> u64 {
        self.alignment
    }

    /// `threadgroupMemoryDataSize`: the element's size, 0 where AIR states none: no length to set the
    /// memory to.
    pub fn threadgroup_memory_data_size(&self) -> u64 {
        self.data_size
    }
}

/// `MTLTextureBinding`'s fields.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureBinding {
    pub(crate) texture_type: TextureType,
    pub(crate) data_type: DataType,
    pub(crate) depth: bool,
    pub(crate) array_length: u32,
}

impl TextureBinding {
    pub(crate) fn new(
        texture_type: TextureType,
        data_type: DataType,
        depth: bool,
        array_length: u32,
    ) -> TextureBinding {
        TextureBinding {
            texture_type,
            data_type,
            depth,
            array_length,
        }
    }

    /// `textureType`.
    pub fn texture_type(&self) -> TextureType {
        self.texture_type
    }

    /// `textureDataType`: the component type the texture is declared with.
    pub fn texture_data_type(&self) -> DataType {
        self.data_type
    }

    /// `isDepthTexture`.
    pub fn is_depth_texture(&self) -> bool {
        self.depth
    }

    /// `arrayLength`: `N` for `array<texture2d<T>, N>`, else 1.
    pub fn array_length(&self) -> u32 {
        self.array_length
    }
}

/// A struct type of a buffer binding. The binding holds one of each struct its pointer reaches,
/// and a type names one by its place among them, so a struct that points to its own type (a list,
/// a tree) is one entry, which its own member names.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct StructBody {
    pub(crate) members: Vec<MemberBody>,
}

/// What a [`StructMember`] states.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct MemberBody {
    pub(crate) name: String,
    pub(crate) offset: u64,
    pub(crate) data_type: DataType,
    pub(crate) argument_index: u32,
    pub(crate) detail: TypeDetail,
}

/// What an [`ArrayType`] states.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ArrayBody {
    pub(crate) element_type: DataType,
    pub(crate) array_length: u32,
    pub(crate) stride: u64,
    pub(crate) argument_index_stride: u32,
    pub(crate) element: TypeDetail,
}

/// What a [`PointerType`] states.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct PointerBody {
    pub(crate) element_type: DataType,
    pub(crate) access: BindingAccess,
    pub(crate) alignment: u64,
    pub(crate) data_size: u64,
    pub(crate) element_is_argument_buffer: bool,
    pub(crate) element: TypeDetail,
}

/// What a struct member, an array's element or a pointer's is beyond its data type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum TypeDetail {
    Plain,
    /// The binding's struct at this place.
    Struct(u32),
    Array(Box<ArrayBody>),
    TextureReference(TextureReferenceType),
    Pointer(Box<PointerBody>),
}

/// Where a walk of a binding's types stands: the binding's structs, and the places of the ones it
/// came through, each once, the innermost last. A step to a struct it came through goes back to
/// it, so the walk never holds more places than the binding has structs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Walk<'a> {
    structs: &'a [StructBody],
    through: Vec<u32>,
}

impl<'a> Walk<'a> {
    fn came_through(&self, element: &TypeDetail) -> bool {
        matches!(element, TypeDetail::Struct(at) if self.through.contains(at))
    }

    fn struct_type(&self, detail: &TypeDetail) -> Option<StructType<'a>> {
        let TypeDetail::Struct(at) = detail else {
            return None;
        };
        let body = self.structs.get(*at as usize)?;
        let mut through: Vec<u32> = (self.through.iter().copied())
            .take_while(|before| before != at)
            .collect();
        through.push(*at);
        let walk = Walk {
            structs: self.structs,
            through,
        };
        Some(StructType { walk, body })
    }

    fn array_type(&self, detail: &'a TypeDetail) -> Option<ArrayType<'a>> {
        let TypeDetail::Array(body) = detail else {
            return None;
        };
        let walk = self.clone();
        Some(ArrayType { walk, body })
    }

    fn pointer_type(&self, detail: &'a TypeDetail) -> Option<PointerType<'a>> {
        let TypeDetail::Pointer(body) = detail else {
            return None;
        };
        let walk = self.clone();
        Some(PointerType { walk, body })
    }
}

impl TypeDetail {
    fn texture_reference_type(&self) -> Option<&TextureReferenceType> {
        match self {
            TypeDetail::TextureReference(t) => Some(t),
            _ => None,
        }
    }
}

/// `MTLStructType`: a struct's members in declaration order.
///
/// It borrows its [`BufferBinding`], as every type below it does. A struct that points to its own
/// type, or to one that leads back to it, answers at every depth, as Metal's does, so a walk that
/// follows [`PointerType::element_struct_type`] sets its own depth.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructType<'a> {
    walk: Walk<'a>,
    body: &'a StructBody,
}

impl<'a> StructType<'a> {
    /// `members`.
    pub fn members(&self) -> impl ExactSizeIterator<Item = StructMember<'a>> + '_ {
        self.body.members.iter().map(|body| StructMember {
            walk: self.walk.clone(),
            body,
        })
    }

    /// `memberByName:`.
    pub fn member_by_name(&self, name: &str) -> Option<StructMember<'a>> {
        let body = self.body.members.iter().find(|m| m.name == name)?;
        let walk = self.walk.clone();
        Some(StructMember { walk, body })
    }
}

/// `MTLStructMember`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructMember<'a> {
    walk: Walk<'a>,
    body: &'a MemberBody,
}

impl<'a> StructMember<'a> {
    /// `name`.
    pub fn name(&self) -> &'a str {
        &self.body.name
    }

    /// `offset`: the member's byte offset in its struct.
    pub fn offset(&self) -> u64 {
        self.body.offset
    }

    /// `dataType`.
    pub fn data_type(&self) -> DataType {
        self.body.data_type
    }

    /// `argumentIndex`: an argument-buffer member's `[[id]]`, relative to the struct that holds
    /// it; 0 outside argument buffers.
    pub fn argument_index(&self) -> u32 {
        self.body.argument_index
    }

    /// `structType`.
    pub fn struct_type(&self) -> Option<StructType<'a>> {
        self.walk.struct_type(&self.body.detail)
    }

    /// `arrayType`.
    pub fn array_type(&self) -> Option<ArrayType<'a>> {
        self.walk.array_type(&self.body.detail)
    }

    /// `textureReferenceType`.
    pub fn texture_reference_type(&self) -> Option<&'a TextureReferenceType> {
        self.body.detail.texture_reference_type()
    }

    /// `pointerType`.
    pub fn pointer_type(&self) -> Option<PointerType<'a>> {
        self.walk.pointer_type(&self.body.detail)
    }
}

/// `MTLArrayType`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArrayType<'a> {
    walk: Walk<'a>,
    body: &'a ArrayBody,
}

impl<'a> ArrayType<'a> {
    /// `elementType`.
    pub fn element_type(&self) -> DataType {
        self.body.element_type
    }

    /// `arrayLength`.
    pub fn array_length(&self) -> u32 {
        self.body.array_length
    }

    /// `stride`: the bytes between elements (0 for an argument buffer's array of resources in a
    /// pipeline's answer).
    pub fn stride(&self) -> u64 {
        self.body.stride
    }

    /// `argumentIndexStride`: the argument ids one element takes (0 outside argument buffers).
    pub fn argument_index_stride(&self) -> u32 {
        self.body.argument_index_stride
    }

    /// `elementStructType`.
    pub fn element_struct_type(&self) -> Option<StructType<'a>> {
        self.walk.struct_type(&self.body.element)
    }

    /// `elementArrayType`.
    pub fn element_array_type(&self) -> Option<ArrayType<'a>> {
        self.walk.array_type(&self.body.element)
    }

    /// `elementTextureReferenceType`.
    pub fn element_texture_reference_type(&self) -> Option<&'a TextureReferenceType> {
        self.body.element.texture_reference_type()
    }

    /// `elementPointerType`.
    pub fn element_pointer_type(&self) -> Option<PointerType<'a>> {
        self.walk.pointer_type(&self.body.element)
    }
}

/// `MTLPointerType`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PointerType<'a> {
    walk: Walk<'a>,
    body: &'a PointerBody,
}

impl<'a> PointerType<'a> {
    /// `elementType`.
    pub fn element_type(&self) -> DataType {
        self.body.element_type
    }

    /// `access`.
    pub fn access(&self) -> BindingAccess {
        self.body.access
    }

    /// `alignment`: the pointee's alignment.
    pub fn alignment(&self) -> u64 {
        self.body.alignment
    }

    /// `dataSize`: the pointee's size.
    pub fn data_size(&self) -> u64 {
        self.body.data_size
    }

    /// `elementIsArgumentBuffer`. As Metal's, it is false for a pointer back to a struct the walk
    /// came through to reach it, whose bytes are an argument buffer all the same.
    pub fn element_is_argument_buffer(&self) -> bool {
        self.body.element_is_argument_buffer && !self.walk.came_through(&self.body.element)
    }

    /// `elementStructType`.
    pub fn element_struct_type(&self) -> Option<StructType<'a>> {
        self.walk.struct_type(&self.body.element)
    }

    /// `elementArrayType`.
    pub fn element_array_type(&self) -> Option<ArrayType<'a>> {
        self.walk.array_type(&self.body.element)
    }
}

/// `MTLTextureReferenceType`: an argument-buffer member's texture.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureReferenceType {
    pub(crate) data_type: DataType,
    pub(crate) texture_type: TextureType,
    pub(crate) access: BindingAccess,
    pub(crate) depth: bool,
}

impl TextureReferenceType {
    pub(crate) fn new(
        data_type: DataType,
        texture_type: TextureType,
        access: BindingAccess,
        depth: bool,
    ) -> TextureReferenceType {
        TextureReferenceType {
            data_type,
            texture_type,
            access,
            depth,
        }
    }

    /// `textureDataType`.
    pub fn texture_data_type(&self) -> DataType {
        self.data_type
    }

    /// `textureType`.
    pub fn texture_type(&self) -> TextureType {
        self.texture_type
    }

    /// `access`.
    pub fn access(&self) -> BindingAccess {
        self.access
    }

    /// `isDepthTexture`.
    pub fn is_depth_texture(&self) -> bool {
        self.depth
    }
}
