//! `Location` and `Component` assignment of a pipeline's stage interface (lowering spec B9), read
//! from each stage's [`StageIo`] contract only.
//!
//! - **Attributes** (vertex inputs) are numbered densely in Metal attribute order.
//! - **Colors** (fragment outputs) sit at their attachment index (Vulkan's fragment output
//!   location is the color attachment); the module carries the dual-source `Index`.
//! - **Varyings** match across the stages by user key, never by ordinal. The vertex function's
//!   outputs are numbered densely in output order, one location each at component 0, and each
//!   fragment input takes the number of its key; a fragment input without a vertex output of its
//!   key and type is a Metal link error (`UnmatchedVarying`, `NotRepresentable`). Each such
//!   refusal names how the input differs (`VaryingCause`): no output writes its key
//!   (`KeyUnwritten`), or the output of its key differs first in numeric class (`NumericClass`),
//!   in bit width (`BitWidth`) or in component count alone (`ComponentCount`). Behind a vertex
//!   function, a 32-bit `float` input matching a 16-bit IEEE `half` output's key and component
//!   count widens across the shared 32-bit float SPIR-V interface (`lower::stage_io` already
//!   declares every float varying 32-bit and widens `half` outputs on store, without
//!   `StorageInputOutput16`, as OpenGL ES shaders lowered to Metal emit when a `mediump` vertex
//!   output meets a `highp` fragment input). Narrowing (`float4 -> half4`, measured refused on
//!   the M3 Max in conformance case `unmatched-varyings`) stays `NotRepresentable`
//!   (`MetalMeasured`), while unmeasured `bfloat` mismatches are refused conservatively as
//!   `NotImplemented` (`RefusalBasis::Ours`), each with `BitWidth`. Behind a vertex
//!   or mesh function of `StageIo::mismatched_component_counts`, Metal links an input that differs
//!   from its output in component count alone. Behind a vertex function, an input of fewer
//!   components reads the output's first lanes, as Metal's does (measured), and takes the
//!   output's location and component: Vulkan matches it there under `maintenance4`, which the
//!   runtime's floor enables, and a description without it is this translator's gap
//!   (`UnmatchedVarying`, `NotImplemented`, `ComponentCount`). An input of more components never
//!   reaches link from a render pipeline's compile, whose vertex function declares such an output
//!   at the input's count, 0 in the lanes past its own (`LoweringInputs::widened_varyings`);
//!   behind a vertex function compiled without that, and any behind a mesh function, it is that
//!   gap too.
//!   Unmatched vertex outputs stay (legal in both APIs). A fragment function alone numbers its
//!   inputs densely in declaration order.
//!   The raw viewport index (`IoRole::ViewportIndex`) is such a varying, of its own key, which the
//!   fragment stage reads flat: one more flat input component under the limits below. A fragment
//!   function reads it exactly when compiled for a vertex function that writes
//!   `[[viewport_array_index]]` (`LoweringInputs::viewport_index_varying`); one compiled for the
//!   other kind of vertex function, which would read the clamped `ViewportIndex` or a varying no
//!   stage writes, is `NeedsInput(ViewportIndex)`. The raw render target slice index
//!   (`IoRole::RenderTargetArrayIndex`) is the same for `[[render_target_array_index]]`
//!   (`LoweringInputs::render_target_array_index_varying`, `NeedsInput(RenderTargetArrayIndex)`),
//!   which a vertex function writes in every variant, the one without `Layer` included.
//!   The primitive ID (`IoRole::PrimitiveId`) is such a varying, read flat: a fragment function
//!   compiled for a device that cannot declare a fragment `PrimitiveId` reads its
//!   `[[primitive_id]]` from it, as one behind a post-tessellation vertex function does, which
//!   writes it, compiled under `LoweringInputs::primitive_id_varying`
//!   (`NeedsInput(PrimitiveId)` otherwise, and for a fragment function that reads Vulkan's
//!   `PrimitiveId` behind a vertex function that writes the varying). A mesh function writes none,
//!   so a mesh render pipeline whose fragment function reads it is refused as needing
//!   `geometryShader` or `tessellationShader`.
//! - **Mesh outputs**, per vertex and per primitive alike, are numbered densely in output order,
//!   one location each at component 0, within `maxMeshOutputComponents / 4` locations. In a mesh render pipeline each fragment input takes the
//!   number of the mesh output of its key and type (`UnmatchedVarying` without one, its cause
//!   named as behind a vertex function), below
//!   `maxFragmentInputComponents / 4`; the raw indices follow the vertex rule above. The fragment
//!   function reads per primitive exactly the inputs whose keys the mesh function writes per
//!   primitive (`StageIo::primitive_inputs`), and a render pipeline's fragment function none:
//!   otherwise it was compiled for another pipeline (`NeedsInput(PrimitiveVaryings)`).
//! - **Uniform varyings**. A fragment function reads flat each interpolated varying its vertex
//!   function writes the same at every vertex of a primitive (`StageIo::uniform_inputs`,
//!   `LoweringInputs::uniform_varyings`), and the varying packs with the flat ones. One compiled
//!   for a vertex or mesh function that does not list the key among its `StageIo::uniform_outputs`
//!   was compiled for another pipeline (`NeedsInput(UniformVaryings)`).
//! - **Limits.** The vertex outputs must fit `maxVertexOutputComponents / 4` locations, a
//!   post-tessellation vertex function's, an evaluation shader's outputs,
//!   `maxTessellationEvaluationOutputComponents / 4` (the Vulkan specification's table of shader
//!   input and output locations), and every fragment input location must be below
//!   `maxFragmentInputComponents / 4`. When the dense
//!   numbering does not fit, link packs as little as the limits need:
//!   1. **unread outputs only**: the varyings the fragment stage reads keep one whole location
//!      each, densely in output order, and the unmatched vertex outputs follow, first-fit by
//!      decreasing width into four-component locations shared only by outputs of one numeric
//!      class. Only the vertex module's unread outputs move to a `Component` other than 0, so
//!      this needs a relocatable `Component` on those alone, and no interpolated input shares a
//!      location;
//!   2. **everything**: when that does not fit either and every varying carries a relocatable
//!      `Component`, the read varyings are packed too, first-fit by decreasing width into
//!      locations shared only by varyings of one numeric class and one interpolation (Vulkan
//!      requires both to agree within a location), then the unread outputs as in 1.
//!
//!   A pipeline that does not fit packed either is refused naming the limit.

use std::collections::{BTreeMap, BTreeSet};

use crate::device::requirements::{VkFeature, VkLimit};
use crate::device::DeviceProfile;
use crate::error::{
    Capability, Cause, Error, Feature, InternalError, InternalKind, RuntimeInput, Unsupported,
    VaryingCause,
};
use crate::library::FunctionArtifact;
use crate::pipeline::stage_io::{Interpolation, IoNumeric, IoRole, IoType, StageBuiltin, StageIo};
use crate::pipeline::sym::{Stage, Symbol, VaryingKey};

/// Where each key of a pipeline's stage interfaces lives.
pub type Locations = BTreeMap<VaryingKey, (u32, u32)>;

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(
        InternalKind::Invariant,
        format!("stage interface: {detail}"),
    ))
}

/// The refusal of a fragment input of type `read` whose producer `producer` writes its key as
/// `written` (`None`: not at all), naming how they differ ([`varying_cause`]): Metal's link
/// error (`NotRepresentable`), except a type that differs in component count alone behind a
/// producer of [`StageIo::mismatched_component_counts`] or an unmeasured `bfloat` mismatch,
/// which are refused as `NotImplemented` (`RefusalBasis::Ours`; see the module docs).
fn unmatched(producer: &StageIo, written: Option<IoType>, read: IoType) -> Error {
    let cause = Some(Cause::UnmatchedVarying(varying_cause(written, read)));
    if written.is_some_and(|w| counts_alone(w, read)) && producer.mismatched_component_counts
        || written.is_some_and(|w| w.bfloat || read.bfloat)
    {
        Unsupported {
            cause,
            ..Unsupported::not_implemented(Feature::UnmatchedVarying)
        }
        .into()
    } else {
        Unsupported {
            cause,
            ..Unsupported::not_representable(Feature::UnmatchedVarying)
        }
        .into()
    }
}

/// How fragment input type `read` differs from output type `written` (`None`: no output of its
/// key): the first of numeric class, bit width and component count that differs.
fn varying_cause(written: Option<IoType>, read: IoType) -> VaryingCause {
    match written {
        None => VaryingCause::KeyUnwritten,
        Some(w) if w.numeric != read.numeric => VaryingCause::NumericClass,
        Some(w) if w.source_bits != read.source_bits || w.bfloat != read.bfloat => {
            VaryingCause::BitWidth
        }
        Some(_) => VaryingCause::ComponentCount,
    }
}

/// Types `written` and `read` differ in component count alone.
fn counts_alone(written: IoType, read: IoType) -> bool {
    written.numeric == read.numeric
        && written.source_bits == read.source_bits
        && written.bfloat == read.bfloat
        && written.components != read.components
}

/// Vertex output `written` is a 16-bit IEEE `half` widening to a 32-bit `float` fragment input
/// of equal component count (see the module docs).
fn half_to_float_widens(written: IoType, read: IoType) -> bool {
    written.numeric == IoNumeric::Float
        && read.numeric == IoNumeric::Float
        && !written.bfloat
        && !read.bfloat
        && written.components == read.components
        && written.source_bits == 16
        && read.source_bits == 32
}

/// Fragment input type `read` reads the first lanes of vertex output type `written` (see the
/// module docs): `read` has fewer components of the same class, the vertex function `v` is of
/// [`StageIo::mismatched_component_counts`], and the description states `maintenance4`, under
/// which Vulkan matches an input of fewer components than its output at the output's location
/// and component.
fn reads_first_lanes(v: &StageIo, written: IoType, read: IoType, p: &DeviceProfile) -> bool {
    counts_alone(written, read)
        && read.components < written.components
        && v.mismatched_component_counts
        && (p.fields().enabled.features).contains(&VkFeature::Maintenance4)
}

fn limit_error(limit: VkLimit, locations: u64, max_components: u32) -> Error {
    Unsupported::needs(
        Feature::InterfaceComponents,
        Capability::Limit {
            limit,
            required: locations.saturating_mul(4),
            available: u64::from(max_components),
        },
    )
    .into()
}

/// The roles each stage may list: vertex attributes in and varyings out, fragment varyings in
/// (with their interpolation) and colors out, nothing for a kernel but its `[[stage_in]]`
/// attributes, which only a kernel has.
fn check_roles(stage: Stage, io: &StageIo) -> Result<(), Error> {
    let ok = match stage {
        // An object function has no stage interface.
        Stage::Kernel | Stage::Object => {
            io.inputs.is_empty()
                && io.outputs.is_empty()
                && io.builtins.is_empty()
                && io.pulled.is_empty()
        }
        // A mesh function's outputs are per vertex or per primitive, a primitive's raw render
        // target slice and viewport indices among them.
        Stage::Mesh => {
            io.inputs.is_empty()
                && io.pulled.is_empty()
                && io.stage_in.is_empty()
                && io.outputs.iter().all(|v| {
                    matches!(
                        v.role,
                        IoRole::Varying {
                            interpolation: None,
                            ..
                        } | IoRole::PrimitiveVarying { .. }
                            | IoRole::ViewportIndex
                            | IoRole::RenderTargetArrayIndex
                    )
                })
        }
        _ if !io.stage_in.is_empty() => false,
        Stage::Vertex => {
            io.inputs
                .iter()
                .all(|v| matches!(v.role, IoRole::Attribute { .. }))
                && io.outputs.iter().all(|v| {
                    matches!(
                        v.role,
                        IoRole::Varying {
                            interpolation: None,
                            ..
                        } | IoRole::ViewportIndex
                            | IoRole::RenderTargetArrayIndex
                            | IoRole::PrimitiveId
                            | IoRole::IndirectCommand
                    )
                })
        }
        Stage::Fragment => {
            io.pulled.is_empty()
                && io.inputs.iter().all(|v| {
                    matches!(
                        v.role,
                        IoRole::Varying {
                            interpolation: Some(_),
                            ..
                        } | IoRole::ViewportIndex
                            | IoRole::RenderTargetArrayIndex
                            | IoRole::PrimitiveId
                            | IoRole::IndirectCommand
                    )
                })
                && io
                    .outputs
                    .iter()
                    .all(|v| matches!(v.role, IoRole::Color { .. }))
        }
    };
    if ok {
        Ok(())
    } else {
        Err(invariant("a role outside its stage"))
    }
}

/// The fragment function `f` reads an index from its raw varying exactly when it was compiled
/// for a vertex or mesh function that writes the index, as `v` does when it declares the varying
/// among its outputs (see the module docs): `[[viewport_array_index]]` and
/// `[[render_target_array_index]]`, each read otherwise from its builtin, or as 0 on a device that
/// cannot declare it (`StageIo::zero_indices`).
fn check_raw_indices(v: &StageIo, f: &StageIo) -> Result<(), Error> {
    for (role, builtin, input) in [
        (
            IoRole::ViewportIndex,
            StageBuiltin::ViewportIndex,
            RuntimeInput::ViewportIndex,
        ),
        (
            IoRole::RenderTargetArrayIndex,
            StageBuiltin::Layer,
            RuntimeInput::RenderTargetArrayIndex,
        ),
    ] {
        let writes = v.outputs.iter().any(|x| x.role == role);
        let reads_varying = f.inputs.iter().any(|x| x.role == role);
        let reads_builtin = f.builtins.contains(&builtin) || f.zero_indices.contains(&builtin);
        if (writes && reads_builtin) || (!writes && reads_varying) {
            return Err(Error::NeedsInput(input));
        }
    }
    Ok(())
}

/// The fragment function reads `[[primitive_id]]` from its varying (`IoRole::PrimitiveId`)
/// exactly where the vertex function `vertex` writes it (see the module docs): a vertex function
/// compiled without `LoweringInputs::primitive_id_varying` behind one that reads it, and one that
/// writes it behind one that reads Vulkan's `PrimitiveId`, are `NeedsInput(PrimitiveId)`; a fragment function linked alone reads it as any other input. A mesh
/// function writes none, and a mesh render pipeline whose fragment function reads the varying is
/// refused as needing a device that declares a fragment `PrimitiveId`.
fn check_primitive_id(
    mesh: Option<&StageIo>,
    vertex: Option<&StageIo>,
    f: &StageIo,
) -> Result<(), Error> {
    let role = |io: &StageIo, outputs: bool| {
        let list = match outputs {
            true => &io.outputs,
            false => &io.inputs,
        };
        list.iter().any(|x| x.role == IoRole::PrimitiveId)
    };
    if vertex.is_some_and(|v| role(v, true)) && f.builtins.contains(&StageBuiltin::PrimitiveId) {
        return Err(Error::NeedsInput(RuntimeInput::PrimitiveId));
    }
    if !role(f, false) {
        return Ok(());
    }
    if mesh.is_some() {
        return Err(Unsupported::needs_any_of(
            Feature::PrimitiveId,
            crate::spirv::requirements::builtin_enablers(
                crate::spv::BuiltIn::PrimitiveId,
                crate::spirv::ir::IoDir::Input,
            )
            .iter()
            .map(|&(_, feature)| vec![Capability::Feature(feature)])
            .collect(),
        )
        .into());
    }
    // A fragment function linked alone numbers the input with its others.
    match vertex {
        Some(v) if !role(v, true) => Err(Error::NeedsInput(RuntimeInput::PrimitiveId)),
        _ => Ok(()),
    }
}

/// The fragment function reads flat only interpolated varyings that its vertex function `g`
/// writes the same at every vertex of a primitive (see the module docs); a mesh function lists
/// none.
fn check_uniform_inputs(g: &StageIo, f: &StageIo) -> Result<(), Error> {
    if f.uniform_inputs
        .iter()
        .all(|k| g.uniform_outputs.binary_search(k).is_ok())
    {
        Ok(())
    } else {
        Err(Error::NeedsInput(RuntimeInput::UniformVaryings))
    }
}

/// The fragment function reads per primitive exactly the inputs of the keys its mesh function
/// writes per primitive, and a fragment function without a mesh function none (see the module
/// docs).
fn check_primitive_inputs(mesh: Option<&StageIo>, f: &StageIo) -> Result<(), Error> {
    let per_primitive: BTreeSet<&VaryingKey> = mesh
        .into_iter()
        .flat_map(|m| &m.outputs)
        .filter(|x| {
            matches!(
                x.role,
                IoRole::PrimitiveVarying { .. }
                    | IoRole::ViewportIndex
                    | IoRole::RenderTargetArrayIndex
            )
        })
        .map(|x| &x.key)
        .collect();
    let expected: BTreeSet<&VaryingKey> = f
        .inputs
        .iter()
        .map(|x| &x.key)
        .filter(|k| per_primitive.contains(k))
        .collect();
    if f.primitive_inputs.iter().collect::<BTreeSet<_>>() != expected {
        return Err(Error::NeedsInput(RuntimeInput::PrimitiveVaryings));
    }
    Ok(())
}

/// A mesh render pipeline's fragment inputs: each at the location of the mesh output of its key
/// and type, below `maxFragmentInputComponents / 4`; its colors at their attachments.
fn mesh_fragment(
    m: &StageIo,
    f: &StageIo,
    table: &mut Locations,
    p: &DeviceProfile,
) -> Result<(), Error> {
    let l = &p.fields().limits;
    let mut end = 0u64;
    for x in &f.inputs {
        let at = match m.outputs.iter().find(|o| o.key == x.key) {
            Some(o) if o.ty == x.ty => table
                .get(&x.key)
                .copied()
                .ok_or_else(|| invariant("a mesh output without its location"))?,
            o => return Err(unmatched(m, o.map(|o| o.ty), x.ty)),
        };
        end = end.max(u64::from(at.0) + 1);
    }
    if end.saturating_mul(4) > u64::from(l.max_fragment_input_components) {
        return Err(limit_error(
            VkLimit::MaxFragmentInputComponents,
            end,
            l.max_fragment_input_components,
        ));
    }
    for x in &f.outputs {
        if let IoRole::Color { attachment, .. } = x.role {
            table.insert(x.key.clone(), (attachment, 0));
        }
    }
    Ok(())
}

/// One user varying of the pipeline.
struct Varying<'a> {
    key: &'a VaryingKey,
    components: u8,
    numeric: IoNumeric,
    /// The fragment stage reads it (with this interpolation).
    read: Option<Interpolation>,
}

/// The location and component of every key of `stages`' interfaces (see the module docs).
pub fn assign(stages: &[&FunctionArtifact], p: &DeviceProfile) -> Result<Locations, Error> {
    let mut vertex: Option<&StageIo> = None;
    let mut fragment: Option<&StageIo> = None;
    let mut mesh: Option<&StageIo> = None;
    for a in stages {
        let io = &a.interface.io;
        check_roles(a.interface.stage, io)?;
        match a.interface.stage {
            Stage::Vertex => vertex = Some(io),
            Stage::Fragment => fragment = Some(io),
            Stage::Mesh => mesh = Some(io),
            Stage::Kernel | Stage::Object => {}
        }
    }
    if let Some(f) = fragment {
        if let Some(g) = mesh.or(vertex) {
            check_raw_indices(g, f)?;
            check_uniform_inputs(g, f)?;
        }
        check_primitive_inputs(mesh, f)?;
        check_primitive_id(mesh, vertex, f)?;
    }
    let l = &p.fields().limits;
    let mut table = Locations::new();
    if let Some(m) = mesh {
        let need = m.outputs.len() as u64;
        let available = l.mesh.max_mesh_output_components;
        if need.saturating_mul(4) > u64::from(available) {
            return Err(limit_error(
                VkLimit::MaxMeshOutputComponents,
                need,
                available,
            ));
        }
        for (n, x) in m.outputs.iter().enumerate() {
            table.insert(x.key.clone(), (n as u32, 0));
        }
        if let Some(f) = fragment {
            mesh_fragment(m, f, &mut table, p)?;
        }
        return Ok(table);
    }
    if let Some(v) = vertex {
        let mut attrs: Vec<(u32, &VaryingKey)> = v
            .inputs
            .iter()
            .filter_map(|x| match x.role {
                IoRole::Attribute { index, .. } => Some((index, &x.key)),
                _ => None,
            })
            .collect();
        attrs.sort();
        if attrs.len() as u64 > u64::from(l.max_vertex_input_attributes) {
            return Err(Unsupported::needs(
                Feature::InterfaceComponents,
                Capability::Limit {
                    limit: VkLimit::MaxVertexInputAttributes,
                    required: attrs.len() as u64,
                    available: u64::from(l.max_vertex_input_attributes),
                },
            )
            .into());
        }
        for (n, (_, key)) in attrs.into_iter().enumerate() {
            table.insert(key.clone(), (n as u32, 0));
        }
    }
    if let Some(f) = fragment {
        for x in &f.outputs {
            if let IoRole::Color { attachment, .. } = x.role {
                table.insert(x.key.clone(), (attachment, 0));
            }
        }
    }
    let varyings = varyings(vertex, fragment, p)?;
    let output = output_limit(stages, p);
    let dense: Vec<(u32, u32)> = (0..varyings.len()).map(|i| (i as u32, 0)).collect();
    let placed = match check_limits(&varyings, &dense, output, p) {
        Ok(()) => dense,
        Err(e) => {
            let unread = varyings.iter().filter(|v| v.read.is_none());
            let outputs_only = pack(&varyings, Pack::UnreadOnly);
            if packable(stages, unread.map(|v| v.key))
                && check_limits(&varyings, &outputs_only, output, p).is_ok()
            {
                outputs_only
            } else if packable(stages, varyings.iter().map(|v| v.key)) {
                let packed = pack(&varyings, Pack::Everything);
                check_limits(&varyings, &packed, output, p)?;
                packed
            } else {
                return Err(e);
            }
        }
    };
    for (v, at) in varyings.iter().zip(placed) {
        table.insert(v.key.clone(), at);
    }
    Ok(table)
}

/// The pipeline's varyings in numbering order: the vertex outputs in output order (each marked
/// with the interpolation of the fragment input that reads it), or a fragment function's inputs
/// alone in declaration order.
fn varyings<'a>(
    vertex: Option<&'a StageIo>,
    fragment: Option<&'a StageIo>,
    p: &DeviceProfile,
) -> Result<Vec<Varying<'a>>, Error> {
    let interpolation = |x: &crate::pipeline::stage_io::IoVariable| match &x.role {
        IoRole::Varying { interpolation, .. } => *interpolation,
        // A fragment input: a raw index is read flat.
        IoRole::ViewportIndex
        | IoRole::RenderTargetArrayIndex
        | IoRole::PrimitiveId
        | IoRole::IndirectCommand => Some(Interpolation::Flat),
        IoRole::Attribute { .. } | IoRole::Color { .. } | IoRole::PrimitiveVarying { .. } => None,
    };
    let reads: BTreeMap<&VaryingKey, (IoType, Option<Interpolation>)> = fragment
        .map(|f| {
            f.inputs
                .iter()
                .map(|x| (&x.key, (x.ty, interpolation(x))))
                .collect()
        })
        .unwrap_or_default();
    let Some(v) = vertex else {
        return Ok(fragment
            .map(|f| {
                f.inputs
                    .iter()
                    .map(|x| Varying {
                        key: &x.key,
                        components: x.ty.components,
                        numeric: x.ty.numeric,
                        read: interpolation(x),
                    })
                    .collect()
            })
            .unwrap_or_default());
    };
    let mut out = Vec::with_capacity(v.outputs.len());
    let mut matched = BTreeSet::new();
    for x in &v.outputs {
        let read = match reads.get(&x.key) {
            Some((ty, interp))
                if *ty == x.ty
                    || half_to_float_widens(x.ty, *ty)
                    || reads_first_lanes(v, x.ty, *ty, p) =>
            {
                matched.insert(&x.key);
                *interp
            }
            Some((ty, _)) => return Err(unmatched(v, Some(x.ty), *ty)),
            None => None,
        };
        out.push(Varying {
            key: &x.key,
            components: x.ty.components,
            numeric: x.ty.numeric,
            read,
        });
    }
    if let Some((_, (ty, _))) = reads.iter().find(|(k, _)| !matched.contains(*k)) {
        return Err(unmatched(v, None, *ty));
    }
    Ok(out)
}

/// Every varying of `keys` carries a relocatable `Component` in every stage that declares it, so
/// link may place it at a component other than 0.
fn packable<'k>(stages: &[&FunctionArtifact], keys: impl Iterator<Item = &'k VaryingKey>) -> bool {
    let keys: BTreeSet<&VaryingKey> = keys.collect();
    stages.iter().all(|a| {
        let io = &a.interface.io;
        let declared: BTreeSet<&VaryingKey> = io
            .variables()
            .filter(|x| x.role.is_varying())
            .map(|x| &x.key)
            .collect();
        let with_component: BTreeSet<&VaryingKey> = a
            .module
            .relocs
            .iter()
            .filter_map(|(s, _)| match s {
                Symbol::Component(k) => Some(k),
                _ => None,
            })
            .collect();
        declared
            .iter()
            .all(|k| !keys.contains(k) || with_component.contains(k))
    })
}

/// The output location limit of `stages`' vertex stage and its components: a vertex function's
/// outputs fit `maxVertexOutputComponents / 4` locations, and a post-tessellation vertex
/// function's, whose module is a tessellation evaluation entry
/// ([`StageInterface::tessellation`](crate::pipeline::interface::StageInterface::tessellation)),
/// `maxTessellationEvaluationOutputComponents / 4` (the Vulkan specification's table of shader
/// input and output locations). `None` without a vertex stage.
fn output_limit(stages: &[&FunctionArtifact], p: &DeviceProfile) -> Option<(VkLimit, u32)> {
    let l = &p.fields().limits;
    let vertex = stages.iter().find(|a| a.interface.stage == Stage::Vertex)?;
    Some(match vertex.interface.tessellation {
        Some(_) => (
            VkLimit::MaxTessellationEvaluationOutputComponents,
            l.max_tessellation_evaluation_output_components,
        ),
        None => (
            VkLimit::MaxVertexOutputComponents,
            l.max_vertex_output_components,
        ),
    })
}

/// The output location limit of the stage before the fragment stage, `output` (a vertex
/// function's limit and its components, or an evaluation stage's: [`output_limit`]), and the
/// fragment input location limit, for `placed` (one `(location, component)` per varying).
fn check_limits(
    varyings: &[Varying<'_>],
    placed: &[(u32, u32)],
    output: Option<(VkLimit, u32)>,
    p: &DeviceProfile,
) -> Result<(), Error> {
    let l = &p.fields().limits;
    let end = |read_only: bool| -> u64 {
        varyings
            .iter()
            .zip(placed)
            .filter(|(v, _)| !read_only || v.read.is_some())
            .map(|(_, at)| u64::from(at.0) + 1)
            .max()
            .unwrap_or(0)
    };
    if let Some((limit, components)) = output {
        let need = end(false);
        if need.saturating_mul(4) > u64::from(components) {
            return Err(limit_error(limit, need, components));
        }
    }
    let need = end(true);
    if need.saturating_mul(4) > u64::from(l.max_fragment_input_components) {
        return Err(limit_error(
            VkLimit::MaxFragmentInputComponents,
            need,
            l.max_fragment_input_components,
        ));
    }
    Ok(())
}

/// How much [`pack`] packs (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pack {
    /// The read varyings keep one whole location each; only the unread outputs share.
    UnreadOnly,
    /// Every varying shares locations with its numeric class and interpolation.
    Everything,
}

/// The packed placement of `varyings` (see the module docs), one `(location, component)` each.
fn pack(varyings: &[Varying<'_>], how: Pack) -> Vec<(u32, u32)> {
    // (numeric, interpolation, next free component) of each location, by location.
    let mut bins: Vec<(IoNumeric, Option<Interpolation>, u32)> = Vec::new();
    let mut placed = vec![(0, 0); varyings.len()];
    if how == Pack::UnreadOnly {
        // Whole locations: nothing else fits in a bin whose next free component is 4.
        for (i, v) in varyings.iter().enumerate() {
            if v.read.is_some() {
                placed[i] = (bins.len() as u32, 0);
                bins.push((v.numeric, v.read, 4));
            }
        }
    }
    for read in [true, false] {
        if read && how == Pack::UnreadOnly {
            continue;
        }
        let mut group: Vec<usize> = (0..varyings.len())
            .filter(|&i| varyings[i].read.is_some() == read)
            .collect();
        // Stable: equal widths keep their numbering order.
        group.sort_by_key(|&i| std::cmp::Reverse(varyings[i].components));
        for i in group {
            let v = &varyings[i];
            let width = u32::from(v.components);
            let fit = bins.iter().position(|(numeric, interp, used)| {
                *numeric == v.numeric && *interp == v.read && used + width <= 4
            });
            let at = match fit {
                Some(b) => b,
                None => {
                    bins.push((v.numeric, v.read, 0));
                    bins.len() - 1
                }
            };
            placed[i] = (at as u32, bins[at].2);
            bins[at].2 += width;
        }
    }
    placed
}
