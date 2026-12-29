//! Compile keys.
//!
//! A key is SHA-256 over a domain tag, [`SEMANTICS_VERSION`], and a length-prefixed encoding of
//! exactly the inputs that determine the output, so equal keys mean equal output. Keys never need
//! decoded AIR:
//!
//! - [`function_key`] (`FunctionCompileKey`): the function's AIR hash, its entry name, the
//!   function-constant values **as supplied** (by index and by name), the profile fingerprint
//!   (policy included), the canonical lowering inputs ([`canonical_inputs`]), and, when the stage
//!   links functions, each linked function's list, name, specialized name, specialization, AIR
//!   hash, and constant values. A stage that links dynamic libraries records each library its
//!   imports are searched in, in order (install name and content hash), and the install name not
//!   loaded.
//! - [`pipeline_key`] (`PipelineKey`): the profile fingerprint, each stage's `FunctionCompileKey`
//!   in stage order, and every descriptor field the artifact depends on (its fixed-function
//!   state included, since the artifact carries it).

use std::sync::LazyLock;

use sha2::{Digest, Sha256};

use crate::cache::{Hash256, PipelineKey, SEMANTICS_VERSION};
use crate::library::{FunctionCompileKey, FunctionConstantValues};
use crate::lower::select::LowerInputs;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, LinkedList, PrivateRenderState, RenderPipelineDescriptor,
    StageInputDescriptor, StageSource, TessellationDescriptor, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};
use crate::pipeline::XrSrgbState;

/// What a compile key records of one linked function: the list it is in, its name, the
/// specialized name it was made under, whether it was made specialized, its AIR hash, and the
/// constant values it was specialized with.
#[derive(Clone, Copy, Debug)]
pub struct LinkedKey<'a> {
    pub list: LinkedList<'a>,
    /// Its library function's name, which names its definition.
    pub name: &'a str,
    /// Its specialized name (`MTLFunctionDescriptor.specializedName`), where it is another name
    /// than `name`.
    pub specialized_name: Option<&'a str>,
    /// It was made specialized (`LinkedFunction::specialized`).
    pub specialized: bool,
    pub air_hash: Hash256,
    pub constants: &'a FunctionConstantValues,
}

impl<'a> LinkedKey<'a> {
    /// The name the function links under, which a visible-function reference names: its
    /// specialized name, else its own.
    pub fn link_name(&self) -> &'a str {
        self.specialized_name.unwrap_or(self.name)
    }

    /// Whether `other` is the same function: the same AIR, name, specialized name, constant
    /// values and specialization, in whichever list.
    pub fn same_function(&self, other: &LinkedKey<'_>) -> bool {
        self.air_hash == other.air_hash
            && self.name == other.name
            && self.specialized_name == other.specialized_name
            && self.specialized == other.specialized
            && self.constants == other.constants
    }

    /// Whether Metal answers `self`'s handle for `other` (`functionHandleWithFunction:`): the same
    /// AIR, name, specialized name and constant values, whichever way each was made. Plain Metal
    /// answers a stage's handle for a function object made by name, by descriptor or compiled to
    /// a binary alike, whichever of them the stage linked, and nil for another function (an M3
    /// Max under macOS 27.0.1), where [`LinkedKey::same_function`] tells their specialization
    /// apart for the compile.
    pub fn same_definition(&self, other: &LinkedKey<'_>) -> bool {
        self.air_hash == other.air_hash
            && self.name == other.name
            && self.specialized_name == other.specialized_name
            && self.constants == other.constants
    }
}

/// What a compile key records of the dynamic libraries a stage links: each library its imports are
/// searched in, in order, by install name and content hash, and the first install name no library
/// was loaded for.
#[derive(Clone, Debug, Default)]
pub struct DynamicKey<'a> {
    pub libraries: Vec<(&'a str, &'a Hash256)>,
    pub unloaded: Option<&'a str>,
}

/// A key hasher with length-prefixed fields.
pub(crate) struct KeyHasher(Sha256);

impl KeyHasher {
    /// A hasher for keys of `domain`.
    pub(crate) fn new(domain: &[u8]) -> KeyHasher {
        let mut h = Sha256::new();
        h.update(domain);
        h.update([0]);
        h.update(SEMANTICS_VERSION.to_le_bytes());
        KeyHasher(h)
    }

    /// A length-prefixed byte field.
    pub(crate) fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.update((b.len() as u64).to_le_bytes());
        self.0.update(b);
        self
    }

    /// A fixed-width field.
    pub(crate) fn u64(&mut self, v: u64) -> &mut Self {
        self.0.update(v.to_le_bytes());
        self
    }

    /// The digest.
    pub(crate) fn finish(self) -> Hash256 {
        self.0.finalize().into()
    }
}

/// `inputs` with each field that says nothing at its default, so that inputs a function compiles
/// the same under are one: an empty vertex-fetch projection is none (a vertex function that reads
/// no attribute compiles the same with or without a vertex descriptor), a stage-input descriptor
/// that sets no attribute is none, and any other is canonical (`StageInputDescriptor::canonical`).
pub fn canonical_inputs(inputs: &LowerInputs) -> LowerInputs {
    let mut out = inputs.clone();
    if out
        .vertex_fetch
        .as_ref()
        .is_some_and(|v| v.attributes.is_empty())
    {
        out.vertex_fetch = None;
    }
    out.stage_input = inputs
        .stage_input
        .as_ref()
        .filter(|s| s.sets_an_attribute())
        .map(StageInputDescriptor::canonical);
    // A depth of 0 is taken as 1, Metal's default, which is no depth at all.
    out.max_call_stack_depth = inputs.max_call_stack_depth.filter(|&k| k > 1);
    // Only a tile function's threadgroup is the tile.
    out.threadgroup_size_matches_tile_size =
        inputs.threadgroup_size_matches_tile_size && inputs.tile_attachments.is_some();
    // Read of no slot.
    if out.xr_srgb_slots.is_empty() {
        out.xr_srgb_state = XrSrgbState::default();
    }
    // Read of no texture but those whose fields the function maps.
    let slots =
        !(out.no_extended_slots && out.xr_srgb_slots.is_empty()) || !out.two_plane_slots.is_empty();
    let handles = !out.no_extended_handles || out.xr_srgb_handles || out.two_plane_handles;
    out.extended_borders &= slots || handles;
    // Read of no texture but those held as their planes.
    out.two_plane_srgb &= out.two_plane_handles || !out.two_plane_slots.is_empty();
    out
}

/// What a function's key records of the lowering inputs it is compiled under: their canonical form
/// ([`canonical_inputs`]) as text, and whether they are a kernel's of OpenCL mode.
pub struct InputsKey {
    text: String,
    open_cl_mode: bool,
}

impl InputsKey {
    /// `inputs`' record.
    pub fn of(inputs: &LowerInputs) -> InputsKey {
        #[cfg(test)]
        WRITTEN.with(|written| written.set(written.get() + 1));
        InputsKey {
            // `LoweringInputs` holds plain enums, integers and ordered maps and sets of them, so
            // its derived `Debug` form is a total encoding of it, as the profile fingerprint's is
            // of the profile.
            text: format!("{:?}", canonical_inputs(inputs)),
            open_cl_mode: inputs.open_cl_mode,
        }
    }

    /// The default inputs' record, under which a render pipeline descriptor's key names each of
    /// its stages: written once a process, since writing it is most of such a key's cost.
    pub fn default_inputs() -> &'static InputsKey {
        static DEFAULT: LazyLock<InputsKey> =
            LazyLock::new(|| InputsKey::of(&LowerInputs::default()));
        &DEFAULT
    }
}

#[cfg(test)]
thread_local! {
    /// The records of lowering inputs this thread wrote ([`InputsKey::of`]).
    pub(crate) static WRITTEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Function-constant values as supplied, by index and by name.
fn constants(h: &mut KeyHasher, consts: &FunctionConstantValues) {
    h.u64(consts.by_index.len() as u64);
    for (index, v) in &consts.by_index {
        h.u64(u64::from(*index))
            .u64(u64::from(v.ty.as_raw()))
            .bytes(&v.bytes);
    }
    h.u64(consts.by_name.len() as u64);
    for (name, v) in &consts.by_name {
        h.bytes(name.as_bytes())
            .u64(u64::from(v.ty.as_raw()))
            .bytes(&v.bytes);
    }
}

/// The `FunctionCompileKey` of entry `entry` of the function whose AIR hash is `air_hash`, with
/// `consts` as supplied, for the profile of fingerprint `profile`, under `inputs`, linking
/// `linked` in their order and searching `dynamic`.
pub fn function_key(
    air_hash: &Hash256,
    entry: &str,
    consts: &FunctionConstantValues,
    profile: &Hash256,
    inputs: &InputsKey,
    (linked, dynamic): (&[LinkedKey<'_>], &DynamicKey<'_>),
) -> FunctionCompileKey {
    let mut h = KeyHasher::new(b"metal2vulkan/function-compile-key/v2");
    h.bytes(air_hash).bytes(entry.as_bytes());
    constants(&mut h, consts);
    h.bytes(profile);
    h.bytes(inputs.text.as_bytes());
    // Each part only where it is present: its tag's length prefix keeps the encoding unambiguous.
    // The form of a kernel of OpenCL mode has a version of its own: 2, where every slot past
    // Metal's buffer table is reached at its address.
    if inputs.open_cl_mode {
        h.bytes(b"open-cl-mode").u64(2);
    }
    if !linked.is_empty() {
        h.bytes(b"linked-functions").u64(linked.len() as u64);
        for l in linked {
            match l.list {
                LinkedList::Functions => h.u64(0),
                LinkedList::PrivateFunctions => h.u64(1),
                LinkedList::BinaryFunctions => h.u64(2),
                LinkedList::Group(name) => h.u64(3).bytes(name.as_bytes()),
            };
            h.bytes(&l.air_hash).bytes(l.name.as_bytes());
            match l.specialized_name {
                None => h.u64(0),
                Some(name) => h.u64(1).bytes(name.as_bytes()),
            };
            h.u64(u64::from(l.specialized));
            constants(&mut h, l.constants);
        }
    }
    if !dynamic.libraries.is_empty() || dynamic.unloaded.is_some() {
        h.bytes(b"dynamic-libraries")
            .u64(dynamic.libraries.len() as u64);
        for (name, hash) in &dynamic.libraries {
            h.bytes(name.as_bytes()).bytes(*hash);
        }
        if let Some(name) = dynamic.unloaded {
            h.bytes(b"unloaded").bytes(name.as_bytes());
        }
    }
    FunctionCompileKey::new(h.finish())
}

/// The `PipelineKey` of a pipeline of `kind` for the profile of fingerprint `profile`, with its
/// stages' keys in stage order and `fields`, the encoding of the descriptor fields its artifact
/// depends on.
pub fn pipeline_key(
    kind: &[u8],
    profile: &Hash256,
    stages: &[FunctionCompileKey],
    fields: &str,
) -> PipelineKey {
    let mut h = KeyHasher::new(b"metal2vulkan/pipeline-key/v1");
    h.bytes(kind).bytes(profile).u64(stages.len() as u64);
    for s in stages {
        h.bytes(s.digest());
    }
    h.bytes(fields.as_bytes());
    PipelineKey::new(h.finish())
}

/// The key of render pipeline descriptor `d` for the profile of fingerprint `profile`, on
/// `Device::from_queries`' path (`Device::queried_render_descriptor_key`): each stage by `stage`'s
/// kind and digest, then every other field of `d` as fixed-width little-endian words in a fixed
/// order, each optional or repeated part after its tag or count, so no two descriptors write the
/// same words but one without a vertex descriptor and one whose vertex descriptor sets no
/// attribute, which make one pipeline. Every field of `d` and of each struct it holds is named
/// here, so that a field added to any of them does not compile until the key writes it. The
/// private state's one float is written by its bits, so `-0.0` and each NaN payload are told
/// apart.
pub(crate) fn queried_render_descriptor_key(
    profile: &Hash256,
    d: &RenderPipelineDescriptor,
    stage: impl Fn(&StageSource) -> (u64, Hash256),
) -> PipelineKey {
    let RenderPipelineDescriptor {
        vertex,
        fragment,
        vertex_descriptor,
        color_attachments,
        depth_format,
        stencil_format,
        raster_sample_count,
        alpha_to_coverage,
        alpha_to_one,
        rasterization_enabled,
        input_primitive_topology,
        max_vertex_amplification_count,
        tessellation,
        support_indirect_command_buffers,
        max_vertex_call_stack_depth,
        max_fragment_call_stack_depth,
        support_adding_vertex_binary_functions,
        support_adding_fragment_binary_functions,
        vertex_buffers,
        fragment_buffers,
        texture_write_rounding_mode,
        private,
    } = d;
    let PrivateRenderState {
        sample_mask,
        sample_coverage,
        sample_coverage_invert,
        alpha_test_enabled,
        alpha_test_function,
        logic_operation_enabled,
        logic_operation,
        clip_distance_enable_mask,
        point_smooth_enabled,
        point_coord_lower_left,
        point_size_output_vs,
        two_side_enabled,
        vertex_depth_compare_clamp_mask,
        fragment_depth_compare_clamp_mask,
        depth_stencil_write_disabled,
        needs_custom_border_color_samplers,
        vertex_amplification_mode,
        explicit_visibility_group_id,
        open_gl_mode_enabled,
    } = private;
    let mut h = KeyHasher::new(b"metal2vulkan/queried-render-descriptor-key/v1");
    h.bytes(profile);
    let (kind, digest) = stage(vertex);
    h.u64(kind).bytes(&digest);
    match fragment {
        Some(fragment) => {
            let (kind, digest) = stage(fragment);
            h.u64(kind).bytes(&digest);
        }
        None => {
            h.u64(u64::MAX);
        }
    }
    // The fields' words, hashed as one field.
    let mut w = Words(Vec::with_capacity(384));
    // One that sets no attribute is as none.
    match (vertex_descriptor.as_ref()).filter(|v| v.sets_an_attribute()) {
        None => {
            w.u32(0);
        }
        Some(VertexDescriptor {
            layouts,
            attributes,
        }) => {
            w.u32(1).count(layouts.len());
            for (
                &buffer,
                VertexBufferLayoutDescriptor {
                    stride,
                    step_function,
                    step_rate,
                },
            ) in layouts
            {
                // The dynamic stride (`None`) apart from every stride.
                w.u32(buffer)
                    .u64(stride.map_or(u64::MAX, u64::from))
                    .u32(step_function.as_raw())
                    .u32(*step_rate);
            }
            w.count(attributes.len());
            for (
                &index,
                VertexAttributeDescriptor {
                    format,
                    offset,
                    buffer_index,
                },
            ) in attributes
            {
                w.u32(index)
                    .u32(format.as_raw())
                    .u32(*offset)
                    .u32(*buffer_index);
            }
        }
    }
    for color in color_attachments {
        match color {
            None => {
                w.u32(0);
            }
            Some(ColorAttachmentDescriptor {
                pixel_format,
                blending_enabled,
                source_rgb_blend_factor,
                destination_rgb_blend_factor,
                rgb_blend_operation,
                source_alpha_blend_factor,
                destination_alpha_blend_factor,
                alpha_blend_operation,
                write_mask,
            }) => {
                w.u32(1)
                    .u32(pixel_format.as_raw())
                    .flag(*blending_enabled)
                    .u32(source_rgb_blend_factor.as_raw())
                    .u32(destination_rgb_blend_factor.as_raw())
                    .u32(rgb_blend_operation.as_raw())
                    .u32(source_alpha_blend_factor.as_raw())
                    .u32(destination_alpha_blend_factor.as_raw())
                    .u32(alpha_blend_operation.as_raw())
                    .u32(write_mask.as_raw());
            }
        }
    }
    // An absent format apart from every format, `Invalid` included.
    let format = |f: &Option<crate::metal::PixelFormat>| f.map_or(u64::MAX, |f| f.as_raw().into());
    w.u64(format(depth_format))
        .u64(format(stencil_format))
        .u32(*raster_sample_count)
        .flag(*alpha_to_coverage)
        .flag(*alpha_to_one)
        .flag(*rasterization_enabled)
        .u32(input_primitive_topology.as_raw())
        .u32(*max_vertex_amplification_count);
    match tessellation {
        None => {
            w.u32(0);
        }
        Some(TessellationDescriptor {
            max_tessellation_factor,
            partition_mode,
            factor_format,
            factor_step_function,
            output_winding_order,
            control_point_index_type,
            factor_scale_enabled,
        }) => {
            w.u32(1)
                .u32(*max_tessellation_factor)
                .u32(partition_mode.as_raw())
                .u32(factor_format.as_raw())
                .u32(factor_step_function.as_raw())
                .u32(output_winding_order.as_raw())
                .u32(control_point_index_type.as_raw())
                .flag(*factor_scale_enabled);
        }
    }
    w.flag(*support_indirect_command_buffers)
        .u32(*max_vertex_call_stack_depth)
        .u32(*max_fragment_call_stack_depth)
        .flag(*support_adding_vertex_binary_functions)
        .flag(*support_adding_fragment_binary_functions);
    for buffers in [vertex_buffers, fragment_buffers] {
        w.count(buffers.len());
        for (&index, mutability) in buffers {
            w.u32(index).u32(mutability.as_raw());
        }
    }
    // Metal's raw value of each mode.
    let rounding = match texture_write_rounding_mode {
        crate::metal::TextureWriteRoundingMode::TowardZero => 0,
        crate::metal::TextureWriteRoundingMode::NearestEven => 2,
    };
    w.u32(rounding)
        .u64(*sample_mask)
        .u32(sample_coverage.to_bits())
        .flag(*sample_coverage_invert)
        .flag(*alpha_test_enabled)
        .u64(*alpha_test_function)
        .flag(*logic_operation_enabled)
        .u64(*logic_operation)
        .u32((*clip_distance_enable_mask).into())
        .flag(*point_smooth_enabled)
        .flag(*point_coord_lower_left)
        .flag(*point_size_output_vs)
        .flag(*two_side_enabled)
        .u32(*vertex_depth_compare_clamp_mask)
        .u32(*fragment_depth_compare_clamp_mask)
        .flag(*depth_stencil_write_disabled)
        .flag(*needs_custom_border_color_samplers)
        .u64(*vertex_amplification_mode)
        .u32(*explicit_visibility_group_id)
        .flag(*open_gl_mode_enabled);
    h.bytes(&w.0);
    PipelineKey::new(h.finish())
}

/// Fixed-width little-endian words, gathered to be hashed as one field.
struct Words(Vec<u8>);

impl Words {
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn flag(&mut self, v: bool) -> &mut Self {
        self.u32(v.into())
    }

    /// A count, before the parts it counts.
    fn count(&mut self, n: usize) -> &mut Self {
        self.u64(n as u64)
    }
}
