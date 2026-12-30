//! The closed vocabulary of AIR argument, output, member, visible-function, and Core Image kernel
//! keys.

/// Makes [`Key`] and its two directions from one list of a key and its spelling.
macro_rules! keys {
    ($($(#[$doc:meta])* $key:ident = $spelling:literal,)*) => {
        /// Every key an argument, output, or struct-member node may carry.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(super) enum Key {
            $($(#[$doc])* $key,)*
        }

        impl Key {
            /// The key spelled `bytes`, if it is one. It is read once per attribute of every node
            /// of every entry point, so it is a `match`, which rustc compiles to a switch on the
            /// length and a comparison tree.
            pub(super) fn parse(bytes: &[u8]) -> Option<Key> {
                match bytes {
                    $($spelling => Some(Key::$key),)*
                    _ => None,
                }
            }

            /// The key's spelling, for error locations.
            pub(super) fn name(self) -> &'static str {
                match self {
                    $(Key::$key => const { ascii($spelling) },)*
                }
            }

            /// Every key, for tests.
            #[cfg(test)]
            pub(super) const ALL: &[Key] = &[$(Key::$key,)*];
        }
    };
}

/// The text of a spelling, read as the crate compiles.
const fn ascii(spelling: &'static [u8]) -> &'static str {
    match std::str::from_utf8(spelling) {
        Ok(s) => s,
        Err(_) => panic!("a key is ASCII"),
    }
}

keys! {
    // ---- Roles: resources ----
    Buffer = b"air.buffer",
    /// `air.constant`: an argument Apple's OpenCL compiler passes by value, read from a constant
    /// buffer at its location (kernels only).
    Constant = b"air.constant",
    IndirectBuffer = b"air.indirect_buffer",
    Texture = b"air.texture",
    Sampler = b"air.sampler",
    InstanceAccelerationStructure = b"air.instance_acceleration_structure",
    PrimitiveAccelerationStructure = b"air.primitive_acceleration_structure",
    VisibleFunctionTable = b"air.visible_function_table",
    IntersectionFunctionTable = b"air.intersection_function_table",
    /// `air.tensor` (a Metal 4 tensor bound as one, an argument or an argument buffer's member).
    Tensor = b"air.tensor",
    IndirectConstant = b"air.indirect_constant",
    CommandBuffer = b"air.command_buffer",
    ComputePipelineState = b"air.compute_pipeline_state",
    RenderPipelineState = b"air.render_pipeline_state",
    /// `air.depth_stencil_state` (an argument buffer's `depth_stencil_state`).
    DepthStencilState = b"air.depth_stencil_state",
    Imageblock = b"air.imageblock",
    ImageblockData = b"air.imageblock_data",
    /// `air.payload` (object and mesh functions).
    Payload = b"air.payload",
    /// `air.mesh_grid_properties` (object functions).
    MeshGridProperties = b"air.mesh_grid_properties",
    /// `air.mesh` (mesh functions).
    Mesh = b"air.mesh",
    // ---- Roles: stage inputs ----
    StageIn = b"air.stage_in",
    VertexInput = b"air.vertex_input",
    FragmentInput = b"air.fragment_input",
    PatchInput = b"air.patch_input",
    PatchControlPointInput = b"air.patch_control_point_input",
    // ---- Roles: builtins ----
    ThreadPositionInGrid = b"air.thread_position_in_grid",
    ThreadPositionInThreadgroup = b"air.thread_position_in_threadgroup",
    ThreadgroupPositionInGrid = b"air.threadgroup_position_in_grid",
    ThreadsPerThreadgroup = b"air.threads_per_threadgroup",
    ThreadsPerGrid = b"air.threads_per_grid",
    ThreadgroupsPerGrid = b"air.threadgroups_per_grid",
    ThreadIndexInThreadgroup = b"air.thread_index_in_threadgroup",
    ThreadIndexInSimdgroup = b"air.thread_index_in_simdgroup",
    ThreadIndexInQuadgroup = b"air.thread_index_in_quadgroup",
    SimdgroupIndexInThreadgroup = b"air.simdgroup_index_in_threadgroup",
    QuadgroupIndexInThreadgroup = b"air.quadgroup_index_in_threadgroup",
    ThreadsPerSimdgroup = b"air.threads_per_simdgroup",
    ThreadExecutionWidth = b"air.thread_execution_width",
    SimdgroupsPerThreadgroup = b"air.simdgroups_per_threadgroup",
    QuadgroupsPerThreadgroup = b"air.quadgroups_per_threadgroup",
    DispatchThreadsPerThreadgroup = b"air.dispatch_threads_per_threadgroup",
    DispatchSimdgroupsPerThreadgroup = b"air.dispatch_simdgroups_per_threadgroup",
    DispatchQuadgroupsPerThreadgroup = b"air.dispatch_quadgroups_per_threadgroup",
    StageInGridSize = b"air.stage_in_grid_size",
    StageInGridOrigin = b"air.stage_in_grid_origin",
    VertexId = b"air.vertex_id",
    InstanceId = b"air.instance_id",
    BaseVertex = b"air.base_vertex",
    BaseInstance = b"air.base_instance",
    AmplificationId = b"air.amplification_id",
    AmplificationCount = b"air.amplification_count",
    PositionInPatch = b"air.position_in_patch",
    PatchId = b"air.patch_id",
    FrontFacing = b"air.front_facing",
    PointCoord = b"air.point_coord",
    PrimitiveId = b"air.primitive_id",
    SampleId = b"air.sample_id",
    SampleMaskIn = b"air.sample_mask_in",
    BarycentricCoord = b"air.barycentric_coord",
    /// `air.pixel_position_in_tile`, with `air.pixels_per_tile` and `air.tile_index` a fragment
    /// function's place in the pass's tiles, which nothing here answers
    /// ([`Feature::TileShading`]).
    ///
    /// [`Feature::TileShading`]: crate::error::Feature::TileShading
    PixelPositionInTile = b"air.pixel_position_in_tile",
    PixelsPerTile = b"air.pixels_per_tile",
    TileIndex = b"air.tile_index",
    // ---- Roles: inputs and outputs ----
    Position = b"air.position",
    RenderTarget = b"air.render_target",
    RenderTargetArrayIndex = b"air.render_target_array_index",
    ViewportArrayIndex = b"air.viewport_array_index",
    // ---- Roles: outputs ----
    VertexOutput = b"air.vertex_output",
    PointSize = b"air.point_size",
    ClipDistance = b"air.clip_distance",
    Depth = b"air.depth",
    SampleMask = b"air.sample_mask",
    Stencil = b"air.stencil",
    // ---- Prefix ----
    FunctionConstant = b"air.function_constant",
    // ---- Attributes ----
    LocationIndex = b"air.location_index",
    BufferSize = b"air.buffer_size",
    Read = b"air.read",
    Write = b"air.write",
    ReadWrite = b"air.read_write",
    Sample = b"air.sample",
    AddressSpace = b"air.address_space",
    StructTypeInfo = b"air.struct_type_info",
    ArgTypeSize = b"air.arg_type_size",
    ArgTypeAlignSize = b"air.arg_type_align_size",
    ArgTypeName = b"air.arg_type_name",
    ArgName = b"air.arg_name",
    ArgUnused = b"air.arg_unused",
    RasterOrderGroup = b"air.raster_order_group",
    Center = b"air.center",
    Centroid = b"air.centroid",
    Perspective = b"air.perspective",
    NoPerspective = b"air.no_perspective",
    Flat = b"air.flat",
    /// `air.interpolation_function`: a fragment input that is an `interpolant`, read only through
    /// Metal's interpolation functions.
    InterpolationFunction = b"air.interpolation_function",
    /// `air.vertex_value`: a fragment input that is a `vertex_value`, read at a vertex of its
    /// triangle, which no function here takes ([`Feature::PerVertexValues`]).
    ///
    /// [`Feature::PerVertexValues`]: crate::error::Feature::PerVertexValues
    VertexValue = b"air.vertex_value",
    ImageblockDataSize = b"air.imageblock_data_size",
    ImageblockMaster = b"air.imageblock_master",
    AliasImplicitImageblock = b"air.alias_implicit_imageblock",
    Shared = b"air.shared",
    Invariant = b"air.invariant",
    ClipDistanceArraySize = b"air.clip_distance_array_size",
    DepthQualifier = b"air.depth_qualifier",
    /// `air.post_depth_coverage` (on `air.sample_mask_in`): the coverage after the depth and
    /// stencil tests.
    PostDepthCoverage = b"air.post_depth_coverage",
    // ---- Depth qualifier values ----
    Any = b"air.any",
    Less = b"air.less",
    Greater = b"air.greater",
    // ---- Mesh output types (`air.mesh_type_info`) ----
    MeshTypeInfo = b"air.mesh_type_info",
    MeshVertexData = b"air.mesh_vertex_data",
    MeshPrimitiveData = b"air.mesh_primitive_data",
    PrimitiveCulled = b"air.primitive_culled",
    Point = b"air.point",
    Line = b"air.line",
    Triangle = b"air.triangle",
    // ---- Struct-member suffixes and control-point nodes ----
    IndirectArgument = b"air.indirect_argument",
    PatchControlPointFunction = b"air.patch_control_point_function",
    // ---- Visible-function declarations (`!air.visible`) ----
    VisibleInput = b"air.visible_input",
    VisiblePadding = b"air.visible_padding",
    VisibleOutput = b"air.visible_output",
    // ---- Core Image kernel declarations (`!air.ci`) ----
    CiBuiltin = b"air.ci_builtin",
    CiMatrix = b"air.ci_matrix",
    CiTexture = b"air.ci_texture",
    CiSampler = b"air.ci_sampler",
    CiPointer = b"air.ci_pointer",
    LocationCount = b"air.location_count",
}

/// The access keys a texture role takes, one of which it requires: the error location of a
/// texture without one.
pub(super) const TEXTURE_ACCESS: &str = "air.sample|air.read|air.write|air.read_write";

/// The access keys a buffer (or Core Image pointer) role takes, one of which it requires: the
/// error location of one without it.
pub(super) const BUFFER_ACCESS: &str = "air.read|air.write|air.read_write";
