//! The enumerations of the header: statuses and kinds of this interface's own, with numbers that
//! never move, and Metal's, with Metal's.
//!
//! `numbers!` states an enumeration over one of the translator's, by its variants' names, so a name
//! cannot stand for another variant. Number 0 is `Other`: a variant this crate has no number for yet,
//! which a later version of the translator may answer. New enumerators are appended with the next
//! number; none is moved or reused.

use translator::error::{Attachment, Feature, RefusalBasis};
use translator::library::{FunctionStage, LibraryType};
use translator::pipeline::{
    AccelerationStructureLevel, BindingSource, BlendColorOrder, BufferForm, BufferKind,
    PatchDomain, PushField, RuntimeFact, SampledType, SlotClass, SpecKey, Stage,
};

use crate::border::M2VString;

/// An enumeration of this interface over the translator's `$of`: the number type, the number of a
/// value, and the exported function that names a number. `open` where the translator may add
/// variants without breaking this crate (`#[non_exhaustive]`), which are `Other`; `closed` where the
/// compiler holds the list whole.
macro_rules! numbers {
    (
        $(#[$meta:meta])*
        $name:ident, $number:ident, $named:ident: $form:ident $of:ident {
            $($(#[$vmeta:meta])* $variant:ident = $value:literal,)*
        }
    ) => {
        $(#[$meta])*
        pub type $name = u32;

        /// The number of `value`, 0 of one without.
        pub(crate) fn $number(value: &$of) -> $name {
            numbers!(@match $form value, $($of::$variant { .. } => $value,)*)
        }

        #[no_mangle]
        pub extern "C" fn $named(value: $name) -> M2VString {
            match value {
                $($value => M2VString::of(stringify!($variant)),)*
                _ => M2VString::of("Other"),
            }
        }
    };
    (@match open $value:ident, $($arms:tt)*) => { match $value { $($arms)* _ => 0, } };
    (@match closed $value:ident, $($arms:tt)*) => { match $value { $($arms)* } };
}

/// What a call answers: 0 for success, and then no error object.
pub type M2VStatus = i32;

/// The call did what it says.
pub const M2V_STATUS_OK: M2VStatus = 0;
/// The metallib or AIR is malformed.
pub const M2V_STATUS_INVALID_INPUT: M2VStatus = 1;
/// A descriptor or a description asks for what Metal or the input does not have, such as a function
/// of a name the library does not hold.
pub const M2V_STATUS_INVALID_DESCRIPTOR: M2VStatus = 2;
/// The input is valid and is not translated for this device; the error says what would make it so.
pub const M2V_STATUS_UNSUPPORTED: M2VStatus = 3;
/// The input is larger than the library takes, on every machine alike.
pub const M2V_STATUS_LIMIT_EXCEEDED: M2VStatus = 4;
/// The translation needs something the descriptor did not give.
pub const M2V_STATUS_NEEDS_INPUT: M2VStatus = 5;
/// The budget's time passed.
pub const M2V_STATUS_BUDGET: M2VStatus = 6;
/// The budget's cancel token was cancelled.
pub const M2V_STATUS_CANCELLED: M2VStatus = 7;
/// A fault of the library's own, which it found itself.
pub const M2V_STATUS_INTERNAL: M2VStatus = 8;
/// A `NULL` or a number the call cannot take, or a `struct_size` of no version.
pub const M2V_STATUS_INVALID_ARGUMENT: M2VStatus = 9;
/// Stored bytes that are no artifact, or one of another version or device: compile again.
pub const M2V_STATUS_INVALID_ARTIFACT: M2VStatus = 10;
/// A fault of the library's own that ended the call; its objects can still be destroyed.
pub const M2V_STATUS_PANIC: M2VStatus = 11;
/// An error this version of the C interface has no status for.
pub const M2V_STATUS_OTHER: M2VStatus = 12;

/// What an [`M2VLocation`](crate::error::M2VLocation) names: the members that hold.
pub type M2VLocationKind = u32;

/// A place the error's message alone describes, such as a byte of the container.
pub const M2V_LOCATION_KIND_OTHER: M2VLocationKind = 0;
/// `function`, and where stated `block` and `instruction`.
pub const M2V_LOCATION_KIND_FUNCTION: M2VLocationKind = 1;
/// The metadata: where stated `function` and `argument`.
pub const M2V_LOCATION_KIND_METADATA: M2VLocationKind = 2;
/// The render pipeline descriptor.
pub const M2V_LOCATION_KIND_RENDER_PIPELINE: M2VLocationKind = 3;

/// The list of `MTLLinkedFunctions` a linked function is of.
pub type M2VLinkedList = u32;

/// `functions`.
pub const M2V_LINKED_LIST_FUNCTIONS: M2VLinkedList = 0;
/// `binaryFunctions`.
pub const M2V_LINKED_LIST_BINARY_FUNCTIONS: M2VLinkedList = 1;
/// `privateFunctions`.
pub const M2V_LINKED_LIST_PRIVATE_FUNCTIONS: M2VLinkedList = 2;
/// `groups`, under the function's `group`.
pub const M2V_LINKED_LIST_GROUP: M2VLinkedList = 3;

/// The kinds of pipeline an [`M2VPipeline`](crate::pipeline::M2VPipeline) is.
pub type M2VPipelineKind = u32;

/// One compute stage: a kernel's, or a tile function's.
pub const M2V_PIPELINE_KIND_COMPUTE: M2VPipelineKind = 1;
/// Graphics stages.
pub const M2V_PIPELINE_KIND_RENDER: M2VPipelineKind = 2;

numbers! {
    /// An attachment of a render pipeline.
    M2VAttachment, attachment, m2v_attachment_name: open Attachment {
        Color = 1,
        Depth = 2,
        Stencil = 3,
    }
}

numbers! {
    /// Where a refusal comes from.
    M2VRefusalBasis, refusal_basis, m2v_refusal_basis_name: open RefusalBasis {
        /// Metal refuses it, as Apple documents or as its own message says.
        MetalDocumented = 1,
        /// Metal refuses it, as measured.
        MetalMeasured = 2,
        /// This library's own gap, cap or deadline.
        Ours = 3,
        /// The Vulkan device, or every one, lacks the mechanism.
        Device = 4,
    }
}

numbers! {
    /// The type of a function of a library (`MTLFunctionType`, and the kinds it has no type for).
    M2VFunctionStage, function_stage, m2v_function_stage_name: open FunctionStage {
        Vertex = 1,
        Fragment = 2,
        Kernel = 3,
        Visible = 4,
        Extern = 5,
        Intersection = 6,
        Mesh = 7,
        Object = 8,
        Exported = 9,
    }
}

numbers! {
    /// The type of a library (`MTLLibraryType`).
    M2VLibraryType, library_type, m2v_library_type_name: open LibraryType {
        Executable = 1,
        Dynamic = 2,
    }
}

numbers! {
    /// A stage of a pipeline, as Metal has it.
    M2VStage, stage, m2v_stage_name: open Stage {
        Vertex = 1,
        Fragment = 2,
        Kernel = 3,
        Object = 4,
        Mesh = 5,
    }
}

numbers! {
    /// Which of Metal's argument tables an index counts in.
    M2VSlotClass, slot_class, m2v_slot_class_name: closed SlotClass {
        /// `[[buffer(n)]]`.
        Buffer = 1,
        /// `[[texture(n)]]`.
        Texture = 2,
        /// `[[sampler(n)]]`.
        Sampler = 3,
    }
}

numbers! {
    /// What feeds a descriptor binding.
    M2VBindingSource, binding_source, m2v_binding_source_name: open BindingSource {
        /// The buffer bound at the binding's `slot`.
        Buffer = 1,
        /// An array of descriptors that every pipeline shares: element `i` is the texture or sampler
        /// whose resource ID holds index `i`.
        IdentityArray = 2,
        /// The acceleration structure bound at the binding's `slot`, of its `level`.
        AccelerationStructure = 3,
        /// The input attachment of colour `index`.
        InputAttachment = 4,
    }
}

numbers! {
    /// Which level of an acceleration structure a kernel takes.
    M2VAccelerationStructureLevel, acceleration_structure_level,
    m2v_acceleration_structure_level_name: open AccelerationStructureLevel {
        Primitive = 1,
        Instance = 2,
    }
}

numbers! {
    /// How a function reaches a buffer slot.
    M2VBufferForm, buffer_form, m2v_buffer_form_name: open BufferForm {
        /// At a device address, which the program pushes.
        Psb = 1,
        /// Through a descriptor of set 0.
        Descriptor = 2,
    }
}

numbers! {
    /// What a buffer slot holds.
    M2VBufferKind, buffer_kind, m2v_buffer_kind_name: open BufferKind {
        Buffer = 1,
        VisibleFunctionTable = 2,
        IntersectionFunctionTable = 3,
    }
}

numbers! {
    /// The numeric type a texture is read or written as.
    M2VSampledType, sampled_type, m2v_sampled_type_name: open SampledType {
        Float = 1,
        Sint = 2,
        Uint = 3,
        Uint64 = 4,
    }
}

numbers! {
    /// A value the program pushes, or writes into the stage's parameter block, before a dispatch or a
    /// draw. `docs/API.md`, section 5, has each one's rule.
    M2VPushFieldKind, push_field_kind, m2v_push_field_kind_name: open PushField {
        /// 8 bytes: the device address of the stage's parameter block, which holds the fields that do
        /// not fit the push window.
        ArgumentTableAddress = 1,
        /// 8 bytes: the address of an indirect execution's range.
        IndirectRange = 2,
        /// 4 bytes: the indirect command the draw is, counted in its part.
        IndirectSequence = 3,
        /// 4 bytes: the first command of the part of an indirect execution.
        IndirectBase = 4,
        /// 8 bytes: the address of the indirect commands' records.
        IndirectRecords = 5,
        /// 4 bytes: how those records lie.
        IndirectLayout = 6,
        /// The dispatch's region: its first threadgroup, the threadgroup size, the threads per grid.
        DispatchRegion = 7,
        /// 8 bytes: the address of the three threadgroup counts of an indirect dispatch.
        GroupCountsAddress = 8,
        /// 4 bytes: from the first byte of the slot's descriptor to the slot's address.
        SlotBindOffset = 9,
        /// 4 bytes: what a fragment writes as its stencil, for each face.
        StencilFaces = 10,
        /// 4 bytes: the element through which colour `index` is read, as `sampled_type`.
        FetchedColor = 11,
        /// 4 bytes: the element through which colour `index`'s second plane is read.
        FetchedPlane = 12,
        /// 8 bytes: a buffer slot's address less 2^31, modulo 2^64; a texture or sampler slot's
        /// resource ID.
        SlotGuestBase = 13,
        /// 4 bytes: the stride of the vertex buffer at `index`.
        VertexBufferStride = 14,
        /// 8 bytes: the address of the stage-in region.
        StageInRegionAddress = 15,
        /// 4 bytes: the tessellation factor buffer's instance stride.
        TessellationFactorInstanceStride = 16,
        /// 4 bytes: the tessellation factor scale.
        TessellationFactorScale = 17,
        /// 4 bytes: the draw's control points a patch.
        PatchControlPoints = 18,
        /// 4 bytes: the mip levels of the slot's storage texture.
        TextureLevels = 19,
        /// 4 bytes: the first element of the run that holds its levels.
        TextureLevelBase = 20,
        /// 4 bytes: the first element of the run of its 64-bit views.
        TextureWordBase = 21,
        /// 4 bytes: the instance count of the slot's acceleration structure.
        InstanceCount = 22,
        /// 4 bytes: the encoder's viewport count.
        ViewportCount = 23,
        /// 4 bytes: the pass's `renderTargetArrayLength`.
        RenderTargetArrayLength = 24,
        /// 4 bytes: the stride the kernel's buffer at `index` is bound with.
        StageInStride = 25,
        /// 16 bytes: the draw's depth range fold.
        DepthRangeFold = 26,
        /// 16 bytes: the draw's viewport fold.
        ViewportFold = 27,
        /// 4 bytes: the channel widths of the slot's integer texture.
        TextureIntegerChannels = 28,
        /// 4 bytes: how a bicubic filter treats the slot's texels.
        BicubicTexels = 29,
        /// 8 bytes: the pitch and size of the slot's texture as rows of its buffer.
        TextureRows = 30,
        /// 4 bytes: the alpha test's reference.
        AlphaTestReference = 31,
        /// 16 bytes: the encoder's blend colour.
        BlendColor = 32,
        /// 16 bytes: where the pass's samples lie.
        SamplePositions = 33,
        /// 4 bytes: the element of the sampler the function states itself (`sampler_words`).
        ConstexprSampler = 34,
        /// 8 bytes: the address of the tessellation factors.
        TessellationFactorAddress = 35,
        /// 8 bytes: the address of the patch indices.
        PatchIndexAddress = 36,
        /// 8 bytes: the address of the control point indices.
        ControlPointIndexAddress = 37,
        /// 8 bytes: the address of the kernel's private memory.
        PrivateArenaAddress = 38,
        /// 8 bytes: the address of the stage's constant data.
        ConstantDataAddress = 39,
        /// 8 bytes: the address of the texture buffers' swizzle table.
        TexelSwizzles = 40,
        /// 8 bytes: the address of the textures' level table.
        HandleLevels = 41,
        /// 8 bytes: the address of the table of 64-bit views.
        HandleWords = 42,
        /// 16 bytes: the address and width of the slot's texture buffer.
        TexelBufferMemory = 43,
        /// 4 bytes: the width and height of the slot's texture.
        TextureSize = 44,
        /// 8 bytes: the address of an indirect command buffer's header, for its strides.
        CommandStrides = 45,
        /// 8 bytes: the address of an indirect command buffer's header.
        CommandHeader = 46,
        /// 8 bytes: the address of 64 bytes of zeros that nothing writes.
        ZeroAddress = 47,
        /// 8 bytes: the bytes of the slot's buffer before its bind offset, then the buffer's length.
        SlotBounds = 48,
        /// 4 bytes of zeros.
        TailWord = 49,
        /// The folds of every viewport.
        ViewportFolds = 50,
        /// The parameters of a kernel of the library's own.
        OwnBlock = 51,
    }
}

numbers! {
    /// The patch a post-tessellation vertex function takes.
    M2VPatchDomain, patch_domain, m2v_patch_domain_name: open PatchDomain {
        Triangle = 1,
        Quad = 2,
    }
}

numbers! {
    /// The order the channels of Metal's blend colour are set in as the blend constants.
    M2VBlendColorOrder, blend_color_order, m2v_blend_color_order_name: open BlendColorOrder {
        /// Red, green, blue, alpha.
        Metal = 1,
        /// Blue, green, red, alpha.
        Exchanged = 2,
        /// Alpha, red, green, blue.
        Rotated = 3,
    }
}

numbers! {
    /// What a specialization constant is given.
    M2VSpecKey, spec_key, m2v_spec_key_name: open SpecKey {
        /// Metal's threads per threadgroup on `axis`.
        LocalSize = 1,
        /// Their product.
        FlatLocalSize = 2,
        /// Whether the dispatch states its grid and region in push fields.
        MultiRegion = 3,
        /// The length of threadgroup memory argument `index`.
        TgLength = 4,
        /// The rasterization sample count.
        SampleCount = 5,
        /// The encoder's vertex amplification count.
        AmplificationCount = 6,
        /// The encoder's imageblock width.
        ImageblockWidth = 7,
        /// The encoder's imageblock height.
        ImageblockHeight = 8,
        /// An object function's threads per threadgroup on `axis`.
        ObjectLocalSize = 9,
        /// Their product.
        ObjectFlatLocalSize = 10,
        /// An object function's `MultiRegion`.
        ObjectMultiRegion = 11,
        /// Whether the threadgroup runs as one row.
        DeepThreadgroup = 12,
        /// The Vulkan workgroup's size on `axis`.
        WorkgroupSize = 13,
        /// Whether `stage`'s texture buffers may be held as words.
        TexelBufferWords = 14,
        /// Whether `stage` reads textures that are rows of their buffers.
        TextureRows = 15,
        /// Whether the pipeline draws points.
        PointClass = 16,
        /// Whether the pipeline draws triangles that may be filled as points.
        PolygonPoints = 17,
        /// Whether the GPU alone counts the dispatch's threadgroups.
        CountedGroups = 18,
    }
}

numbers! {
    /// A fact the pipeline takes of the dispatch or draw that runs it. `docs/API.md`, section 5, has
    /// each one's rule.
    M2VRuntimeFactKind, runtime_fact_kind, m2v_runtime_fact_kind_name: open RuntimeFact {
        /// Every region's local size is a multiple of `values[0]`.
        LocalSizeConstraint = 1,
        /// The slot's texture is viewed in the shape the slot declares.
        ImageViewShape = 2,
        /// `values[0]` bytes of workgroup memory for each 32 threads, beside an arena of `values[1]`.
        SimdgroupEmulation = 3,
        /// `values[0]` bytes of workgroup memory for each pixel of the imageblock.
        ImageblockSize = 4,
        /// The kernel is a tile function.
        TileFunction = 5,
        /// The slot's storage texture takes the numeric type of its pixel format.
        StorageTextureNumericType = 6,
        /// The kernel reads the instance count of the slot's acceleration structure.
        AccelerationStructureInstanceCount = 7,
        /// 4 bytes of workgroup memory for a vote.
        PredicationVote = 8,
        /// The stage was compiled for a call stack `values[0]` deep.
        CallStackDepth = 9,
        /// The kernel was compiled in OpenCL mode.
        OpenClMode = 10,
        /// The tile function was compiled for threadgroups of the tile's size (`values[0]` 1) or not.
        TileThreadgroup = 11,
        /// An object function's static threadgroup memory, `values[0]`, and payload, `values[1]`.
        ObjectThreadgroupArena = 12,
        /// Each draw of a multi-draw renders through the viewport of its index.
        RegionViewports = 13,
        /// The slot's address is a multiple of `values[0]`.
        AddressAlignment = 14,
        /// The kernel runs its grid in tiles.
        GridTiles = 15,
        /// `values[0]` bytes of the program's memory for each invocation.
        PrivateArena = 16,
        /// The stencil is written to colour `values[0]`.
        StencilValues = 17,
        /// The pipeline is made with robust buffer access 2 for storage buffers.
        RobustStorageBuffers = 18,
        /// The function copies render commands.
        CommandCopies = 19,
        /// The kernel copies compute commands.
        DispatchCopies = 20,
        /// The kernel gives a command its compute pipeline state.
        EncodedDispatchState = 21,
        /// The function gives a command its render pipeline state.
        EncodedDrawState = 22,
        /// The kernel encodes a dispatch of `values[0..3]` threads a threadgroup, in threads where
        /// `values[3]` is 1.
        EncodedDispatch = 23,
        /// The kernel sets threadgroup memory `values[0]` to `values[1]` bytes.
        EncodedThreadgroupMemory = 24,
        /// The function encodes a draw of Metal's primitive type `values[0]`, indexed where
        /// `values[1]` is 1.
        EncodedDraw = 25,
        /// The function encodes `stage`'s threadgroup of `values[0..3]` threads.
        EncodedMeshThreadgroup = 26,
        /// The function sets object threadgroup memory `values[0]` to `values[1]` bytes.
        EncodedObjectMemory = 27,
        /// The kernel sets or clears a compute command's barrier.
        EncodedBarrier = 28,
        /// The function sets or clears a render command's barrier.
        EncodedDrawBarrier = 29,
    }
}

numbers! {
    /// What an input asked for that is refused: a feature of Metal, or a construct of AIR.
    M2VFeature, feature, m2v_feature_name: open Feature {
        LibraryKind = 1,
        Stage = 2,
        AddressSpace = 3,
        ModuleRecord = 4,
        Instruction = 5,
        Type = 6,
        CallingConvention = 7,
        UnknownIntrinsic = 8,
        AgxUnmodeled = 9,
        StaticInitializer = 10,
        Recursion = 11,
        DynamicCall = 12,
        InlineAsm = 13,
        Linking = 14,
        SimdWidth = 15,
        PartialThreadgroups = 16,
        ComputeDerivatives = 17,
        QuadOperations = 18,
        SimdgroupMatrix = 19,
        SimdgroupMatrix16x16x16 = 20,
        ArgumentBufferTextures = 21,
        ArgumentBufferObjects = 22,
        DereferenceLoadedPointer = 23,
        HandleAsPointer = 24,
        ConstantGlobalEscaping = 25,
        ThreadgroupMemorySize = 26,
        ZeroedThreadgroupMemory = 27,
        CoherentMemory = 28,
        Int64Atomics = 29,
        ImageAtomics = 30,
        DescriptorCount = 31,
        Float64Arithmetic = 32,
        Format = 33,
        MinLodClamp = 34,
        TexelOffset = 35,
        GatherExtended = 36,
        StorageImageMultisample = 37,
        StorageTextureInVertexStage = 38,
        CubeArray = 39,
        SamplerAnisotropy = 40,
        SamplerLodBias = 41,
        SamplerCompare = 42,
        PixelSamplerCompare = 43,
        RasterOrderGroups = 44,
        FramebufferFetch = 45,
        PrimitiveId = 46,
        VertexAmplification = 47,
        LayeredRendering = 48,
        ClipDistance = 49,
        DualSourceBlending = 50,
        Barycentrics = 51,
        PerVertexValues = 52,
        CubeAtomics = 53,
        StencilExport = 54,
        SampleRateShading = 55,
        PullModelInterpolation = 56,
        PixelCoverageAtSampleRate = 57,
        InterfaceComponents = 58,
        UnmatchedVarying = 59,
        VertexStepRate = 60,
        VertexInputLayout = 61,
        Tessellation = 62,
        MeshShading = 63,
        TileShading = 64,
        Imageblocks = 65,
        RayTracing = 66,
        Tensors = 67,
        RasterizationRateMap = 68,
        GpuEncodedIndirectCommands = 69,
        VulkanVersion = 70,
        PushWindow = 71,
        IdentityDomains = 72,
        Constant = 73,
        Attribute = 74,
        BitcodeRecord = 75,
        SyncScope = 76,
        SubgroupOperations = 77,
        DirectCall = 78,
        Lowering = 79,
        SamplerAddressMode = 80,
        AlphaToOne = 81,
        StageStoresAndAtomics = 82,
        FunctionConstantArgument = 83,
        SamplerBicubicFilter = 84,
        IntersectionFunctionTable = 85,
        IndependentBlending = 86,
        RasterSampleCount = 87,
        TriangleFillLines = 88,
        TriangleFillPoints = 89,
        DepthClipClamp = 90,
        ConstantAlphaBlendFactor = 91,
        PrivateMemory = 92,
        Reflection = 93,
        IndirectRenderState = 94,
        GlobalBuiltinInFragment = 95,
        PrivateRenderState = 96,
        ProgramScopeSharedSlot = 97,
        ProgramScopeRead = 98,
        ExternalInitialization = 99,
        GenericPointer = 100,
        PostDepthCoverage = 101,
    }
}

/// Metal's enumerations the header takes, each with Metal's names and numbers: the header's
/// `M2VPixelFormatRGBA8Unorm` is `MTLPixelFormatRGBA8Unorm`. `header.py` reads their enumerators where
/// the translator's own are generated (`metal/generated.rs`); here the compiler holds that each is
/// one of its types.
macro_rules! metal_numbers {
    ($($(#[$meta:meta])* $name:ident = $of:ident,)*) => {
        $(
            $(#[$meta])*
            pub type $name = u32;
            const _: &str = translator::metal::$of::METAL_NAME;
        )*
    };
}

metal_numbers! {
    /// `MTLDataType`: the type of a function constant.
    M2VDataType = DataType,
    /// `MTLTextureType`.
    M2VTextureType = TextureType,
    /// `MTLArgumentBuffersTier`.
    M2VArgumentBuffersTier = ArgumentBuffersTier,
    /// `MTLReadWriteTextureTier`.
    M2VReadWriteTextureTier = ReadWriteTextureTier,
    /// `MTLMutability`.
    M2VMutability = Mutability,
    /// `MTLAttributeFormat`: of a kernel's stage-in attribute.
    M2VAttributeFormat = AttributeFormat,
    /// `MTLStepFunction`: of a kernel's stage-in layout.
    M2VStepFunction = StepFunction,
    /// `MTLIndexType`.
    M2VIndexType = IndexType,
    /// `MTLPixelFormat`.
    M2VPixelFormat = PixelFormat,
    /// `MTLBlendFactor`.
    M2VBlendFactor = BlendFactor,
    /// `MTLBlendOperation`.
    M2VBlendOperation = BlendOperation,
    /// `MTLColorWriteMask`: bits.
    M2VColorWriteMask = ColorWriteMask,
    /// `MTLVertexFormat`.
    M2VVertexFormat = VertexFormat,
    /// `MTLVertexStepFunction`.
    M2VVertexStepFunction = VertexStepFunction,
    /// `MTLPrimitiveTopologyClass`.
    M2VPrimitiveTopologyClass = PrimitiveTopologyClass,
    /// `MTLWinding`.
    M2VWinding = Winding,
    /// `MTLTessellationPartitionMode`.
    M2VTessellationPartitionMode = TessellationPartitionMode,
    /// `MTLTessellationFactorFormat`.
    M2VTessellationFactorFormat = TessellationFactorFormat,
    /// `MTLTessellationFactorStepFunction`.
    M2VTessellationFactorStepFunction = TessellationFactorStepFunction,
    /// `MTLTessellationControlPointIndexType`.
    M2VTessellationControlPointIndexType = TessellationControlPointIndexType,
}
