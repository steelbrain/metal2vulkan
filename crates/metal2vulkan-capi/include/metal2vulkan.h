/*
 * metal2vulkan: Metal shaders on Vulkan.
 *
 * Written from the sources of crates/metal2vulkan-capi by scripts/capi-header/header.py; do not
 * edit. The guide is docs/C-API.md in https://github.com/steelbrain/metal2vulkan.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
 *
 * What holds of every function:
 *
 * - A function that can fail returns an `M2VStatus`, `M2VStatusOK` for success. It writes what it
 *   makes at its last pointers, and a failure leaves those as they were.
 * - A function with `create` in its name gives a handle, which the caller destroys once, with the
 *   handle's own function; `NULL` is nothing to destroy. No handle keeps another alive or needs one
 *   alive, so they are destroyed in any order.
 * - Memory the library points to belongs to the handle it was asked of and lasts as long as that
 *   one. Memory the caller points to is read during the call alone.
 * - A handle that is not one the library gave, or is destroyed already, is undefined behaviour, as a
 *   pointer to nothing is. A `NULL` where the function wants an object is
 *   `M2VStatusInvalidArgument`, and of a function that returns a value its empty one: 0, `NULL` or
 *   no text.
 * - An enumeration's 0, `...Other`, is a value this version has no number for.
 * - A structure's first member is its size, which the caller sets (`M2V_INIT`): a library that is
 *   newer than the program then reads and writes no more than the program knows.
 */
#ifndef METAL2VULKAN_H
#define METAL2VULKAN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Makes the structure `*of` zeros, which are its defaults, and states its size. */
#define M2V_INIT(of) (memset((of), 0, sizeof(*(of))), (of)->struct_size = (uint32_t)sizeof(*(of)))

/* The header's version; `m2v_version` is the library's. */
#define M2V_VERSION_MAJOR 0
#define M2V_VERSION_MINOR 2
#define M2V_VERSION_PATCH 0
#define M2V_VERSION \
    (((uint32_t)M2V_VERSION_MAJOR << 22) | ((uint32_t)M2V_VERSION_MINOR << 12) | \
     (uint32_t)M2V_VERSION_PATCH)

/* A number that is not stated. */
#define M2V_NONE UINT32_MAX

/* ---- Handles --------------------------------------------------------------------------------- */

/*
 * Why a call failed. Immutable: any thread may read it.
 *
 * A function with a parameter `M2VError **error` writes one there when it fails and the parameter is
 * not `NULL`; the caller destroys it with `m2v_error_destroy`. A success writes nothing.
 */
typedef struct M2VError M2VError;

/*
 * Ends a translation from another thread. Any thread may use it, while a translation runs under it
 * too.
 */
typedef struct M2VCancelToken M2VCancelToken;

/*
 * A library (`MTLLibrary`): the functions of a metallib or of an AIR module. Immutable: any thread
 * may use it.
 */
typedef struct M2VLibrary M2VLibrary;

/*
 * A function of a library (`MTLFunction`), which keeps its own module, not the library: either may be
 * destroyed first. Immutable: any thread may use it.
 */
typedef struct M2VFunction M2VFunction;

/* The values of function constants (`MTLFunctionConstantValues`). Changed by one thread at a time. */
typedef struct M2VFunctionConstantValues M2VFunctionConstantValues;

/*
 * A Vulkan physical device, as the program creates its `VkDevice` of it. Changed by one thread at a
 * time.
 */
typedef struct M2VDeviceDescription M2VDeviceDescription;

/*
 * The device pipelines are translated for. Immutable: any thread may use it, and several may
 * translate with it at once.
 */
typedef struct M2VDevice M2VDevice;

/* Features and extensions to enable together. Changed by one thread at a time. */
typedef struct M2VEnableSet M2VEnableSet;

/*
 * A translated pipeline: what a program makes its Vulkan pipeline of, and what it binds for each
 * dispatch or draw. It keeps nothing of what it was made of. Immutable: any thread may use it.
 *
 * What a function writes of it, words and text among it, lasts as long as the pipeline.
 */
typedef struct M2VPipeline M2VPipeline;

/*
 * Bytes the library made, a multiple of 4 at an address that is one. Immutable: any thread may read
 * them.
 */
typedef struct M2VBlob M2VBlob;

/* ---- Enumerations ---------------------------------------------------------------------------- */

/* An attachment of a render pipeline. */
typedef uint32_t M2VAttachment;
enum {
    M2VAttachmentOther = 0,
    M2VAttachmentColor = 1,
    M2VAttachmentDepth = 2,
    M2VAttachmentStencil = 3
};

/* Where a refusal comes from. */
typedef uint32_t M2VRefusalBasis;
enum {
    M2VRefusalBasisOther = 0,
    /* Metal refuses it, as Apple documents or as its own message says. */
    M2VRefusalBasisMetalDocumented = 1,
    /* Metal refuses it, as measured. */
    M2VRefusalBasisMetalMeasured = 2,
    /* This library's own gap, cap or deadline. */
    M2VRefusalBasisOurs = 3,
    /* The Vulkan device, or every one, lacks the mechanism. */
    M2VRefusalBasisDevice = 4
};

/* The type of a function of a library (`MTLFunctionType`, and the kinds it has no type for). */
typedef uint32_t M2VFunctionStage;
enum {
    M2VFunctionStageOther = 0,
    M2VFunctionStageVertex = 1,
    M2VFunctionStageFragment = 2,
    M2VFunctionStageKernel = 3,
    M2VFunctionStageVisible = 4,
    M2VFunctionStageExtern = 5,
    M2VFunctionStageIntersection = 6,
    M2VFunctionStageMesh = 7,
    M2VFunctionStageObject = 8,
    M2VFunctionStageExported = 9
};

/* The type of a library (`MTLLibraryType`). */
typedef uint32_t M2VLibraryType;
enum {
    M2VLibraryTypeOther = 0,
    M2VLibraryTypeExecutable = 1,
    M2VLibraryTypeDynamic = 2
};

/* A stage of a pipeline, as Metal has it. */
typedef uint32_t M2VStage;
enum {
    M2VStageOther = 0,
    M2VStageVertex = 1,
    M2VStageFragment = 2,
    M2VStageKernel = 3,
    M2VStageObject = 4,
    M2VStageMesh = 5
};

/* Which of Metal's argument tables an index counts in. */
typedef uint32_t M2VSlotClass;
enum {
    M2VSlotClassOther = 0,
    /* `[[buffer(n)]]`. */
    M2VSlotClassBuffer = 1,
    /* `[[texture(n)]]`. */
    M2VSlotClassTexture = 2,
    /* `[[sampler(n)]]`. */
    M2VSlotClassSampler = 3
};

/* What feeds a descriptor binding. */
typedef uint32_t M2VBindingSource;
enum {
    M2VBindingSourceOther = 0,
    /* The buffer bound at the binding's `slot`. */
    M2VBindingSourceBuffer = 1,
    /*
     * An array of descriptors that every pipeline shares: element `i` is the texture or sampler
     * whose resource ID holds index `i`.
     */
    M2VBindingSourceIdentityArray = 2,
    /* The acceleration structure bound at the binding's `slot`, of its `level`. */
    M2VBindingSourceAccelerationStructure = 3,
    /* The input attachment of colour `index`. */
    M2VBindingSourceInputAttachment = 4
};

/* Which level of an acceleration structure a kernel takes. */
typedef uint32_t M2VAccelerationStructureLevel;
enum {
    M2VAccelerationStructureLevelOther = 0,
    M2VAccelerationStructureLevelPrimitive = 1,
    M2VAccelerationStructureLevelInstance = 2
};

/* How a function reaches a buffer slot. */
typedef uint32_t M2VBufferForm;
enum {
    M2VBufferFormOther = 0,
    /* At a device address, which the program pushes. */
    M2VBufferFormPsb = 1,
    /* Through a descriptor of set 0. */
    M2VBufferFormDescriptor = 2
};

/* What a buffer slot holds. */
typedef uint32_t M2VBufferKind;
enum {
    M2VBufferKindOther = 0,
    M2VBufferKindBuffer = 1,
    M2VBufferKindVisibleFunctionTable = 2,
    M2VBufferKindIntersectionFunctionTable = 3
};

/* The numeric type a texture is read or written as. */
typedef uint32_t M2VSampledType;
enum {
    M2VSampledTypeOther = 0,
    M2VSampledTypeFloat = 1,
    M2VSampledTypeSint = 2,
    M2VSampledTypeUint = 3,
    M2VSampledTypeUint64 = 4
};

/*
 * A value the program pushes, or writes into the stage's parameter block, before a dispatch or a
 * draw. `docs/API.md`, section 5, has each one's rule.
 */
typedef uint32_t M2VPushFieldKind;
enum {
    M2VPushFieldKindOther = 0,
    /*
     * 8 bytes: the device address of the stage's parameter block, which holds the fields that do
     * not fit the push window.
     */
    M2VPushFieldKindArgumentTableAddress = 1,
    /* 8 bytes: the address of an indirect execution's range. */
    M2VPushFieldKindIndirectRange = 2,
    /* 4 bytes: the indirect command the draw is, counted in its part. */
    M2VPushFieldKindIndirectSequence = 3,
    /* 4 bytes: the first command of the part of an indirect execution. */
    M2VPushFieldKindIndirectBase = 4,
    /* 8 bytes: the address of the indirect commands' records. */
    M2VPushFieldKindIndirectRecords = 5,
    /* 4 bytes: how those records lie. */
    M2VPushFieldKindIndirectLayout = 6,
    /* The dispatch's region: its first threadgroup, the threadgroup size, the threads per grid. */
    M2VPushFieldKindDispatchRegion = 7,
    /* 8 bytes: the address of the three threadgroup counts of an indirect dispatch. */
    M2VPushFieldKindGroupCountsAddress = 8,
    /* 4 bytes: from the first byte of the slot's descriptor to the slot's address. */
    M2VPushFieldKindSlotBindOffset = 9,
    /* 4 bytes: what a fragment writes as its stencil, for each face. */
    M2VPushFieldKindStencilFaces = 10,
    /* 4 bytes: the element through which colour `index` is read, as `sampled_type`. */
    M2VPushFieldKindFetchedColor = 11,
    /* 4 bytes: the element through which colour `index`'s second plane is read. */
    M2VPushFieldKindFetchedPlane = 12,
    /*
     * 8 bytes: a buffer slot's address less 2^31, modulo 2^64; a texture or sampler slot's
     * resource ID.
     */
    M2VPushFieldKindSlotGuestBase = 13,
    /* 4 bytes: the stride of the vertex buffer at `index`. */
    M2VPushFieldKindVertexBufferStride = 14,
    /* 8 bytes: the address of the stage-in region. */
    M2VPushFieldKindStageInRegionAddress = 15,
    /* 4 bytes: the tessellation factor buffer's instance stride. */
    M2VPushFieldKindTessellationFactorInstanceStride = 16,
    /* 4 bytes: the tessellation factor scale. */
    M2VPushFieldKindTessellationFactorScale = 17,
    /* 4 bytes: the draw's control points a patch. */
    M2VPushFieldKindPatchControlPoints = 18,
    /* 4 bytes: the mip levels of the slot's storage texture. */
    M2VPushFieldKindTextureLevels = 19,
    /* 4 bytes: the first element of the run that holds its levels. */
    M2VPushFieldKindTextureLevelBase = 20,
    /* 4 bytes: the first element of the run of its 64-bit views. */
    M2VPushFieldKindTextureWordBase = 21,
    /* 4 bytes: the instance count of the slot's acceleration structure. */
    M2VPushFieldKindInstanceCount = 22,
    /* 4 bytes: the encoder's viewport count. */
    M2VPushFieldKindViewportCount = 23,
    /* 4 bytes: the pass's `renderTargetArrayLength`. */
    M2VPushFieldKindRenderTargetArrayLength = 24,
    /* 4 bytes: the stride the kernel's buffer at `index` is bound with. */
    M2VPushFieldKindStageInStride = 25,
    /* 16 bytes: the draw's depth range fold. */
    M2VPushFieldKindDepthRangeFold = 26,
    /* 16 bytes: the draw's viewport fold. */
    M2VPushFieldKindViewportFold = 27,
    /* 4 bytes: the channel widths of the slot's integer texture. */
    M2VPushFieldKindTextureIntegerChannels = 28,
    /* 4 bytes: how a bicubic filter treats the slot's texels. */
    M2VPushFieldKindBicubicTexels = 29,
    /* 8 bytes: the pitch and size of the slot's texture as rows of its buffer. */
    M2VPushFieldKindTextureRows = 30,
    /* 4 bytes: the alpha test's reference. */
    M2VPushFieldKindAlphaTestReference = 31,
    /* 16 bytes: the encoder's blend colour. */
    M2VPushFieldKindBlendColor = 32,
    /* 16 bytes: where the pass's samples lie. */
    M2VPushFieldKindSamplePositions = 33,
    /* 4 bytes: the element of the sampler the function states itself (`sampler_words`). */
    M2VPushFieldKindConstexprSampler = 34,
    /* 8 bytes: the address of the tessellation factors. */
    M2VPushFieldKindTessellationFactorAddress = 35,
    /* 8 bytes: the address of the patch indices. */
    M2VPushFieldKindPatchIndexAddress = 36,
    /* 8 bytes: the address of the control point indices. */
    M2VPushFieldKindControlPointIndexAddress = 37,
    /* 8 bytes: the address of the kernel's private memory. */
    M2VPushFieldKindPrivateArenaAddress = 38,
    /* 8 bytes: the address of the stage's constant data. */
    M2VPushFieldKindConstantDataAddress = 39,
    /* 8 bytes: the address of the texture buffers' swizzle table. */
    M2VPushFieldKindTexelSwizzles = 40,
    /* 8 bytes: the address of the textures' level table. */
    M2VPushFieldKindHandleLevels = 41,
    /* 8 bytes: the address of the table of 64-bit views. */
    M2VPushFieldKindHandleWords = 42,
    /* 16 bytes: the address and width of the slot's texture buffer. */
    M2VPushFieldKindTexelBufferMemory = 43,
    /* 4 bytes: the width and height of the slot's texture. */
    M2VPushFieldKindTextureSize = 44,
    /* 8 bytes: the address of an indirect command buffer's header, for its strides. */
    M2VPushFieldKindCommandStrides = 45,
    /* 8 bytes: the address of an indirect command buffer's header. */
    M2VPushFieldKindCommandHeader = 46,
    /* 8 bytes: the address of 64 bytes of zeros that nothing writes. */
    M2VPushFieldKindZeroAddress = 47,
    /* 8 bytes: the bytes of the slot's buffer before its bind offset, then the buffer's length. */
    M2VPushFieldKindSlotBounds = 48,
    /* 4 bytes of zeros. */
    M2VPushFieldKindTailWord = 49,
    /* The folds of every viewport. */
    M2VPushFieldKindViewportFolds = 50,
    /* The parameters of a kernel of the library's own. */
    M2VPushFieldKindOwnBlock = 51
};

/* The patch a post-tessellation vertex function takes. */
typedef uint32_t M2VPatchDomain;
enum {
    M2VPatchDomainOther = 0,
    M2VPatchDomainTriangle = 1,
    M2VPatchDomainQuad = 2
};

/* The order the channels of Metal's blend colour are set in as the blend constants. */
typedef uint32_t M2VBlendColorOrder;
enum {
    M2VBlendColorOrderOther = 0,
    /* Red, green, blue, alpha. */
    M2VBlendColorOrderMetal = 1,
    /* Blue, green, red, alpha. */
    M2VBlendColorOrderExchanged = 2,
    /* Alpha, red, green, blue. */
    M2VBlendColorOrderRotated = 3
};

/* What a specialization constant is given. */
typedef uint32_t M2VSpecKey;
enum {
    M2VSpecKeyOther = 0,
    /* Metal's threads per threadgroup on `axis`. */
    M2VSpecKeyLocalSize = 1,
    /* Their product. */
    M2VSpecKeyFlatLocalSize = 2,
    /* Whether the dispatch states its grid and region in push fields. */
    M2VSpecKeyMultiRegion = 3,
    /* The length of threadgroup memory argument `index`. */
    M2VSpecKeyTgLength = 4,
    /* The rasterization sample count. */
    M2VSpecKeySampleCount = 5,
    /* The encoder's vertex amplification count. */
    M2VSpecKeyAmplificationCount = 6,
    /* The encoder's imageblock width. */
    M2VSpecKeyImageblockWidth = 7,
    /* The encoder's imageblock height. */
    M2VSpecKeyImageblockHeight = 8,
    /* An object function's threads per threadgroup on `axis`. */
    M2VSpecKeyObjectLocalSize = 9,
    /* Their product. */
    M2VSpecKeyObjectFlatLocalSize = 10,
    /* An object function's `MultiRegion`. */
    M2VSpecKeyObjectMultiRegion = 11,
    /* Whether the threadgroup runs as one row. */
    M2VSpecKeyDeepThreadgroup = 12,
    /* The Vulkan workgroup's size on `axis`. */
    M2VSpecKeyWorkgroupSize = 13,
    /* Whether `stage`'s texture buffers may be held as words. */
    M2VSpecKeyTexelBufferWords = 14,
    /* Whether `stage` reads textures that are rows of their buffers. */
    M2VSpecKeyTextureRows = 15,
    /* Whether the pipeline draws points. */
    M2VSpecKeyPointClass = 16,
    /* Whether the pipeline draws triangles that may be filled as points. */
    M2VSpecKeyPolygonPoints = 17,
    /* Whether the GPU alone counts the dispatch's threadgroups. */
    M2VSpecKeyCountedGroups = 18
};

/*
 * A fact the pipeline takes of the dispatch or draw that runs it. `docs/API.md`, section 5, has
 * each one's rule.
 */
typedef uint32_t M2VRuntimeFactKind;
enum {
    M2VRuntimeFactKindOther = 0,
    /* Every region's local size is a multiple of `values[0]`. */
    M2VRuntimeFactKindLocalSizeConstraint = 1,
    /* The slot's texture is viewed in the shape the slot declares. */
    M2VRuntimeFactKindImageViewShape = 2,
    /* `values[0]` bytes of workgroup memory for each 32 threads, beside an arena of `values[1]`. */
    M2VRuntimeFactKindSimdgroupEmulation = 3,
    /* `values[0]` bytes of workgroup memory for each pixel of the imageblock. */
    M2VRuntimeFactKindImageblockSize = 4,
    /* The kernel is a tile function. */
    M2VRuntimeFactKindTileFunction = 5,
    /* The slot's storage texture takes the numeric type of its pixel format. */
    M2VRuntimeFactKindStorageTextureNumericType = 6,
    /* The kernel reads the instance count of the slot's acceleration structure. */
    M2VRuntimeFactKindAccelerationStructureInstanceCount = 7,
    /* 4 bytes of workgroup memory for a vote. */
    M2VRuntimeFactKindPredicationVote = 8,
    /* The stage was compiled for a call stack `values[0]` deep. */
    M2VRuntimeFactKindCallStackDepth = 9,
    /* The kernel was compiled in OpenCL mode. */
    M2VRuntimeFactKindOpenClMode = 10,
    /* The tile function was compiled for threadgroups of the tile's size (`values[0]` 1) or not. */
    M2VRuntimeFactKindTileThreadgroup = 11,
    /* An object function's static threadgroup memory, `values[0]`, and payload, `values[1]`. */
    M2VRuntimeFactKindObjectThreadgroupArena = 12,
    /* Each draw of a multi-draw renders through the viewport of its index. */
    M2VRuntimeFactKindRegionViewports = 13,
    /* The slot's address is a multiple of `values[0]`. */
    M2VRuntimeFactKindAddressAlignment = 14,
    /* The kernel runs its grid in tiles. */
    M2VRuntimeFactKindGridTiles = 15,
    /* `values[0]` bytes of the program's memory for each invocation. */
    M2VRuntimeFactKindPrivateArena = 16,
    /* The stencil is written to colour `values[0]`. */
    M2VRuntimeFactKindStencilValues = 17,
    /* The pipeline is made with robust buffer access 2 for storage buffers. */
    M2VRuntimeFactKindRobustStorageBuffers = 18,
    /* The function copies render commands. */
    M2VRuntimeFactKindCommandCopies = 19,
    /* The kernel copies compute commands. */
    M2VRuntimeFactKindDispatchCopies = 20,
    /* The kernel gives a command its compute pipeline state. */
    M2VRuntimeFactKindEncodedDispatchState = 21,
    /* The function gives a command its render pipeline state. */
    M2VRuntimeFactKindEncodedDrawState = 22,
    /*
     * The kernel encodes a dispatch of `values[0..3]` threads a threadgroup, in threads where
     * `values[3]` is 1.
     */
    M2VRuntimeFactKindEncodedDispatch = 23,
    /* The kernel sets threadgroup memory `values[0]` to `values[1]` bytes. */
    M2VRuntimeFactKindEncodedThreadgroupMemory = 24,
    /*
     * The function encodes a draw of Metal's primitive type `values[0]`, indexed where
     * `values[1]` is 1.
     */
    M2VRuntimeFactKindEncodedDraw = 25,
    /* The function encodes `stage`'s threadgroup of `values[0..3]` threads. */
    M2VRuntimeFactKindEncodedMeshThreadgroup = 26,
    /* The function sets object threadgroup memory `values[0]` to `values[1]` bytes. */
    M2VRuntimeFactKindEncodedObjectMemory = 27,
    /* The kernel sets or clears a compute command's barrier. */
    M2VRuntimeFactKindEncodedBarrier = 28,
    /* The function sets or clears a render command's barrier. */
    M2VRuntimeFactKindEncodedDrawBarrier = 29
};

/* What an input asked for that is refused: a feature of Metal, or a construct of AIR. */
typedef uint32_t M2VFeature;
enum {
    M2VFeatureOther = 0,
    M2VFeatureLibraryKind = 1,
    M2VFeatureStage = 2,
    M2VFeatureAddressSpace = 3,
    M2VFeatureModuleRecord = 4,
    M2VFeatureInstruction = 5,
    M2VFeatureType = 6,
    M2VFeatureCallingConvention = 7,
    M2VFeatureUnknownIntrinsic = 8,
    M2VFeatureAgxUnmodeled = 9,
    M2VFeatureStaticInitializer = 10,
    M2VFeatureRecursion = 11,
    M2VFeatureDynamicCall = 12,
    M2VFeatureInlineAsm = 13,
    M2VFeatureLinking = 14,
    M2VFeatureSimdWidth = 15,
    M2VFeaturePartialThreadgroups = 16,
    M2VFeatureComputeDerivatives = 17,
    M2VFeatureQuadOperations = 18,
    M2VFeatureSimdgroupMatrix = 19,
    M2VFeatureSimdgroupMatrix16x16x16 = 20,
    M2VFeatureArgumentBufferTextures = 21,
    M2VFeatureArgumentBufferObjects = 22,
    M2VFeatureDereferenceLoadedPointer = 23,
    M2VFeatureHandleAsPointer = 24,
    M2VFeatureConstantGlobalEscaping = 25,
    M2VFeatureThreadgroupMemorySize = 26,
    M2VFeatureZeroedThreadgroupMemory = 27,
    M2VFeatureCoherentMemory = 28,
    M2VFeatureInt64Atomics = 29,
    M2VFeatureImageAtomics = 30,
    M2VFeatureDescriptorCount = 31,
    M2VFeatureFloat64Arithmetic = 32,
    M2VFeatureFormat = 33,
    M2VFeatureMinLodClamp = 34,
    M2VFeatureTexelOffset = 35,
    M2VFeatureGatherExtended = 36,
    M2VFeatureStorageImageMultisample = 37,
    M2VFeatureStorageTextureInVertexStage = 38,
    M2VFeatureCubeArray = 39,
    M2VFeatureSamplerAnisotropy = 40,
    M2VFeatureSamplerLodBias = 41,
    M2VFeatureSamplerCompare = 42,
    M2VFeaturePixelSamplerCompare = 43,
    M2VFeatureRasterOrderGroups = 44,
    M2VFeatureFramebufferFetch = 45,
    M2VFeaturePrimitiveId = 46,
    M2VFeatureVertexAmplification = 47,
    M2VFeatureLayeredRendering = 48,
    M2VFeatureClipDistance = 49,
    M2VFeatureDualSourceBlending = 50,
    M2VFeatureBarycentrics = 51,
    M2VFeaturePerVertexValues = 52,
    M2VFeatureCubeAtomics = 53,
    M2VFeatureStencilExport = 54,
    M2VFeatureSampleRateShading = 55,
    M2VFeaturePullModelInterpolation = 56,
    M2VFeaturePixelCoverageAtSampleRate = 57,
    M2VFeatureInterfaceComponents = 58,
    M2VFeatureUnmatchedVarying = 59,
    M2VFeatureVertexStepRate = 60,
    M2VFeatureVertexInputLayout = 61,
    M2VFeatureTessellation = 62,
    M2VFeatureMeshShading = 63,
    M2VFeatureTileShading = 64,
    M2VFeatureImageblocks = 65,
    M2VFeatureRayTracing = 66,
    M2VFeatureTensors = 67,
    M2VFeatureRasterizationRateMap = 68,
    M2VFeatureGpuEncodedIndirectCommands = 69,
    M2VFeatureVulkanVersion = 70,
    M2VFeaturePushWindow = 71,
    M2VFeatureIdentityDomains = 72,
    M2VFeatureConstant = 73,
    M2VFeatureAttribute = 74,
    M2VFeatureBitcodeRecord = 75,
    M2VFeatureSyncScope = 76,
    M2VFeatureSubgroupOperations = 77,
    M2VFeatureDirectCall = 78,
    M2VFeatureLowering = 79,
    M2VFeatureSamplerAddressMode = 80,
    M2VFeatureAlphaToOne = 81,
    M2VFeatureStageStoresAndAtomics = 82,
    M2VFeatureFunctionConstantArgument = 83,
    M2VFeatureSamplerBicubicFilter = 84,
    M2VFeatureIntersectionFunctionTable = 85,
    M2VFeatureIndependentBlending = 86,
    M2VFeatureRasterSampleCount = 87,
    M2VFeatureTriangleFillLines = 88,
    M2VFeatureTriangleFillPoints = 89,
    M2VFeatureDepthClipClamp = 90,
    M2VFeatureConstantAlphaBlendFactor = 91,
    M2VFeaturePrivateMemory = 92,
    M2VFeatureReflection = 93,
    M2VFeatureIndirectRenderState = 94,
    M2VFeatureGlobalBuiltinInFragment = 95,
    M2VFeaturePrivateRenderState = 96,
    M2VFeatureProgramScopeSharedSlot = 97,
    M2VFeatureProgramScopeRead = 98,
    M2VFeatureExternalInitialization = 99,
    M2VFeatureGenericPointer = 100,
    M2VFeaturePostDepthCoverage = 101
};

/* `MTLDataType`: the type of a function constant. */
typedef uint32_t M2VDataType;
enum {
    M2VDataTypeNone = 0,
    M2VDataTypeStruct = 1,
    M2VDataTypeArray = 2,
    M2VDataTypeFloat = 3,
    M2VDataTypeFloat2 = 4,
    M2VDataTypeFloat3 = 5,
    M2VDataTypeFloat4 = 6,
    M2VDataTypeFloat2x2 = 7,
    M2VDataTypeFloat2x3 = 8,
    M2VDataTypeFloat2x4 = 9,
    M2VDataTypeFloat3x2 = 10,
    M2VDataTypeFloat3x3 = 11,
    M2VDataTypeFloat3x4 = 12,
    M2VDataTypeFloat4x2 = 13,
    M2VDataTypeFloat4x3 = 14,
    M2VDataTypeFloat4x4 = 15,
    M2VDataTypeHalf = 16,
    M2VDataTypeHalf2 = 17,
    M2VDataTypeHalf3 = 18,
    M2VDataTypeHalf4 = 19,
    M2VDataTypeHalf2x2 = 20,
    M2VDataTypeHalf2x3 = 21,
    M2VDataTypeHalf2x4 = 22,
    M2VDataTypeHalf3x2 = 23,
    M2VDataTypeHalf3x3 = 24,
    M2VDataTypeHalf3x4 = 25,
    M2VDataTypeHalf4x2 = 26,
    M2VDataTypeHalf4x3 = 27,
    M2VDataTypeHalf4x4 = 28,
    M2VDataTypeInt = 29,
    M2VDataTypeInt2 = 30,
    M2VDataTypeInt3 = 31,
    M2VDataTypeInt4 = 32,
    M2VDataTypeUInt = 33,
    M2VDataTypeUInt2 = 34,
    M2VDataTypeUInt3 = 35,
    M2VDataTypeUInt4 = 36,
    M2VDataTypeShort = 37,
    M2VDataTypeShort2 = 38,
    M2VDataTypeShort3 = 39,
    M2VDataTypeShort4 = 40,
    M2VDataTypeUShort = 41,
    M2VDataTypeUShort2 = 42,
    M2VDataTypeUShort3 = 43,
    M2VDataTypeUShort4 = 44,
    M2VDataTypeChar = 45,
    M2VDataTypeChar2 = 46,
    M2VDataTypeChar3 = 47,
    M2VDataTypeChar4 = 48,
    M2VDataTypeUChar = 49,
    M2VDataTypeUChar2 = 50,
    M2VDataTypeUChar3 = 51,
    M2VDataTypeUChar4 = 52,
    M2VDataTypeBool = 53,
    M2VDataTypeBool2 = 54,
    M2VDataTypeBool3 = 55,
    M2VDataTypeBool4 = 56,
    M2VDataTypeTexture = 58,
    M2VDataTypeSampler = 59,
    M2VDataTypePointer = 60,
    M2VDataTypeR8Unorm = 62,
    M2VDataTypeR8Snorm = 63,
    M2VDataTypeR16Unorm = 64,
    M2VDataTypeR16Snorm = 65,
    M2VDataTypeRG8Unorm = 66,
    M2VDataTypeRG8Snorm = 67,
    M2VDataTypeRG16Unorm = 68,
    M2VDataTypeRG16Snorm = 69,
    M2VDataTypeRGBA8Unorm = 70,
    M2VDataTypeRGBA8Unorm_sRGB = 71,
    M2VDataTypeRGBA8Snorm = 72,
    M2VDataTypeRGBA16Unorm = 73,
    M2VDataTypeRGBA16Snorm = 74,
    M2VDataTypeRGB10A2Unorm = 75,
    M2VDataTypeRG11B10Float = 76,
    M2VDataTypeRGB9E5Float = 77,
    M2VDataTypeRenderPipeline = 78,
    M2VDataTypeComputePipeline = 79,
    M2VDataTypeIndirectCommandBuffer = 80,
    M2VDataTypeLong = 81,
    M2VDataTypeLong2 = 82,
    M2VDataTypeLong3 = 83,
    M2VDataTypeLong4 = 84,
    M2VDataTypeULong = 85,
    M2VDataTypeULong2 = 86,
    M2VDataTypeULong3 = 87,
    M2VDataTypeULong4 = 88,
    M2VDataTypeVisibleFunctionTable = 115,
    M2VDataTypeIntersectionFunctionTable = 116,
    M2VDataTypePrimitiveAccelerationStructure = 117,
    M2VDataTypeInstanceAccelerationStructure = 118,
    M2VDataTypeBFloat = 121,
    M2VDataTypeBFloat2 = 122,
    M2VDataTypeBFloat3 = 123,
    M2VDataTypeBFloat4 = 124,
    M2VDataTypeDepthStencilState = 139,
    M2VDataTypeTensor = 140,
    M2VDataTypeDouble = 89,
    M2VDataTypeDouble2 = 90,
    M2VDataTypeDouble3 = 91,
    M2VDataTypeDouble4 = 92,
    M2VDataTypeFloat8 = 93,
    M2VDataTypeFloat16 = 94,
    M2VDataTypeHalf8 = 95,
    M2VDataTypeHalf16 = 96,
    M2VDataTypeInt8 = 97,
    M2VDataTypeInt16 = 98,
    M2VDataTypeUInt8 = 99,
    M2VDataTypeUInt16 = 100,
    M2VDataTypeShort8 = 101,
    M2VDataTypeShort16 = 102,
    M2VDataTypeUShort8 = 103,
    M2VDataTypeUShort16 = 104,
    M2VDataTypeChar8 = 105,
    M2VDataTypeChar16 = 106,
    M2VDataTypeUChar8 = 107,
    M2VDataTypeUChar16 = 108,
    M2VDataTypeLong8 = 109,
    M2VDataTypeLong16 = 110,
    M2VDataTypeULong8 = 111,
    M2VDataTypeULong16 = 112,
    M2VDataTypeDouble8 = 113,
    M2VDataTypeDouble16 = 114
};

/* `MTLTextureType`. */
typedef uint32_t M2VTextureType;
enum {
    M2VTextureType1D = 0,
    M2VTextureType1DArray = 1,
    M2VTextureType2D = 2,
    M2VTextureType2DArray = 3,
    M2VTextureType2DMultisample = 4,
    M2VTextureTypeCube = 5,
    M2VTextureTypeCubeArray = 6,
    M2VTextureType3D = 7,
    M2VTextureType2DMultisampleArray = 8,
    M2VTextureTypeTextureBuffer = 9
};

/* `MTLArgumentBuffersTier`. */
typedef uint32_t M2VArgumentBuffersTier;
enum {
    M2VArgumentBuffersTier1 = 0,
    M2VArgumentBuffersTier2 = 1
};

/* `MTLReadWriteTextureTier`. */
typedef uint32_t M2VReadWriteTextureTier;
enum {
    M2VReadWriteTextureTierNone = 0,
    M2VReadWriteTextureTier1 = 1,
    M2VReadWriteTextureTier2 = 2
};

/* `MTLMutability`. */
typedef uint32_t M2VMutability;
enum {
    M2VMutabilityDefault = 0,
    M2VMutabilityMutable = 1,
    M2VMutabilityImmutable = 2
};

/* `MTLAttributeFormat`: of a kernel's stage-in attribute. */
typedef uint32_t M2VAttributeFormat;
enum {
    M2VAttributeFormatInvalid = 0,
    M2VAttributeFormatUChar2 = 1,
    M2VAttributeFormatUChar3 = 2,
    M2VAttributeFormatUChar4 = 3,
    M2VAttributeFormatChar2 = 4,
    M2VAttributeFormatChar3 = 5,
    M2VAttributeFormatChar4 = 6,
    M2VAttributeFormatUChar2Normalized = 7,
    M2VAttributeFormatUChar3Normalized = 8,
    M2VAttributeFormatUChar4Normalized = 9,
    M2VAttributeFormatChar2Normalized = 10,
    M2VAttributeFormatChar3Normalized = 11,
    M2VAttributeFormatChar4Normalized = 12,
    M2VAttributeFormatUShort2 = 13,
    M2VAttributeFormatUShort3 = 14,
    M2VAttributeFormatUShort4 = 15,
    M2VAttributeFormatShort2 = 16,
    M2VAttributeFormatShort3 = 17,
    M2VAttributeFormatShort4 = 18,
    M2VAttributeFormatUShort2Normalized = 19,
    M2VAttributeFormatUShort3Normalized = 20,
    M2VAttributeFormatUShort4Normalized = 21,
    M2VAttributeFormatShort2Normalized = 22,
    M2VAttributeFormatShort3Normalized = 23,
    M2VAttributeFormatShort4Normalized = 24,
    M2VAttributeFormatHalf2 = 25,
    M2VAttributeFormatHalf3 = 26,
    M2VAttributeFormatHalf4 = 27,
    M2VAttributeFormatFloat = 28,
    M2VAttributeFormatFloat2 = 29,
    M2VAttributeFormatFloat3 = 30,
    M2VAttributeFormatFloat4 = 31,
    M2VAttributeFormatInt = 32,
    M2VAttributeFormatInt2 = 33,
    M2VAttributeFormatInt3 = 34,
    M2VAttributeFormatInt4 = 35,
    M2VAttributeFormatUInt = 36,
    M2VAttributeFormatUInt2 = 37,
    M2VAttributeFormatUInt3 = 38,
    M2VAttributeFormatUInt4 = 39,
    M2VAttributeFormatInt1010102Normalized = 40,
    M2VAttributeFormatUInt1010102Normalized = 41,
    M2VAttributeFormatUChar4Normalized_BGRA = 42,
    M2VAttributeFormatUChar = 45,
    M2VAttributeFormatChar = 46,
    M2VAttributeFormatUCharNormalized = 47,
    M2VAttributeFormatCharNormalized = 48,
    M2VAttributeFormatUShort = 49,
    M2VAttributeFormatShort = 50,
    M2VAttributeFormatUShortNormalized = 51,
    M2VAttributeFormatShortNormalized = 52,
    M2VAttributeFormatHalf = 53,
    M2VAttributeFormatFloatRG11B10 = 54,
    M2VAttributeFormatFloatRGB9E5 = 55
};

/* `MTLStepFunction`: of a kernel's stage-in layout. */
typedef uint32_t M2VStepFunction;
enum {
    M2VStepFunctionConstant = 0,
    M2VStepFunctionPerVertex = 1,
    M2VStepFunctionPerInstance = 2,
    M2VStepFunctionPerPatch = 3,
    M2VStepFunctionPerPatchControlPoint = 4,
    M2VStepFunctionThreadPositionInGridX = 5,
    M2VStepFunctionThreadPositionInGridY = 6,
    M2VStepFunctionThreadPositionInGridXIndexed = 7,
    M2VStepFunctionThreadPositionInGridYIndexed = 8
};

/* `MTLIndexType`. */
typedef uint32_t M2VIndexType;
enum {
    M2VIndexTypeUInt16 = 0,
    M2VIndexTypeUInt32 = 1
};

/* `MTLPixelFormat`. */
typedef uint32_t M2VPixelFormat;
enum {
    M2VPixelFormatInvalid = 0,
    M2VPixelFormatA8Unorm = 1,
    M2VPixelFormatR8Unorm = 10,
    M2VPixelFormatR8Unorm_sRGB = 11,
    M2VPixelFormatR8Snorm = 12,
    M2VPixelFormatR8Uint = 13,
    M2VPixelFormatR8Sint = 14,
    M2VPixelFormatR16Unorm = 20,
    M2VPixelFormatR16Snorm = 22,
    M2VPixelFormatR16Uint = 23,
    M2VPixelFormatR16Sint = 24,
    M2VPixelFormatR16Float = 25,
    M2VPixelFormatRG8Unorm = 30,
    M2VPixelFormatRG8Unorm_sRGB = 31,
    M2VPixelFormatRG8Snorm = 32,
    M2VPixelFormatRG8Uint = 33,
    M2VPixelFormatRG8Sint = 34,
    M2VPixelFormatB5G6R5Unorm = 40,
    M2VPixelFormatA1BGR5Unorm = 41,
    M2VPixelFormatABGR4Unorm = 42,
    M2VPixelFormatBGR5A1Unorm = 43,
    M2VPixelFormatRGB8Unorm = 45,
    M2VPixelFormatRGB8Snorm = 46,
    M2VPixelFormatRGB8Uint = 47,
    M2VPixelFormatRGB8Sint = 48,
    M2VPixelFormatR32Uint = 53,
    M2VPixelFormatR32Sint = 54,
    M2VPixelFormatR32Float = 55,
    M2VPixelFormatRG16Unorm = 60,
    M2VPixelFormatRG16Snorm = 62,
    M2VPixelFormatRG16Uint = 63,
    M2VPixelFormatRG16Sint = 64,
    M2VPixelFormatRG16Float = 65,
    M2VPixelFormatRGBA8Unorm = 70,
    M2VPixelFormatRGBA8Unorm_sRGB = 71,
    M2VPixelFormatRGBA8Snorm = 72,
    M2VPixelFormatRGBA8Uint = 73,
    M2VPixelFormatRGBA8Sint = 74,
    M2VPixelFormatBGRA8Unorm = 80,
    M2VPixelFormatBGRA8Unorm_sRGB = 81,
    M2VPixelFormatRGB10A2Unorm = 90,
    M2VPixelFormatRGB10A2Uint = 91,
    M2VPixelFormatRG11B10Float = 92,
    M2VPixelFormatRGB9E5Float = 93,
    M2VPixelFormatBGR10A2Unorm = 94,
    M2VPixelFormatBGR10_XR = 554,
    M2VPixelFormatBGR10_XR_sRGB = 555,
    M2VPixelFormatRGB16Unorm = 95,
    M2VPixelFormatRGB16Snorm = 96,
    M2VPixelFormatRGB16Uint = 97,
    M2VPixelFormatRGB16Sint = 98,
    M2VPixelFormatRGB16Float = 99,
    M2VPixelFormatRG32Uint = 103,
    M2VPixelFormatRG32Sint = 104,
    M2VPixelFormatRG32Float = 105,
    M2VPixelFormatRGBA16Unorm = 110,
    M2VPixelFormatRGBA16Snorm = 112,
    M2VPixelFormatRGBA16Uint = 113,
    M2VPixelFormatRGBA16Sint = 114,
    M2VPixelFormatRGBA16Float = 115,
    M2VPixelFormatBGRA10_XR = 552,
    M2VPixelFormatBGRA10_XR_sRGB = 553,
    M2VPixelFormatRGB32Uint = 120,
    M2VPixelFormatRGB32Sint = 121,
    M2VPixelFormatRGB32Float = 122,
    M2VPixelFormatRGBA32Uint = 123,
    M2VPixelFormatRGBA32Sint = 124,
    M2VPixelFormatRGBA32Float = 125,
    M2VPixelFormatBC1_RGBA = 130,
    M2VPixelFormatBC1_RGBA_sRGB = 131,
    M2VPixelFormatBC2_RGBA = 132,
    M2VPixelFormatBC2_RGBA_sRGB = 133,
    M2VPixelFormatBC3_RGBA = 134,
    M2VPixelFormatBC3_RGBA_sRGB = 135,
    M2VPixelFormatBC4_RUnorm = 140,
    M2VPixelFormatBC4_RSnorm = 141,
    M2VPixelFormatBC5_RGUnorm = 142,
    M2VPixelFormatBC5_RGSnorm = 143,
    M2VPixelFormatBC6H_RGBFloat = 150,
    M2VPixelFormatBC6H_RGBUfloat = 151,
    M2VPixelFormatBC7_RGBAUnorm = 152,
    M2VPixelFormatBC7_RGBAUnorm_sRGB = 153,
    M2VPixelFormatPVRTC_RGB_2BPP = 160,
    M2VPixelFormatPVRTC_RGB_2BPP_sRGB = 161,
    M2VPixelFormatPVRTC_RGB_4BPP = 162,
    M2VPixelFormatPVRTC_RGB_4BPP_sRGB = 163,
    M2VPixelFormatPVRTC_RGBA_2BPP = 164,
    M2VPixelFormatPVRTC_RGBA_2BPP_sRGB = 165,
    M2VPixelFormatPVRTC_RGBA_4BPP = 166,
    M2VPixelFormatPVRTC_RGBA_4BPP_sRGB = 167,
    M2VPixelFormatEAC_R11Unorm = 170,
    M2VPixelFormatEAC_R11Snorm = 172,
    M2VPixelFormatEAC_RG11Unorm = 174,
    M2VPixelFormatEAC_RG11Snorm = 176,
    M2VPixelFormatEAC_RGBA8 = 178,
    M2VPixelFormatEAC_RGBA8_sRGB = 179,
    M2VPixelFormatETC2_RGB8 = 180,
    M2VPixelFormatETC2_RGB8_sRGB = 181,
    M2VPixelFormatETC2_RGB8A1 = 182,
    M2VPixelFormatETC2_RGB8A1_sRGB = 183,
    M2VPixelFormatASTC_4x4_sRGB = 186,
    M2VPixelFormatASTC_5x4_sRGB = 187,
    M2VPixelFormatASTC_5x5_sRGB = 188,
    M2VPixelFormatASTC_6x5_sRGB = 189,
    M2VPixelFormatASTC_6x6_sRGB = 190,
    M2VPixelFormatASTC_8x5_sRGB = 192,
    M2VPixelFormatASTC_8x6_sRGB = 193,
    M2VPixelFormatASTC_8x8_sRGB = 194,
    M2VPixelFormatASTC_10x5_sRGB = 195,
    M2VPixelFormatASTC_10x6_sRGB = 196,
    M2VPixelFormatASTC_10x8_sRGB = 197,
    M2VPixelFormatASTC_10x10_sRGB = 198,
    M2VPixelFormatASTC_12x10_sRGB = 199,
    M2VPixelFormatASTC_12x12_sRGB = 200,
    M2VPixelFormatASTC_4x4_LDR = 204,
    M2VPixelFormatASTC_5x4_LDR = 205,
    M2VPixelFormatASTC_5x5_LDR = 206,
    M2VPixelFormatASTC_6x5_LDR = 207,
    M2VPixelFormatASTC_6x6_LDR = 208,
    M2VPixelFormatASTC_8x5_LDR = 210,
    M2VPixelFormatASTC_8x6_LDR = 211,
    M2VPixelFormatASTC_8x8_LDR = 212,
    M2VPixelFormatASTC_10x5_LDR = 213,
    M2VPixelFormatASTC_10x6_LDR = 214,
    M2VPixelFormatASTC_10x8_LDR = 215,
    M2VPixelFormatASTC_10x10_LDR = 216,
    M2VPixelFormatASTC_12x10_LDR = 217,
    M2VPixelFormatASTC_12x12_LDR = 218,
    M2VPixelFormatASTC_4x4_HDR = 222,
    M2VPixelFormatASTC_5x4_HDR = 223,
    M2VPixelFormatASTC_5x5_HDR = 224,
    M2VPixelFormatASTC_6x5_HDR = 225,
    M2VPixelFormatASTC_6x6_HDR = 226,
    M2VPixelFormatASTC_8x5_HDR = 228,
    M2VPixelFormatASTC_8x6_HDR = 229,
    M2VPixelFormatASTC_8x8_HDR = 230,
    M2VPixelFormatASTC_10x5_HDR = 231,
    M2VPixelFormatASTC_10x6_HDR = 232,
    M2VPixelFormatASTC_10x8_HDR = 233,
    M2VPixelFormatASTC_10x10_HDR = 234,
    M2VPixelFormatASTC_12x10_HDR = 235,
    M2VPixelFormatASTC_12x12_HDR = 236,
    M2VPixelFormatGBGR422 = 240,
    M2VPixelFormatBGRG422 = 241,
    M2VPixelFormatDepth16Unorm = 250,
    M2VPixelFormatDepth32Float = 252,
    M2VPixelFormatStencil8 = 253,
    M2VPixelFormatDepth24Unorm_Stencil8 = 255,
    M2VPixelFormatDepth32Float_Stencil8 = 260,
    M2VPixelFormatX32_Stencil8 = 261,
    M2VPixelFormatX24_Stencil8 = 262,
    M2VPixelFormatUnspecialized = 263,
    M2VPixelFormatARGB8Unorm = 84,
    M2VPixelFormatRGB10A8_2P_XR10 = 550,
    M2VPixelFormatRGB10A8_2P_XR10_sRGB = 551,
    M2VPixelFormatYCBCR8_420_2P = 500,
    M2VPixelFormatYCBCR8_422_2P = 502,
    M2VPixelFormatYCBCR8_444_2P = 503,
    M2VPixelFormatYCBCR10_420_2P = 505,
    M2VPixelFormatYCBCR10_422_2P = 506,
    M2VPixelFormatYCBCR10_444_2P = 507,
    M2VPixelFormatYCBCR10_420_2P_PACKED = 508,
    M2VPixelFormatYCBCR10_422_2P_PACKED = 509,
    M2VPixelFormatYCBCR10_444_2P_PACKED = 510,
    M2VPixelFormatYCBCR8_420_2P_sRGB = 520,
    M2VPixelFormatYCBCR8_422_2P_sRGB = 522,
    M2VPixelFormatYCBCR8_444_2P_sRGB = 523,
    M2VPixelFormatYCBCR10_420_2P_sRGB = 525,
    M2VPixelFormatYCBCR10_422_2P_sRGB = 526,
    M2VPixelFormatYCBCR10_444_2P_sRGB = 527,
    M2VPixelFormatYCBCR10_420_2P_PACKED_sRGB = 528,
    M2VPixelFormatYCBCR10_422_2P_PACKED_sRGB = 529,
    M2VPixelFormatYCBCR10_444_2P_PACKED_sRGB = 530,
    M2VPixelFormatRGB8_420_2P = 540,
    M2VPixelFormatRGB8_422_2P = 541,
    M2VPixelFormatRGB8_444_2P = 542,
    M2VPixelFormatRGB10_420_2P = 543,
    M2VPixelFormatRGB10_422_2P = 544,
    M2VPixelFormatRGB10_444_2P = 545,
    M2VPixelFormatRGB10_420_2P_PACKED = 546,
    M2VPixelFormatRGB10_422_2P_PACKED = 547,
    M2VPixelFormatRGB10_444_2P_PACKED = 548,
    M2VPixelFormatYCBCR10_420_2P_PQ = 564,
    M2VPixelFormatYCBCR10_422_2P_PQ = 565,
    M2VPixelFormatYCBCR10_444_2P_PQ = 566,
    M2VPixelFormatYCBCR10_420_2P_PACKED_PQ = 567,
    M2VPixelFormatYCBCR10_422_2P_PACKED_PQ = 568,
    M2VPixelFormatYCBCR10_444_2P_PACKED_PQ = 569,
    M2VPixelFormatYCBCR12_420_2P = 570,
    M2VPixelFormatYCBCR12_422_2P = 571,
    M2VPixelFormatYCBCR12_444_2P = 572,
    M2VPixelFormatYCBCR12_420_2P_PQ = 573,
    M2VPixelFormatYCBCR12_422_2P_PQ = 574,
    M2VPixelFormatYCBCR12_444_2P_PQ = 575,
    M2VPixelFormatYCBCR12_420_2P_PACKED = 580,
    M2VPixelFormatYCBCR12_422_2P_PACKED = 581,
    M2VPixelFormatYCBCR12_444_2P_PACKED = 582,
    M2VPixelFormatYCBCR12_420_2P_PACKED_PQ = 583,
    M2VPixelFormatYCBCR12_422_2P_PACKED_PQ = 584,
    M2VPixelFormatYCBCR12_444_2P_PACKED_PQ = 585,
    M2VPixelFormatYCBCR10_420_2P_XR = 591,
    M2VPixelFormatYCBCR10_422_2P_XR = 592,
    M2VPixelFormatYCBCR10_444_2P_XR = 593,
    M2VPixelFormatYCBCR10_420_2P_PACKED_XR = 594,
    M2VPixelFormatYCBCR10_422_2P_PACKED_XR = 595,
    M2VPixelFormatYCBCR10_444_2P_PACKED_XR = 596,
    M2VPixelFormatYCBCR12_420_2P_XR = 597,
    M2VPixelFormatYCBCR12_422_2P_XR = 598,
    M2VPixelFormatYCBCR12_444_2P_XR = 599,
    M2VPixelFormatYCBCR12_420_2P_PACKED_XR = 600,
    M2VPixelFormatYCBCR12_422_2P_PACKED_XR = 601,
    M2VPixelFormatYCBCR12_444_2P_PACKED_XR = 602,
    M2VPixelFormatYCBCR10_420_2P_HLG = 608,
    M2VPixelFormatYCBCR10_422_2P_HLG = 609,
    M2VPixelFormatYCBCR10_444_2P_HLG = 610,
    M2VPixelFormatYCBCR10_420_2P_PACKED_HLG = 611,
    M2VPixelFormatYCBCR10_422_2P_PACKED_HLG = 612,
    M2VPixelFormatYCBCR10_444_2P_PACKED_HLG = 613,
    M2VPixelFormatYCBCR12_420_2P_HLG = 615,
    M2VPixelFormatYCBCR12_422_2P_HLG = 616,
    M2VPixelFormatYCBCR12_444_2P_HLG = 617,
    M2VPixelFormatYCBCR12_420_2P_PACKED_HLG = 618,
    M2VPixelFormatYCBCR12_422_2P_PACKED_HLG = 619,
    M2VPixelFormatYCBCR12_444_2P_PACKED_HLG = 620,
    M2VPixelFormatRGBA16Float_XR = 556,
    M2VPixelFormatAnyDepth = 651,
    M2VPixelFormatAnyStencil = 652,
    M2VPixelFormatASTC_4x2_sRGB = 185,
    M2VPixelFormatASTC_8x4_sRGB = 191,
    M2VPixelFormatASTC_4x2_LDR = 203,
    M2VPixelFormatASTC_8x4_LDR = 209,
    M2VPixelFormatASTC_4x2_HDR = 221,
    M2VPixelFormatASTC_8x4_HDR = 227,
    M2VPixelFormatR16Bfloat = 26,
    M2VPixelFormatBGRA4Unorm = 44,
    M2VPixelFormatRG16Bfloat = 66,
    M2VPixelFormatARGB8Unorm_sRGB = 85,
    M2VPixelFormatRGB16Bfloat = 100,
    M2VPixelFormatRGBA16Bfloat = 116,
    M2VPixelFormatRGBX8Unorm = 300,
    M2VPixelFormatRGBX8Unorm_sRGB = 301,
    M2VPixelFormatRGBX8Snorm = 302,
    M2VPixelFormatRGBX8Uint = 303,
    M2VPixelFormatRGBX8Sint = 304,
    M2VPixelFormatRGBX16Uint = 313,
    M2VPixelFormatRGBX16Sint = 314,
    M2VPixelFormatRGBX16Float = 315,
    M2VPixelFormatRGBX32Uint = 323,
    M2VPixelFormatRGBX32Sint = 324,
    M2VPixelFormatRGBX32Float = 325,
    M2VPixelFormatYCBCR8_422_1P = 501,
    M2VPixelFormatYCBCR10_444_1P = 504,
    M2VPixelFormatYCBCR8_422_1P_sRGB = 521,
    M2VPixelFormatYCBCR10_444_1P_sRGB = 524,
    M2VPixelFormatYCBCRA8_444_1P = 560,
    M2VPixelFormatYCBCR8_422_1P_REV = 562,
    M2VPixelFormatYCBCR10_444_1P_PQ = 563,
    M2VPixelFormatR10Unorm_X6 = 576,
    M2VPixelFormatR10Unorm_X6_sRGB = 577,
    M2VPixelFormatRG10Unorm_X12 = 578,
    M2VPixelFormatRG10Unorm_X12_sRGB = 579,
    M2VPixelFormatRGB10A2Unorm_sRGB = 586,
    M2VPixelFormatRGB10A2Unorm_PQ = 587,
    M2VPixelFormatR10Unorm_PACKED = 588,
    M2VPixelFormatRG10Unorm_PACKED = 589,
    M2VPixelFormatYCBCR10_444_1P_XR = 590,
    M2VPixelFormatR12Unorm_X4 = 603,
    M2VPixelFormatR12Unorm_X4_PQ = 604,
    M2VPixelFormatRG12Unorm_X8 = 605,
    M2VPixelFormatR10Unorm_X6_PQ = 606,
    M2VPixelFormatYCBCR10_444_1P_HLG = 607,
    M2VPixelFormatR10Unorm_X6_HLG = 621,
    M2VPixelFormatR12Unorm_X4_HLG = 622,
    M2VPixelFormatRGB10A2Unorm_HLG = 623,
    M2VPixelFormatRGB10A8_2P = 624,
    M2VPixelFormatRGB10A8_2P_sRGB = 625,
    M2VPixelFormatRGB10A8_2P_PQ = 626,
    M2VPixelFormatRGB10A8_2P_HLG = 627,
    M2VPixelFormatBGR10A2Unorm_sRGB = 628,
    M2VPixelFormatBGR10A2Unorm_PQ = 629,
    M2VPixelFormatBGRA10Uint_PACKED = 630,
    M2VPixelFormatBGRA10_XR_PACKED = 631,
    M2VPixelFormatBGRA10_XR_PACKED_sRGB = 632,
    M2VPixelFormatBGRA10Unorm_PACKED = 633,
    M2VPixelFormatBGRA10Unorm_PACKED_sRGB = 634,
    M2VPixelFormatBGRA10Unorm_PACKED_HLG = 635,
    M2VPixelFormatBGRA10Unorm_PACKED_PQ = 636,
    M2VPixelFormatBGRA10Uint = 637,
    M2VPixelFormatBGRA10Unorm = 638,
    M2VPixelFormatBGRA10Unorm_sRGB = 639,
    M2VPixelFormatBGRA10Unorm_HLG = 640,
    M2VPixelFormatBGRA10Unorm_PQ = 641,
    M2VPixelFormatR10Uint_X6 = 642,
    M2VPixelFormatR10Uint_PACKED = 643,
    M2VPixelFormatRG10Uint_X12 = 644,
    M2VPixelFormatRG10Uint_PACKED = 645,
    M2VPixelFormatR12Uint_X4 = 646,
    M2VPixelFormatR12Uint_PACKED = 647,
    M2VPixelFormatRG12Uint_X8 = 648,
    M2VPixelFormatRG12Uint_PACKED = 649,
    M2VPixelFormatRGB10A8Uint_2P = 650
};

/* `MTLBlendFactor`. */
typedef uint32_t M2VBlendFactor;
enum {
    M2VBlendFactorZero = 0,
    M2VBlendFactorOne = 1,
    M2VBlendFactorSourceColor = 2,
    M2VBlendFactorOneMinusSourceColor = 3,
    M2VBlendFactorSourceAlpha = 4,
    M2VBlendFactorOneMinusSourceAlpha = 5,
    M2VBlendFactorDestinationColor = 6,
    M2VBlendFactorOneMinusDestinationColor = 7,
    M2VBlendFactorDestinationAlpha = 8,
    M2VBlendFactorOneMinusDestinationAlpha = 9,
    M2VBlendFactorSourceAlphaSaturated = 10,
    M2VBlendFactorBlendColor = 11,
    M2VBlendFactorOneMinusBlendColor = 12,
    M2VBlendFactorBlendAlpha = 13,
    M2VBlendFactorOneMinusBlendAlpha = 14,
    M2VBlendFactorSource1Color = 15,
    M2VBlendFactorOneMinusSource1Color = 16,
    M2VBlendFactorSource1Alpha = 17,
    M2VBlendFactorOneMinusSource1Alpha = 18,
    M2VBlendFactorUnspecialized = 19
};

/* `MTLBlendOperation`. */
typedef uint32_t M2VBlendOperation;
enum {
    M2VBlendOperationAdd = 0,
    M2VBlendOperationSubtract = 1,
    M2VBlendOperationReverseSubtract = 2,
    M2VBlendOperationMin = 3,
    M2VBlendOperationMax = 4,
    M2VBlendOperationUnspecialized = 5
};

/* `MTLColorWriteMask`: bits. */
typedef uint32_t M2VColorWriteMask;
enum {
    M2VColorWriteMaskNone = 0,
    M2VColorWriteMaskRed = 8,
    M2VColorWriteMaskGreen = 4,
    M2VColorWriteMaskBlue = 2,
    M2VColorWriteMaskAlpha = 1,
    M2VColorWriteMaskAll = 15,
    M2VColorWriteMaskUnspecialized = 16
};

/* `MTLVertexFormat`. */
typedef uint32_t M2VVertexFormat;
enum {
    M2VVertexFormatInvalid = 0,
    M2VVertexFormatUChar2 = 1,
    M2VVertexFormatUChar3 = 2,
    M2VVertexFormatUChar4 = 3,
    M2VVertexFormatChar2 = 4,
    M2VVertexFormatChar3 = 5,
    M2VVertexFormatChar4 = 6,
    M2VVertexFormatUChar2Normalized = 7,
    M2VVertexFormatUChar3Normalized = 8,
    M2VVertexFormatUChar4Normalized = 9,
    M2VVertexFormatChar2Normalized = 10,
    M2VVertexFormatChar3Normalized = 11,
    M2VVertexFormatChar4Normalized = 12,
    M2VVertexFormatUShort2 = 13,
    M2VVertexFormatUShort3 = 14,
    M2VVertexFormatUShort4 = 15,
    M2VVertexFormatShort2 = 16,
    M2VVertexFormatShort3 = 17,
    M2VVertexFormatShort4 = 18,
    M2VVertexFormatUShort2Normalized = 19,
    M2VVertexFormatUShort3Normalized = 20,
    M2VVertexFormatUShort4Normalized = 21,
    M2VVertexFormatShort2Normalized = 22,
    M2VVertexFormatShort3Normalized = 23,
    M2VVertexFormatShort4Normalized = 24,
    M2VVertexFormatHalf2 = 25,
    M2VVertexFormatHalf3 = 26,
    M2VVertexFormatHalf4 = 27,
    M2VVertexFormatFloat = 28,
    M2VVertexFormatFloat2 = 29,
    M2VVertexFormatFloat3 = 30,
    M2VVertexFormatFloat4 = 31,
    M2VVertexFormatInt = 32,
    M2VVertexFormatInt2 = 33,
    M2VVertexFormatInt3 = 34,
    M2VVertexFormatInt4 = 35,
    M2VVertexFormatUInt = 36,
    M2VVertexFormatUInt2 = 37,
    M2VVertexFormatUInt3 = 38,
    M2VVertexFormatUInt4 = 39,
    M2VVertexFormatInt1010102Normalized = 40,
    M2VVertexFormatUInt1010102Normalized = 41,
    M2VVertexFormatUChar4Normalized_BGRA = 42,
    M2VVertexFormatUChar = 45,
    M2VVertexFormatChar = 46,
    M2VVertexFormatUCharNormalized = 47,
    M2VVertexFormatCharNormalized = 48,
    M2VVertexFormatUShort = 49,
    M2VVertexFormatShort = 50,
    M2VVertexFormatUShortNormalized = 51,
    M2VVertexFormatShortNormalized = 52,
    M2VVertexFormatHalf = 53,
    M2VVertexFormatFloatRG11B10 = 54,
    M2VVertexFormatFloatRGB9E5 = 55
};

/* `MTLVertexStepFunction`. */
typedef uint32_t M2VVertexStepFunction;
enum {
    M2VVertexStepFunctionConstant = 0,
    M2VVertexStepFunctionPerVertex = 1,
    M2VVertexStepFunctionPerInstance = 2,
    M2VVertexStepFunctionPerPatch = 3,
    M2VVertexStepFunctionPerPatchControlPoint = 4
};

/* `MTLPrimitiveTopologyClass`. */
typedef uint32_t M2VPrimitiveTopologyClass;
enum {
    M2VPrimitiveTopologyClassUnspecified = 0,
    M2VPrimitiveTopologyClassPoint = 1,
    M2VPrimitiveTopologyClassLine = 2,
    M2VPrimitiveTopologyClassTriangle = 3
};

/* `MTLWinding`. */
typedef uint32_t M2VWinding;
enum {
    M2VWindingClockwise = 0,
    M2VWindingCounterClockwise = 1
};

/* `MTLTessellationPartitionMode`. */
typedef uint32_t M2VTessellationPartitionMode;
enum {
    M2VTessellationPartitionModePow2 = 0,
    M2VTessellationPartitionModeInteger = 1,
    M2VTessellationPartitionModeFractionalOdd = 2,
    M2VTessellationPartitionModeFractionalEven = 3
};

/* `MTLTessellationFactorFormat`. */
typedef uint32_t M2VTessellationFactorFormat;
enum {
    M2VTessellationFactorFormatHalf = 0
};

/* `MTLTessellationFactorStepFunction`. */
typedef uint32_t M2VTessellationFactorStepFunction;
enum {
    M2VTessellationFactorStepFunctionConstant = 0,
    M2VTessellationFactorStepFunctionPerPatch = 1,
    M2VTessellationFactorStepFunctionPerInstance = 2,
    M2VTessellationFactorStepFunctionPerPatchAndPerInstance = 3
};

/* `MTLTessellationControlPointIndexType`. */
typedef uint32_t M2VTessellationControlPointIndexType;
enum {
    M2VTessellationControlPointIndexTypeNone = 0,
    M2VTessellationControlPointIndexTypeUInt16 = 1,
    M2VTessellationControlPointIndexTypeUInt32 = 2
};

/* What a call answers: 0 for success, and then no error object. */
typedef int32_t M2VStatus;
enum {
    /* The call did what it says. */
    M2VStatusOK = 0,
    /* The metallib or AIR is malformed. */
    M2VStatusInvalidInput = 1,
    /*
     * A descriptor or a description asks for what Metal or the input does not have, such as a function
     * of a name the library does not hold.
     */
    M2VStatusInvalidDescriptor = 2,
    /* The input is valid and is not translated for this device; the error says what would make it so. */
    M2VStatusUnsupported = 3,
    /* The input is larger than the library takes, on every machine alike. */
    M2VStatusLimitExceeded = 4,
    /* The translation needs something the descriptor did not give. */
    M2VStatusNeedsInput = 5,
    /* The budget's time passed. */
    M2VStatusBudget = 6,
    /* The budget's cancel token was cancelled. */
    M2VStatusCancelled = 7,
    /* A fault of the library's own, which it found itself. */
    M2VStatusInternal = 8,
    /* A `NULL` or a number the call cannot take, or a `struct_size` of no version. */
    M2VStatusInvalidArgument = 9,
    /* Stored bytes that are no artifact, or one of another version or device: compile again. */
    M2VStatusInvalidArtifact = 10,
    /* A fault of the library's own that ended the call; its objects can still be destroyed. */
    M2VStatusPanic = 11,
    /* An error this version of the C interface has no status for. */
    M2VStatusOther = 12
};

/* What an `M2VLocation` names: the members that hold. */
typedef uint32_t M2VLocationKind;
enum {
    /* A place the error's message alone describes, such as a byte of the container. */
    M2VLocationKindOther = 0,
    /* `function`, and where stated `block` and `instruction`. */
    M2VLocationKindFunction = 1,
    /* The metadata: where stated `function` and `argument`. */
    M2VLocationKindMetadata = 2,
    /* The render pipeline descriptor. */
    M2VLocationKindRenderPipeline = 3
};

/* The list of `MTLLinkedFunctions` a linked function is of. */
typedef uint32_t M2VLinkedList;
enum {
    /* `functions`. */
    M2VLinkedListFunctions = 0,
    /* `binaryFunctions`. */
    M2VLinkedListBinaryFunctions = 1,
    /* `privateFunctions`. */
    M2VLinkedListPrivateFunctions = 2,
    /* `groups`, under the function's `group`. */
    M2VLinkedListGroup = 3
};

/* The kinds of pipeline an `M2VPipeline` is. */
typedef uint32_t M2VPipelineKind;
enum {
    /* One compute stage: a kernel's, or a tile function's. */
    M2VPipelineKindCompute = 1,
    /* Graphics stages. */
    M2VPipelineKindRender = 2
};

/*
 * A fault of the Vulkan driver that no query of Vulkan's tells. Each is off unless the program knows
 * its driver to have it; `docs/API.md`, section 1, names the drivers known to.
 */
typedef uint32_t M2VDriverFault;
enum {
    /* A module that holds `OpQuantizeToF16` may end the process. */
    M2VDriverFaultQuantizeToF16Unusable = 1,
    /* A loop that only adds up 64-bit numbers which count up themselves may end the process. */
    M2VDriverFaultCounterSumsUnusable = 2,
    /* The compiler takes the largest number a product can be too low. */
    M2VDriverFaultIntegerBoundsMisread = 3,
    /* The compiler reads a `bool` that a loop carries wrong. */
    M2VDriverFaultLoopBoolsMisread = 4
};

/* ---- The library's version ------------------------------------------------------------------- */

/*
 * The version of the library that is loaded, `(major << 22) | (minor << 12) | patch`, as Vulkan
 * packs one. Compare it with `M2V_VERSION`, the header's: the library serves a program built with
 * the same major and minor number whose patch is not above its own.
 */
uint32_t m2v_version(void);

/* `m2v_version` in words, NUL-terminated, for as long as the library is loaded. */
const char *m2v_version_string(void);

/*
 * The version of what the translator writes: a pipeline translated again under another number may
 * differ. Every key of an artifact holds it.
 */
uint32_t m2v_semantics_version(void);

/* The version of an artifact's bytes. One of another version is refused, and compiled again. */
uint32_t m2v_artifact_format_version(void);

/* ---- Text ------------------------------------------------------------------------------------ */

/*
 * Text: `size` bytes of UTF-8 at `data`, with no NUL behind them.
 *
 * Text the library gives lies in the object it was asked of and lasts as long as that object. Text
 * the library takes is read during the call alone. `{NULL, 0}` is the empty text, and where a
 * function says so, none.
 */
typedef struct M2VString {
    const char *data;
    size_t size;
} M2VString;

/* The text of a NUL-terminated string, which `M2VString` names and does not copy. */
static inline M2VString m2v_string(const char *text) {
    M2VString of;
    of.data = text;
    of.size = text ? strlen(text) : 0;
    return of;
}

/* ---- Errors ---------------------------------------------------------------------------------- */

/* Where an error lies in the input or the descriptor. A number that is not stated is `M2V_NONE`. */
typedef struct M2VLocation {
    /* `sizeof(M2VLocation)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* Which of the members below hold. */
    M2VLocationKind kind;
    /* The function, or the metadata's entry; empty where none is named. */
    M2VString function;
    /* The function's basic block. */
    uint32_t block;
    /* The instruction in the block. */
    uint32_t instruction;
    /* The metadata's argument. */
    uint32_t argument;
    /* Which attachment of a render pipeline, `M2VAttachmentOther` where none. */
    M2VAttachment attachment;
    /* The colour attachment's index. */
    uint32_t color;
} M2VLocation;

/* The name of a status, such as `NeedsInput` of `M2VStatusNeedsInput`; `Other` of a number with none. */
M2VString m2v_status_name(M2VStatus status);

/*
 * The status the failed call answered; `M2VStatusInvalidArgument` of `NULL`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_error_status(const M2VError *error);

/*
 * The error in words, for a person. The words are no interface: they change.
 *
 * Threads: any, at once.
 */
M2VString m2v_error_message(const M2VError *error);

/*
 * The name of the error within its status, such as `EntryNotFound` or `HashMismatch`'s `Container`;
 * empty where the status says all.
 *
 * Threads: any, at once.
 */
M2VString m2v_error_kind(const M2VError *error);

/*
 * Whether the same call may succeed later: true of a passed deadline and of a cancelled call, false
 * of an answer that stays.
 *
 * Threads: any, at once.
 */
bool m2v_error_may_retry(const M2VError *error);

/*
 * What the input asked for that is refused, where the status is `M2VStatusUnsupported`; else
 * `M2VFeatureOther`.
 *
 * Threads: any, at once.
 */
M2VFeature m2v_error_feature(const M2VError *error);

/*
 * Which structure of the feature is refused, where the error says it, such as
 * `Access(..)`; else empty. For a log: the text is no interface.
 *
 * Threads: any, at once.
 */
M2VString m2v_error_cause(const M2VError *error);

/*
 * The symbol the refusal names, where it names one; else empty.
 *
 * Threads: any, at once.
 */
M2VString m2v_error_symbol(const M2VError *error);

/*
 * Where the refusal comes from: Metal's own rule, this library's gap or the device's lack.
 *
 * Threads: any, at once.
 */
M2VRefusalBasis m2v_error_basis(const M2VError *error);

/*
 * How many alternatives would make the refused input translatable, each a list of what the device
 * would have to have enabled; 0 where no device's feature would.
 *
 * Threads: any, at once.
 */
size_t m2v_error_alternative_count(const M2VError *error);

/*
 * How many capabilities alternative `alternative` holds, all of which it needs.
 *
 * Threads: any, at once.
 */
size_t m2v_error_need_count(const M2VError *error, size_t alternative);

/*
 * Capability `index` of an alternative: a feature by its member's name in Vulkan
 * (`shaderInt64`), an extension by its name (`VK_EXT_mesh_shader`), a limit, property or format in
 * words. Empty where there is none.
 *
 * Threads: any, at once.
 */
M2VString m2v_error_need(const M2VError *error, size_t alternative, size_t index);

/*
 * Writes where the error lies at `out`. `M2VStatusInvalidArgument` where the error names no place.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_error_get_location(const M2VError *error, M2VLocation *out);

/*
 * Destroys the error. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_error_destroy(M2VError *error);

/* ---- Budgets --------------------------------------------------------------------------------- */

/* What a translation may spend. Where a function takes one, `NULL` is the same as all zeros. */
typedef struct M2VBudget {
    /* `sizeof(M2VBudget)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /*
     * Nanoseconds from the call's start, past which it fails with `M2VStatusBudget`: 0 for the
     * standard, 20 seconds, and `UINT64_MAX` for none.
     */
    uint64_t nanoseconds;
    /* Ends the call with `M2VStatusCancelled` once it is cancelled. May be `NULL`. */
    const M2VCancelToken *cancel;
} M2VBudget;

/*
 * Creates a cancel token.
 *
 * The caller destroys `*out` with `m2v_cancel_token_destroy`.
 */
M2VStatus m2v_cancel_token_create(M2VCancelToken **out);

/*
 * Cancels every call that runs under the token, now and later. `NULL` is nothing.
 *
 * Threads: any, at once.
 */
void m2v_cancel_token_cancel(const M2VCancelToken *token);

/*
 * Whether the token is cancelled.
 *
 * Threads: any, at once.
 */
bool m2v_cancel_token_is_cancelled(const M2VCancelToken *token);

/*
 * Destroys the token; a call that runs under it goes on, and nothing can cancel it any more. `NULL`
 * is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_cancel_token_destroy(M2VCancelToken *token);

/* ---- Libraries and functions ----------------------------------------------------------------- */

/* What a library says of one function without reading its code. */
typedef struct M2VFunctionInfo {
    /* `sizeof(M2VFunctionInfo)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    M2VFunctionStage stage;
    M2VString name;
    /* The SHA-256 of the function's AIR. */
    uint8_t air_hash[32];
    /* The function constants it declares (`m2v_library_get_constant`). */
    size_t constant_count;
} M2VFunctionInfo;

/* A function constant a function declares (`MTLFunctionConstant`). */
typedef struct M2VFunctionConstant {
    /* `sizeof(M2VFunctionConstant)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* Its index, `M2V_NONE` where it has none. */
    uint32_t index;
    M2VString name;
    /* Its type, `M2VDataTypeNone` where the AIR states none. */
    M2VDataType type;
} M2VFunctionConstant;

/*
 * Creates a library of the `size` bytes at `bytes`: a metallib, an AIR bitcode module, or one in a
 * bitcode wrapper. The bytes are copied.
 *
 * Metal: `newLibraryWithData:error:`
 *
 * The caller destroys `*out` with `m2v_library_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 */
M2VStatus m2v_library_create(const void *bytes, size_t size, M2VLibrary **out, M2VError **error);

/*
 * Destroys the library; its functions live on. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_library_destroy(M2VLibrary *library);

/*
 * The library's type; `M2VLibraryTypeOther` of `NULL`.
 *
 * Metal: `MTLLibrary.type`
 *
 * Threads: any, at once.
 */
M2VLibraryType m2v_library_type(const M2VLibrary *library);

/*
 * How many functions the library holds.
 *
 * Metal: `MTLLibrary.functionNames`
 *
 * Threads: any, at once.
 */
size_t m2v_library_function_count(const M2VLibrary *library);

/*
 * Writes what the library says of function `index` at `out`. Its name and hash last as long as the
 * library.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_library_get_function_info(
    const M2VLibrary *library,
    size_t index,
    M2VFunctionInfo *out);

/*
 * Writes function constant `constant` of function `index` at `out`.
 *
 * Metal: `MTLFunction.functionConstantsDictionary`
 *
 * Threads: any, at once.
 */
M2VStatus m2v_library_get_constant(
    const M2VLibrary *library,
    size_t index,
    size_t constant,
    M2VFunctionConstant *out);

/*
 * Creates the function of `name`.
 *
 * Metal: `newFunctionWithName:`
 *
 * The caller destroys `*out` with `m2v_function_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_library_create_function(
    const M2VLibrary *library,
    M2VString name,
    M2VFunction **out,
    M2VError **error);

/*
 * Creates function `index`, of `m2v_library_get_function_info`'s order.
 *
 * The caller destroys `*out` with `m2v_function_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_library_create_function_at(
    const M2VLibrary *library,
    size_t index,
    M2VFunction **out,
    M2VError **error);

/*
 * The function's name, which lasts as long as the function.
 *
 * Metal: `MTLFunction.name`
 *
 * Threads: any, at once.
 */
M2VString m2v_function_name(const M2VFunction *function);

/*
 * The function's type; `M2VFunctionStageOther` of `NULL`.
 *
 * Metal: `MTLFunction.functionType`
 *
 * Threads: any, at once.
 */
M2VFunctionStage m2v_function_stage(const M2VFunction *function);

/*
 * Destroys the function; a pipeline made of it lives on. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_function_destroy(M2VFunction *function);

/*
 * Creates an empty set of function constant values.
 *
 * Metal: `MTLFunctionConstantValues`
 *
 * The caller destroys `*out` with `m2v_function_constant_values_destroy`.
 */
M2VStatus m2v_function_constant_values_create(M2VFunctionConstantValues **out);

/*
 * Gives the constant of `index` the `size` bytes at `value`, a value of `type` as Metal has it: a
 * `bool` is one byte, 0 or 1. Whether the bytes fit the type and the type the constant, the compile
 * says.
 *
 * Metal: `setConstantValue:type:atIndex:`
 *
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: no other call may use `values` meanwhile.
 */
M2VStatus m2v_function_constant_values_set_at_index(
    M2VFunctionConstantValues *values,
    const void *value,
    size_t size,
    M2VDataType type,
    uint32_t index,
    M2VError **error);

/*
 * Gives the constant of `name` the value at `value`, as `m2v_function_constant_values_set_at_index`
 * does one of an index.
 *
 * Metal: `setConstantValue:type:withName:`
 *
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: no other call may use `values` meanwhile.
 */
M2VStatus m2v_function_constant_values_set_with_name(
    M2VFunctionConstantValues *values,
    const void *value,
    size_t size,
    M2VDataType type,
    M2VString name,
    M2VError **error);

/*
 * Destroys the values; a pipeline made with them lives on. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_function_constant_values_destroy(M2VFunctionConstantValues *values);

/* ---- Devices --------------------------------------------------------------------------------- */

/* A Vulkan function of any type, as `vkGetInstanceProcAddr` gives it. */
typedef void (*M2VVulkanFunction)(void);

/* The type of `vkGetInstanceProcAddr`, whose instance is a `VkInstance`. */
typedef M2VVulkanFunction (*M2VGetInstanceProcAddr)(void *instance, const char *name);

/* Metal's answers for the device (`MTLDevice`'s properties). */
typedef struct M2VDeviceProperties {
    /* `sizeof(M2VDeviceProperties)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* `argumentBuffersSupport`. */
    M2VArgumentBuffersTier argument_buffers_tier;
    /* `readWriteTextureSupport`. */
    M2VReadWriteTextureTier read_write_texture_tier;
    uint32_t max_texture_dimension_2d;
    uint32_t max_threadgroup_memory_length;
    uint32_t max_total_threads_per_threadgroup;
    /* `maxThreadsPerThreadgroup`: width, height, depth. */
    uint32_t max_threads_per_threadgroup[3];
    uint32_t thread_execution_width;
    /* The sample counts a render target takes, a `VkSampleCountFlags`. */
    uint32_t raster_sample_counts;
    bool supports_32bit_float_filtering;
    bool supports_depth24_stencil8;
    uint64_t max_buffer_length;
} M2VDeviceProperties;

/*
 * Creates the description of a device that a Khronos profiles JSON describes, such as `vulkaninfo`
 * writes with `--json`. `profile` names one of its profiles, and is empty where it holds one.
 *
 * The caller destroys `*out` with `m2v_device_description_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 */
M2VStatus m2v_device_description_create_from_json(
    M2VString json,
    M2VString profile,
    M2VDeviceDescription **out,
    M2VError **error);

/*
 * Creates the description of a `VkPhysicalDevice`: what it supports. Only the features and extensions
 * the program enables at `vkCreateDevice` may stay in it: pass those to
 * `m2v_device_description_set_enabled` before the device is created of it.
 *
 * `get` is `vkGetInstanceProcAddr`, `instance` a `VkInstance` of Vulkan 1.1 or later,
 * `physical_device` a `VkPhysicalDevice` of it, and `instance_version` the `apiVersion` the instance
 * was created with. Nothing of them is kept.
 *
 * The caller destroys `*out` with `m2v_device_description_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 */
M2VStatus m2v_device_description_create_from_vulkan(
    M2VGetInstanceProcAddr get,
    void *instance,
    void *physical_device,
    uint32_t instance_version,
    M2VDeviceDescription **out,
    M2VError **error);

/*
 * Keeps of the description only what `enabled` holds: what the program enables at `vkCreateDevice`.
 * Refused, and the description as it was, where the set breaks a rule of Vulkan's between features;
 * the error names it.
 *
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: no other call may use `description` meanwhile.
 */
M2VStatus m2v_device_description_set_enabled(
    M2VDeviceDescription *description,
    const M2VEnableSet *enabled,
    M2VError **error);

/*
 * States whether the driver has the fault `fault`. The translation then keeps clear of it.
 *
 * Threads: no other call may use `description` meanwhile.
 */
M2VStatus m2v_device_description_set_driver_fault(
    M2VDeviceDescription *description,
    M2VDriverFault fault,
    bool has);

/*
 * Destroys the description. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_device_description_destroy(M2VDeviceDescription *description);

/*
 * Creates the set of everything the described device supports that a translation can use. Enable it
 * whole, or leave out what the program does not want: the translator refuses what then lacks a
 * feature and names it.
 *
 * The caller destroys `*out` with `m2v_enable_set_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_description_create_recommended_enables(
    const M2VDeviceDescription *description,
    M2VEnableSet **out);

/*
 * Creates an empty set.
 *
 * The caller destroys `*out` with `m2v_enable_set_destroy`.
 */
M2VStatus m2v_enable_set_create(M2VEnableSet **out);

/*
 * Adds the feature of `name`, its member's in `VkPhysicalDevice*Features`, such as `shaderInt64`.
 * `known` is then whether the translator has a use for it: one it has none for is no error, and the
 * set stays as it is. `known` may be `NULL`.
 *
 * Threads: no other call may use `set` meanwhile.
 */
M2VStatus m2v_enable_set_add_feature(M2VEnableSet *set, M2VString name, bool *known);

/*
 * Adds the extension of `name`, such as `VK_EXT_mesh_shader`, as
 * `m2v_enable_set_add_feature` does a feature.
 *
 * Threads: no other call may use `set` meanwhile.
 */
M2VStatus m2v_enable_set_add_extension(M2VEnableSet *set, M2VString name, bool *known);

/*
 * How many features the set holds.
 *
 * Threads: any, at once.
 */
size_t m2v_enable_set_feature_count(const M2VEnableSet *set);

/*
 * The name of feature `index`, which lasts until the set is changed or destroyed; empty where there
 * is none.
 *
 * Threads: any, at once.
 */
M2VString m2v_enable_set_feature(const M2VEnableSet *set, size_t index);

/*
 * How many extensions the set holds.
 *
 * Threads: any, at once.
 */
size_t m2v_enable_set_extension_count(const M2VEnableSet *set);

/*
 * The name of extension `index`, NUL-terminated for `ppEnabledExtensionNames`, for as long as the
 * library is loaded; `NULL` where there is none.
 *
 * Vulkan gave two of them a second name (`VK_KHR_robustness2`, `VK_KHR_line_rasterization`): a device
 * that lists only that one is enabled by it.
 *
 * Threads: any, at once.
 */
const char *m2v_enable_set_extension(const M2VEnableSet *set, size_t index);

/*
 * Destroys the set. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_enable_set_destroy(M2VEnableSet *set);

/*
 * Creates the device of a description, which is copied. It is no `VkDevice` and needs none: the same
 * description makes the same device anywhere.
 *
 * The caller destroys `*out` with `m2v_device_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_create(
    const M2VDeviceDescription *description,
    M2VDevice **out,
    M2VError **error);

/*
 * Writes Metal's answers for the device at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_device_get_properties(const M2VDevice *device, M2VDeviceProperties *out);

/*
 * Creates the set of everything a pipeline translated for the device can need enabled.
 *
 * The caller destroys `*out` with `m2v_enable_set_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_create_required_enables(const M2VDevice *device, M2VEnableSet **out);

/*
 * Writes the 32 bytes that say which devices share artifacts at `out`: two devices of the same bytes
 * do.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_device_get_fingerprint(const M2VDevice *device, uint8_t *out);

/*
 * Destroys the device; its pipelines live on. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_device_destroy(M2VDevice *device);

/* ---- Compute pipelines ----------------------------------------------------------------------- */

/*
 * A function linked to a pipeline's stage (`MTLLinkedFunctions`), for a function table or a call.
 * Zeros but `function` are one of `functions` without constant values.
 */
typedef struct M2VLinkedFunction {
    M2VLinkedList list;
    /* The group's name, of `M2VLinkedListGroup`. */
    M2VString group;
    const M2VFunction *function;
    /* The values it is specialized with, or `NULL`. */
    const M2VFunctionConstantValues *constants;
    /* `MTLFunctionDescriptor.specializedName`, empty for none. */
    M2VString specialized_name;
    /* It was made with `MTLFunctionOptionCompileToBinary`. */
    bool precompiled;
} M2VLinkedFunction;

/* A function and the constant values it is specialized with (`MTLFunctionDescriptor`). */
typedef struct M2VFunctionDescriptor {
    /* `sizeof(M2VFunctionDescriptor)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    const M2VFunction *function;
    /*
     * The values, as `newFunctionWithName:constantValues:error:` takes them, or `NULL`, as
     * `newFunctionWithName:` has none.
     */
    const M2VFunctionConstantValues *constants;
    /*
     * The functions of the pipeline descriptor's `linkedFunctions` for this stage, each of its list
     * in order.
     */
    const M2VLinkedFunction *linked_functions;
    size_t linked_function_count;
} M2VFunctionDescriptor;

/* How the program promises to use the buffer at an index (`MTLPipelineBufferDescriptor`). */
typedef struct M2VBufferMutability {
    uint32_t index;
    M2VMutability mutability;
} M2VBufferMutability;

/* How a kernel fetches the `[[stage_in]]` attribute of an index (`MTLAttributeDescriptor`). */
typedef struct M2VStageInputAttribute {
    /* `[[attribute(index)]]`. */
    uint32_t index;
    M2VAttributeFormat format;
    uint32_t offset;
    uint32_t buffer_index;
} M2VStageInputAttribute;

/* How a kernel steps through the buffer of an index (`MTLBufferLayoutDescriptor`). */
typedef struct M2VStageInputLayout {
    /* The buffer's index. */
    uint32_t index;
    /* Bytes from one element to the next; `M2V_NONE` for `MTLBufferLayoutStrideDynamic`. */
    uint32_t stride;
    M2VStepFunction step_function;
    uint32_t step_rate;
} M2VStageInputLayout;

/*
 * A compute pipeline (`MTLComputePipelineDescriptor`). All zeros but `struct_size` and `kernel` are
 * Metal's defaults. A call reads it and what it points to, and keeps nothing of them.
 */
typedef struct M2VComputePipelineDescriptor {
    /* `sizeof(M2VComputePipelineDescriptor)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* `maxTotalThreadsPerThreadgroup`, 0 for the device's. */
    uint32_t max_total_threads_per_threadgroup;
    /* `computeFunction`. */
    const M2VFunctionDescriptor *kernel;
    /* `requiredThreadsPerThreadgroup`, all 0 for none. */
    uint32_t required_threads_per_threadgroup[3];
    /* `maxCallStackDepth`, 0 for Metal's default, 1. */
    uint32_t max_call_stack_depth;
    /* `threadGroupSizeIsMultipleOfThreadExecutionWidth`. */
    bool threadgroup_size_is_multiple_of_execution_width;
    /* `supportIndirectCommandBuffers`. */
    bool support_indirect_command_buffers;
    /* `supportAddingBinaryFunctions`. */
    bool support_adding_binary_functions;
    /*
     * `needsCustomBorderColorSamplers`, which Metal does not document: it changes nothing a kernel
     * does.
     */
    bool needs_custom_border_color_samplers;
    /* The kernel is one of Apple's OpenCL compiler's. */
    bool open_cl_mode;
    /* `buffers`: those of another mutability than the default. */
    const M2VBufferMutability *buffers;
    size_t buffer_count;
    /* `stageInputDescriptor`'s attributes; with no attribute and no layout there is none. */
    const M2VStageInputAttribute *stage_input_attributes;
    size_t stage_input_attribute_count;
    const M2VStageInputLayout *stage_input_layouts;
    size_t stage_input_layout_count;
    /* `stageInputDescriptor.indexType`. */
    M2VIndexType stage_input_index_type;
    /* `stageInputDescriptor.indexBufferIndex`. */
    uint32_t stage_input_index_buffer_index;
} M2VComputePipelineDescriptor;

/*
 * Translates a compute pipeline. Any number of threads may translate with one device at once.
 *
 * Metal: `newComputePipelineStateWithDescriptor:options:reflection:error:`
 *
 * The caller destroys `*out` with `m2v_pipeline_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_create_compute_pipeline(
    const M2VDevice *device,
    const M2VComputePipelineDescriptor *descriptor,
    const M2VBudget *budget,
    M2VPipeline **out,
    M2VError **error);

/*
 * Writes the 32 bytes of the key the pipeline of `descriptor` has at `key`, translating nothing: the
 * name to store its artifact under, and to look for it by.
 *
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_get_compute_pipeline_key(
    const M2VDevice *device,
    const M2VComputePipelineDescriptor *descriptor,
    uint8_t *key,
    M2VError **error);

/* ---- Pipelines ------------------------------------------------------------------------------- */

/* One of Metal's argument slots: `[[buffer(index)]]` of a stage, say. All zeros where none is meant. */
typedef struct M2VSlotRef {
    M2VStage stage;
    M2VSlotClass slot_class;
    /* Metal's index. */
    uint32_t index;
} M2VSlotRef;

/* One stage's shader module. */
typedef struct M2VStageModule {
    /* `sizeof(M2VStageModule)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* A `VkShaderStageFlagBits`. */
    uint32_t stage;
    /*
     * The SPIR-V, whose specialization constants hold placeholders: make the shader module of what
     * `m2v_specialize` gives.
     */
    const uint32_t *words;
    size_t word_count;
    /* The entry point, NUL-terminated (`pName`). */
    const char *entry_point;
    /* The stage's `VkPipelineShaderStageCreateFlags`. */
    uint32_t flags;
    /*
     * The subgroup size the stage is created with
     * (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), 0 for none.
     */
    uint32_t required_subgroup_size;
    /* The private memory a thread of the stage keeps, in bytes. */
    uint64_t private_bytes;
    /* The bytes of its constant data (`m2v_pipeline_copy_constant_data`), 0 for none. */
    size_t constant_data_size;
    size_t constant_count;
    size_t note_count;
} M2VStageModule;

/* A specialization constant of a stage. */
typedef struct M2VSpecConstant {
    /* `sizeof(M2VSpecConstant)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* Its `SpecId`. */
    uint32_t id;
    /* What it is given. */
    M2VSpecKey key;
    /* 0 to 2, x to z, of a key with an axis; else `M2V_NONE`. */
    uint32_t axis;
    /* The threadgroup memory argument of `TgLength`; else `M2V_NONE`. */
    uint32_t index;
    /* The stage of a key with one; else `M2VStageOther`. */
    M2VStage stage;
    /* Of `TexelBufferWords`: the stage reaches a texture buffer through an argument buffer. */
    bool handles;
    /* Its bytes. */
    uint32_t size;
    uint64_t default_value;
} M2VSpecConstant;

/* The value of a specialization constant. */
typedef struct M2VSpecValue {
    /* The constant's `SpecId`, or where a function says so its key. */
    uint32_t id;
    /* The value's bits. */
    uint64_t value;
} M2VSpecValue;

/* A descriptor set of the pipeline layout. */
typedef struct M2VDescriptorSetLayout {
    /* `sizeof(M2VDescriptorSetLayout)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* The set's number. */
    uint32_t set;
    /* Its `VkDescriptorSetLayoutCreateFlags`. */
    uint32_t flags;
    size_t binding_count;
} M2VDescriptorSetLayout;

/* A binding of a descriptor set. */
typedef struct M2VDescriptorBinding {
    /* `sizeof(M2VDescriptorBinding)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    uint32_t binding;
    /* A `VkDescriptorType`. */
    uint32_t descriptor_type;
    uint32_t count;
    /* The stages that use it, a `VkShaderStageFlags`. */
    uint32_t stages;
    /* Its `VkDescriptorBindingFlags`. */
    uint32_t flags;
    /* What feeds it. */
    M2VBindingSource source;
    /* The slot of `Buffer` and of `AccelerationStructure`. */
    M2VSlotRef slot;
    /* The level of `AccelerationStructure`. */
    M2VAccelerationStructureLevel level;
    /* The colour of `InputAttachment`; else `M2V_NONE`. */
    uint32_t index;
} M2VDescriptorBinding;

/* A push constant range of the pipeline layout (`VkPushConstantRange`). */
typedef struct M2VPushConstantRange {
    /* `sizeof(M2VPushConstantRange)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* A `VkShaderStageFlags`. */
    uint32_t stages;
    uint32_t offset;
    uint32_t size;
} M2VPushConstantRange;

/* What the program pushes for one stage. */
typedef struct M2VPushStage {
    /* `sizeof(M2VPushStage)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    M2VStage stage;
    /* The stage's range of the push constants; `size` 0 where it pushes nothing. */
    uint32_t offset;
    uint32_t size;
    /*
     * The size of the stage's parameter block, which the program writes in memory whose address the
     * field `ArgumentTableAddress` holds, at a multiple of 16; 0 where it has none.
     */
    uint32_t block_size;
    /* The offset of 4 bytes the program pushes as zero; `M2V_NONE` where there is none. */
    uint32_t tail_word;
    size_t field_count;
} M2VPushStage;

/* A value the program pushes, or writes into a stage's parameter block. */
typedef struct M2VPushField {
    /* `sizeof(M2VPushField)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* What the value is. */
    M2VPushFieldKind kind;
    /* Its place: in the parameter block, or else in the push constants. */
    bool in_block;
    /* Its first byte there; in the push constants, from their start. */
    uint32_t offset;
    uint32_t size;
    /* The slot of a kind that has one. */
    M2VSlotRef slot;
    /* The buffer's index or the colour of a kind that has one; else `M2V_NONE`. */
    uint32_t index;
    /* The type `FetchedColor` is read as. */
    M2VSampledType sampled_type;
    /* Of `ConstexprSampler`: the two words of the sampler the function states. */
    uint64_t sampler_words[2];
    /* Of `ConstexprSampler`: it compares. */
    bool sampler_compares;
    /* Of `ConstexprSampler`: it samples a texture of integers. */
    bool sampler_integers;
} M2VPushField;

/*
 * One of Metal's argument slots the pipeline uses, and how. The members after `slot` hold for the
 * slot's class.
 */
typedef struct M2VSlot {
    /* `sizeof(M2VSlot)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    M2VSlotRef slot;
    /* A buffer or a texture is read, or a texture sampled or gathered. */
    bool reads;
    /* A buffer or a texture is written. */
    bool writes;
    /* A buffer's form. */
    M2VBufferForm buffer_form;
    /* What a buffer slot holds. */
    M2VBufferKind buffer_kind;
    /* A buffer slot is read for vertex or stage-in attributes alone. */
    bool attributes_alone;
    /*
     * The bytes a buffer is reached at are known: `window_size` from `window_start`, counted from the
     * bind offset.
     */
    bool window_bounded;
    int64_t window_start;
    uint64_t window_size;
    /* The type a texture slot declares. */
    M2VTextureType texture_type;
    /* The type its texels are read or written as. */
    M2VSampledType sampled_type;
    /* A texture is sampled. */
    bool samples;
    /* A texture or a sampler compares depths. */
    bool compares;
    /* A texture is reached through a storage image. */
    bool storage;
    /* That image is declared with a format. */
    bool declared_format;
    /* The texture may be reached as rows of its buffer. */
    bool rows;
} M2VSlot;

/* A fact the pipeline takes of the dispatch or draw that runs it. */
typedef struct M2VDependency {
    /* `sizeof(M2VDependency)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    M2VRuntimeFactKind kind;
    /* The slot of a kind that has one. */
    M2VSlotRef slot;
    /* The stage of a kind that has one. */
    M2VStage stage;
    /* Its numbers, as its kind says; `M2V_NONE` where one is not stated. */
    uint32_t values[4];
} M2VDependency;

/* What the pipeline reaches beside its slots, each `false` proven. */
typedef struct M2VPipelineReach {
    /* `sizeof(M2VPipelineReach)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* It writes memory another thread or a later command can read. */
    bool writes_memory;
    /* It may reach a resource through an argument buffer or an address. */
    bool reaches_unbound;
    /* It may read one so. */
    bool reads_unbound;
    /* It may write one so. */
    bool writes_unbound;
    /* It may write a texture so. */
    bool writes_unbound_textures;
    /* It may reach a texture through its storage image so. */
    bool unbound_storage_textures;
    /* It may reach an indirect command buffer. */
    bool reaches_command_buffers;
    /* It may read a colour image as `float` through an argument buffer. */
    bool handle_float_images;
    /* It may write a texture as `float` or `half` through one. */
    bool handle_float_writes;
    /* It may read a texture buffer through one, without its swizzle. */
    bool handle_texel_reads;
    /* It may sample through a sampler it takes of one. */
    bool handle_samplers;
} M2VPipelineReach;

/* What only a compute pipeline answers. */
typedef struct M2VComputePipelineInfo {
    /* `sizeof(M2VComputePipelineInfo)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* The most threads a threadgroup of it has on this device. */
    uint32_t max_total_threads_per_threadgroup;
    /* The same on Apple's GPUs, before this device's limits. */
    uint32_t metal_max_total_threads_per_threadgroup;
    /* `threadExecutionWidth`. */
    uint32_t thread_execution_width;
    /* `staticThreadgroupMemoryLength`. */
    uint32_t static_threadgroup_memory_length;
    /* `supportIndirectCommandBuffers`. */
    bool support_indirect_command_buffers;
    /* How many buffers it reads and never writes. */
    uint32_t buffers_read_only;
    /* How many it writes. */
    uint32_t buffers_written;
    /* How many of those it reads again after a write. */
    uint32_t buffers_reloaded;
    /* It uses memory through an address it loads or computes. */
    bool loads_pointers;
} M2VComputePipelineInfo;

/*
 * The pipeline's kind; 0 of `NULL`.
 *
 * Threads: any, at once.
 */
M2VPipelineKind m2v_pipeline_kind(const M2VPipeline *pipeline);

/*
 * How many stages it has: one of a compute pipeline.
 *
 * Threads: any, at once.
 */
size_t m2v_pipeline_stage_count(const M2VPipeline *pipeline);

/*
 * Writes stage `index` at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_stage(const M2VPipeline *pipeline, size_t index, M2VStageModule *out);

/*
 * Writes specialization constant `index` of stage `stage_index` at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_stage_constant(
    const M2VPipeline *pipeline,
    size_t stage_index,
    size_t index,
    M2VSpecConstant *out);

/*
 * The code of precision note `index` of stage `stage_index`: a documented difference from Metal's
 * bits the stage has, as `docs/PRECISION-NOTES.md` lists them. Empty where there is none.
 *
 * Threads: any, at once.
 */
M2VString m2v_pipeline_stage_note(const M2VPipeline *pipeline, size_t stage_index, size_t index);

/*
 * Copies the constant data of stage `stage_index` to the `size` bytes at `out`, as it stands at the
 * device address `address`: constants may hold one another's addresses. The program keeps it there,
 * at a multiple of 16 and unwritten, while the pipeline runs, and pushes the address
 * (`ConstantDataAddress`). `size` is the stage's `constant_data_size`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_copy_constant_data(
    const M2VPipeline *pipeline,
    size_t stage_index,
    uint64_t address,
    void *out,
    size_t size);

/*
 * How many descriptor sets the pipeline layout has, an empty one among them where a later has a
 * binding.
 *
 * Threads: any, at once.
 */
size_t m2v_pipeline_set_count(const M2VPipeline *pipeline);

/*
 * Writes descriptor set `index` of the layout at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_set(
    const M2VPipeline *pipeline,
    size_t index,
    M2VDescriptorSetLayout *out);

/*
 * Writes binding `index` of descriptor set `set_index` at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_binding(
    const M2VPipeline *pipeline,
    size_t set_index,
    size_t index,
    M2VDescriptorBinding *out);

/*
 * How many push constant ranges the pipeline layout has.
 *
 * Threads: any, at once.
 */
size_t m2v_pipeline_push_range_count(const M2VPipeline *pipeline);

/*
 * Writes push constant range `index` of the layout at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_push_range(
    const M2VPipeline *pipeline,
    size_t index,
    M2VPushConstantRange *out);

/*
 * How many stages the program pushes values for.
 *
 * Threads: any, at once.
 */
size_t m2v_pipeline_push_stage_count(const M2VPipeline *pipeline);

/*
 * Writes what the program pushes for the stage at `index` of those at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_push_stage(const M2VPipeline *pipeline, size_t index, M2VPushStage *out);

/*
 * Writes value `index` of push stage `push_index` at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_push_field(
    const M2VPipeline *pipeline,
    size_t push_index,
    size_t index,
    M2VPushField *out);

/*
 * How many of Metal's argument slots the pipeline uses.
 *
 * Threads: any, at once.
 */
size_t m2v_pipeline_slot_count(const M2VPipeline *pipeline);

/*
 * Writes slot `index` at `out`, in the order of stage, class and Metal's index.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_slot(const M2VPipeline *pipeline, size_t index, M2VSlot *out);

/*
 * How many facts the pipeline takes of the dispatch or draw that runs it.
 *
 * Threads: any, at once.
 */
size_t m2v_pipeline_dependency_count(const M2VPipeline *pipeline);

/*
 * Writes fact `index` at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_dependency(
    const M2VPipeline *pipeline,
    size_t index,
    M2VDependency *out);

/*
 * Writes what the pipeline reaches beside its slots at `out`.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_reach(const M2VPipeline *pipeline, M2VPipelineReach *out);

/*
 * Writes what only a compute pipeline answers at `out`; `M2VStatusInvalidArgument` of another kind.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_compute_info(const M2VPipeline *pipeline, M2VComputePipelineInfo *out);

/*
 * Destroys the pipeline. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_pipeline_destroy(M2VPipeline *pipeline);

/*
 * Writes the value of every specialization constant a threadgroup of `width` by `height` by `depth`
 * threads decides to the `capacity` elements at `out`, and how many there are at `count`: for a
 * stage's constants of those keys, and of those alone. Each element's `id` is its constant's `id` in
 * stage `stage_index`; a key the stage does not declare is left out.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_threadgroup_constants(
    const M2VPipeline *pipeline,
    size_t stage_index,
    uint32_t width,
    uint32_t height,
    uint32_t depth,
    M2VSpecValue *out,
    size_t capacity,
    size_t *count);

/*
 * Creates the words of a shader module whose specialization constants are the plain constants of
 * `values`, each of its default where `values` names it not: what the program makes its
 * `VkShaderModule` of, with no `VkSpecializationInfo`. The blob's bytes are 32-bit words, aligned.
 *
 * The caller destroys `*out` with `m2v_blob_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 */
M2VStatus m2v_specialize(
    const uint32_t *words,
    size_t word_count,
    const M2VSpecValue *values,
    size_t value_count,
    M2VBlob **out,
    M2VError **error);

/*
 * Writes the 32 bytes of the push field `DispatchRegion` at `out`, for a dispatch whose first
 * threadgroup is `base`, of a grid of `threads` threads in threadgroups of `threads_per_threadgroup`:
 * each names three numbers, x to z. `nonuniform` is set where the threadgroups do not divide the
 * grid.
 */
M2VStatus m2v_get_dispatch_region(
    const uint32_t *base,
    const uint32_t *threads,
    const uint32_t *threads_per_threadgroup,
    bool nonuniform,
    uint8_t *out);

/* ---- Render pipelines ------------------------------------------------------------------------ */

/*
 * A colour attachment of a render pipeline (`MTLRenderPipelineColorAttachmentDescriptor`). Every
 * member counts: `m2v_color_attachment_init` sets Metal's defaults.
 */
typedef struct M2VColorAttachment {
    /* `M2VPixelFormatInvalid`, 0, for no attachment at the index. */
    M2VPixelFormat pixel_format;
    bool blending_enabled;
    M2VBlendFactor source_rgb_blend_factor;
    M2VBlendFactor destination_rgb_blend_factor;
    M2VBlendOperation rgb_blend_operation;
    M2VBlendFactor source_alpha_blend_factor;
    M2VBlendFactor destination_alpha_blend_factor;
    M2VBlendOperation alpha_blend_operation;
    /* Bits of `M2VColorWriteMask`. */
    M2VColorWriteMask write_mask;
} M2VColorAttachment;

/* Where a vertex attribute lies (`MTLVertexAttributeDescriptor`). */
typedef struct M2VVertexAttribute {
    /* `[[attribute(index)]]`. */
    uint32_t index;
    M2VVertexFormat format;
    uint32_t offset;
    uint32_t buffer_index;
} M2VVertexAttribute;

/*
 * How a draw steps through the vertex buffer of an index (`MTLVertexBufferLayoutDescriptor`). Every
 * member counts; Metal's defaults are `M2VVertexStepFunctionPerVertex` and a rate of 1.
 */
typedef struct M2VVertexBufferLayout {
    /* The buffer's index. */
    uint32_t index;
    /* Bytes from one element to the next; `M2V_NONE` for `MTLBufferLayoutStrideDynamic`. */
    uint32_t stride;
    M2VVertexStepFunction step_function;
    uint32_t step_rate;
} M2VVertexBufferLayout;

/* The tessellation members of `MTLRenderPipelineDescriptor`. All zeros are Metal's defaults. */
typedef struct M2VTessellationDescriptor {
    /* `sizeof(M2VTessellationDescriptor)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    M2VTessellationPartitionMode partition_mode;
    /* 0 for Metal's default, 16. */
    uint32_t max_tessellation_factor;
    bool factor_scale_enabled;
    M2VTessellationFactorFormat factor_format;
    M2VTessellationControlPointIndexType control_point_index_type;
    M2VTessellationFactorStepFunction factor_step_function;
    M2VWinding output_winding_order;
} M2VTessellationDescriptor;

/*
 * A render pipeline (`MTLRenderPipelineDescriptor`). All zeros but `struct_size` and `vertex` are
 * Metal's defaults. A call reads it and what it points to, and keeps nothing of them.
 */
typedef struct M2VRenderPipelineDescriptor {
    /* `sizeof(M2VRenderPipelineDescriptor)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* `rasterSampleCount`, 0 for Metal's default, 1. */
    uint32_t raster_sample_count;
    /* `vertexFunction`. */
    const M2VFunctionDescriptor *vertex;
    /* `fragmentFunction`, or `NULL`. */
    const M2VFunctionDescriptor *fragment;
    /* `colorAttachments`, the first at index 0; at most 8. */
    const M2VColorAttachment *color_attachments;
    size_t color_attachment_count;
    /* `depthAttachmentPixelFormat`, 0 for none. */
    M2VPixelFormat depth_format;
    /* `stencilAttachmentPixelFormat`, 0 for none. */
    M2VPixelFormat stencil_format;
    /* `vertexDescriptor`'s attributes; with no attribute and no layout there is none. */
    const M2VVertexAttribute *vertex_attributes;
    size_t vertex_attribute_count;
    const M2VVertexBufferLayout *vertex_layouts;
    size_t vertex_layout_count;
    /* `inputPrimitiveTopology`. */
    M2VPrimitiveTopologyClass input_primitive_topology;
    /* `rasterizationEnabled` is `NO`. */
    bool rasterization_disabled;
    /* `alphaToCoverageEnabled`. */
    bool alpha_to_coverage;
    /* `alphaToOneEnabled`. */
    bool alpha_to_one;
    /* `supportIndirectCommandBuffers`. */
    bool support_indirect_command_buffers;
    /* `supportAddingVertexBinaryFunctions`. */
    bool support_adding_vertex_binary_functions;
    /* `supportAddingFragmentBinaryFunctions`. */
    bool support_adding_fragment_binary_functions;
    /* `maxVertexAmplificationCount`, 0 for Metal's default, 1. */
    uint32_t max_vertex_amplification_count;
    /* `maxVertexCallStackDepth`, 0 for Metal's default, 1. */
    uint32_t max_vertex_call_stack_depth;
    /* `maxFragmentCallStackDepth`, 0 for Metal's default, 1. */
    uint32_t max_fragment_call_stack_depth;
    /*
     * `textureWriteRoundingMode`, which Metal does not document: how a half-float attachment is
     * written. 0 and 1 round toward zero, 2 to the nearest even.
     */
    uint32_t texture_write_rounding_mode;
    /* The tessellation members, or `NULL` for a vertex function that is not a post-tessellation one. */
    const M2VTessellationDescriptor *tessellation;
    /* `vertexBuffers`: those of another mutability than the default. */
    const M2VBufferMutability *vertex_buffers;
    size_t vertex_buffer_count;
    /* `fragmentBuffers`. */
    const M2VBufferMutability *fragment_buffers;
    size_t fragment_buffer_count;
} M2VRenderPipelineDescriptor;

/* The fixed state a render pipeline is made with, in Vulkan's numbers; 0 is no format. */
typedef struct M2VGraphicsState {
    /* `sizeof(M2VGraphicsState)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /*
     * A `VkPrimitiveTopology`: the list of the descriptor's class, or `PATCH_LIST`. The program
     * makes the pipeline with the topology of its draw in that class.
     */
    uint32_t topology;
    /* A `VkFormat`. */
    uint32_t depth_format;
    /* A `VkFormat`. */
    uint32_t stencil_format;
    /* A `VkSampleCountFlagBits`. */
    uint32_t rasterization_samples;
    /*
     * The elements of `VkPipelineColorBlendStateCreateInfo::pAttachments`
     * (`m2v_pipeline_get_color_attachment`).
     */
    uint32_t color_attachment_count;
    /* The attachments the fragment function may write, bit `n` for attachment `n`. */
    uint32_t color_outputs;
    /* The dynamic states it is made with (`m2v_pipeline_dynamic_state`). */
    uint32_t dynamic_state_count;
    /* The order Metal's blend colour is set in as the blend constants. */
    M2VBlendColorOrder blend_color_order;
    /* `maxVertexAmplificationCount`. */
    uint32_t max_vertex_amplification_count;
    /* The sample mask, where `has_sample_mask`. */
    uint32_t sample_mask;
    bool has_sample_mask;
    /* `logic_op` is enabled. */
    bool logic_op_enabled;
    /* A `VkLogicOp`. */
    uint32_t logic_op;
    bool alpha_to_coverage;
    bool alpha_to_one;
    bool rasterizer_discard;
    /* The vertex or fragment function declares the render target's index. */
    bool declares_layer;
    /* The vertex function writes memory. */
    bool vertex_writes_memory;
    /* The vertex function chooses the viewport. */
    bool writes_viewport_index;
    /* The vertex function writes the point's size. */
    bool writes_point_size;
    /* The fragment function writes memory. */
    bool fragment_writes_memory;
    /* The fragment function reads `[[barycentric_coord]]`. */
    bool reads_barycentric_coord;
    /* The fragment function reads an input one vertex decides. */
    bool reads_flat_input;
    /* The fragment function reads `[[primitive_id]]`. */
    bool reads_primitive_id;
    /* The fragment function interpolates at a sample. */
    bool interpolates_at_sample;
    /* The pipeline is a tessellating one; the members below hold. */
    bool tessellates;
    M2VPatchDomain patch_domain;
    /* `VkPipelineTessellationStateCreateInfo::patchControlPoints`. */
    uint32_t patch_control_points;
    /* The control points of a patch the function states, 0 where it states none. */
    uint32_t control_points;
    M2VTessellationFactorStepFunction factor_step_function;
    M2VTessellationControlPointIndexType control_point_index_type;
    /* Where the control stage's push constants begin. */
    uint32_t tessellation_push_offset;
} M2VGraphicsState;

/* An attachment of the pipeline's rendering information and blend state. */
typedef struct M2VColorAttachmentState {
    /* `sizeof(M2VColorAttachmentState)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* A `VkFormat`, 0 for an attachment that is absent. */
    uint32_t format;
    /* A `VkColorComponentFlags`. */
    uint32_t write_mask;
    /* It blends; the members below are `VkBlendFactor`s and `VkBlendOp`s. */
    bool blend;
    uint32_t src_color;
    uint32_t dst_color;
    uint32_t color_op;
    uint32_t src_alpha;
    uint32_t dst_alpha;
    uint32_t alpha_op;
} M2VColorAttachmentState;

/* A vertex buffer binding of the pipeline. */
typedef struct M2VVertexBinding {
    /* `sizeof(M2VVertexBinding)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    uint32_t binding;
    /* The index of the Metal buffer bound there. */
    uint32_t buffer_index;
    /* The stride, or `M2V_NONE` where each bind states it. */
    uint32_t stride;
    /* A `VkVertexInputRate`. */
    uint32_t input_rate;
    /* The rate's divisor. */
    uint32_t divisor;
} M2VVertexBinding;

/* A vertex attribute of the pipeline. */
typedef struct M2VVertexInputAttribute {
    /* `sizeof(M2VVertexInputAttribute)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    uint32_t location;
    uint32_t binding;
    /* A `VkFormat`. */
    uint32_t format;
    uint32_t offset;
} M2VVertexInputAttribute;

/* A vertex attribute the vertex shader fetches itself, of a buffer the program binds as any other. */
typedef struct M2VPulledAttribute {
    /* `sizeof(M2VPulledAttribute)`, set before every call (`M2V_INIT`). */
    uint32_t struct_size;
    /* `[[attribute(attribute)]]`. */
    uint32_t attribute;
    uint32_t buffer_index;
    M2VVertexFormat format;
    uint32_t offset;
    /* The stride, or `M2V_NONE` where each bind states it. */
    uint32_t stride;
    M2VVertexStepFunction step_function;
    uint32_t step_rate;
} M2VPulledAttribute;

/*
 * Writes the attachment of a pixel format with Metal's defaults at `out`: no blending, and every
 * channel written.
 *
 * Metal: `MTLRenderPipelineColorAttachmentDescriptor`
 */
M2VStatus m2v_color_attachment_init(M2VColorAttachment *out, M2VPixelFormat pixel_format);

/*
 * Translates a render pipeline. Any number of threads may translate with one device at once.
 *
 * Metal: `newRenderPipelineStateWithDescriptor:options:reflection:error:`
 *
 * The caller destroys `*out` with `m2v_pipeline_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_create_render_pipeline(
    const M2VDevice *device,
    const M2VRenderPipelineDescriptor *descriptor,
    const M2VBudget *budget,
    M2VPipeline **out,
    M2VError **error);

/*
 * Writes the 32 bytes of the key the pipeline of `descriptor` has at `key`: the name to store its
 * artifact under, and to look for it by. It reads the functions, and so takes a budget, but
 * translates nothing.
 *
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_get_render_pipeline_key(
    const M2VDevice *device,
    const M2VRenderPipelineDescriptor *descriptor,
    const M2VBudget *budget,
    uint8_t *key,
    M2VError **error);

/*
 * Writes the fixed state of a render pipeline at `out`; `M2VStatusInvalidArgument` of another kind.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_graphics_state(const M2VPipeline *pipeline, M2VGraphicsState *out);

/*
 * Dynamic state `index` of a render pipeline, a `VkDynamicState`; `M2V_NONE` where there is none.
 *
 * Threads: any, at once.
 */
uint32_t m2v_pipeline_dynamic_state(const M2VPipeline *pipeline, size_t index);

/*
 * Writes colour attachment `index` at `out`. Past Metal's attachments lie the second planes of the
 * formats that have one.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_color_attachment(
    const M2VPipeline *pipeline,
    size_t index,
    M2VColorAttachmentState *out);

/*
 * Writes vertex binding `index` at `out`; `M2VStatusInvalidArgument` past the last.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_vertex_binding(
    const M2VPipeline *pipeline,
    size_t index,
    M2VVertexBinding *out);

/*
 * Writes vertex attribute `index` at `out`; `M2VStatusInvalidArgument` past the last.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_vertex_attribute(
    const M2VPipeline *pipeline,
    size_t index,
    M2VVertexInputAttribute *out);

/*
 * Writes fetched attribute `index` at `out`; `M2VStatusInvalidArgument` past the last.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_pulled_attribute(
    const M2VPipeline *pipeline,
    size_t index,
    M2VPulledAttribute *out);

/* ---- Stored pipelines ------------------------------------------------------------------------ */

/*
 * The blob's bytes, which last as long as it; `NULL` of `NULL`.
 *
 * Threads: any, at once.
 */
const void *m2v_blob_data(const M2VBlob *blob);

/*
 * How many bytes they are.
 *
 * Threads: any, at once.
 */
size_t m2v_blob_size(const M2VBlob *blob);

/*
 * Destroys the blob. `NULL` is nothing.
 *
 * Threads: the last use of it.
 */
void m2v_blob_destroy(M2VBlob *blob);

/*
 * Writes the 32 bytes of the pipeline's key at `key`, its artifact's name: what translated it, for
 * which device, by which version.
 *
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_get_key(const M2VPipeline *pipeline, uint8_t *key);

/*
 * Creates the pipeline's artifact: its bytes to store, which
 * `m2v_device_create_pipeline_from_artifact` reads back without translating.
 *
 * The caller destroys `*out` with `m2v_blob_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_pipeline_create_artifact(const M2VPipeline *pipeline, M2VBlob **out);

/*
 * Creates a pipeline of `kind` of the `size` bytes of an artifact. `key` names the 32 bytes of the key
 * it must have, or is `NULL` for any. Bytes that are damaged, of another version, for another device
 * or of another key are `M2VStatusInvalidArtifact`: translate again.
 *
 * The bytes carry a checksum against damage, not against a forger: read only what the program
 * wrote itself.
 *
 * The caller destroys `*out` with `m2v_pipeline_destroy`.
 * `error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.
 * Threads: any, at once.
 */
M2VStatus m2v_device_create_pipeline_from_artifact(
    const M2VDevice *device,
    M2VPipelineKind kind,
    const void *bytes,
    size_t size,
    const uint8_t *key,
    M2VPipeline **out,
    M2VError **error);

/* ---- The names of the enumerations' values --------------------------------------------------- */

/*
 * The name of a value, such as `Vertex` of `M2VStageVertex`, and `Other` of a number with none.
 * It lasts as long as the library is loaded. Threads: any, at once.
 */
M2VString m2v_attachment_name(M2VAttachment value);
M2VString m2v_refusal_basis_name(M2VRefusalBasis value);
M2VString m2v_function_stage_name(M2VFunctionStage value);
M2VString m2v_library_type_name(M2VLibraryType value);
M2VString m2v_stage_name(M2VStage value);
M2VString m2v_slot_class_name(M2VSlotClass value);
M2VString m2v_binding_source_name(M2VBindingSource value);
M2VString m2v_acceleration_structure_level_name(M2VAccelerationStructureLevel value);
M2VString m2v_buffer_form_name(M2VBufferForm value);
M2VString m2v_buffer_kind_name(M2VBufferKind value);
M2VString m2v_sampled_type_name(M2VSampledType value);
M2VString m2v_push_field_kind_name(M2VPushFieldKind value);
M2VString m2v_patch_domain_name(M2VPatchDomain value);
M2VString m2v_blend_color_order_name(M2VBlendColorOrder value);
M2VString m2v_spec_key_name(M2VSpecKey value);
M2VString m2v_runtime_fact_kind_name(M2VRuntimeFactKind value);
M2VString m2v_feature_name(M2VFeature value);

#ifdef __cplusplus
}
#endif

#endif
