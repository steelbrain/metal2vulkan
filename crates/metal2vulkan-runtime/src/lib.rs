//! The Metal API on Vulkan, with one path for every device.
//!
//! Every difference between devices comes from a Vulkan query: a feature, a property, a format, a
//! limit or a memory type. The crate holds no vendor, device or driver identity but the rows of the
//! driver-bug table (`driver_bugs`), no environment gate and no runtime policy switch;
//! `tests::one_path` enforces this over its sources.
//!
//! It builds only on `metal2vulkan`'s public API, as a separate crate must.

#![warn(missing_docs)]

mod additions;
mod addresses;
mod agreed;
mod alias;
mod arena;
mod arrays;
mod away;
mod beside;
mod blit;
mod block;
mod bound;
mod buffer;
mod cache;
mod cache_folder;
mod cache_thread;
mod capture;
mod coherence;
mod command;
mod command_dispatch;
mod command_functions;
mod command_records;
mod command_states;
mod complete;
mod constants;
mod copy_out;
mod counters;
#[cfg(windows)]
mod d3d11;
mod declared;
mod deferred;
mod depth_stencil;
mod device;
mod dgc;
mod drawn_clears;
mod driver_bugs;
mod dynamic;
mod each_pixel;
mod either;
mod encoded;
mod encoded_dispatch;
mod encoder;
mod error;
mod event;
mod export;
mod extension;
mod facts;
mod fault;
mod fence;
mod fill;
mod first_compile;
pub mod floor;
mod function_table;
mod handed;
mod hazard;
mod host_bytes;
mod import;
mod index_tables;
mod indirect;
mod instance;
mod joined;
mod kept;
mod kernel_map;
mod last_used;
mod later;
mod loops;
mod made;
mod memory;
mod mesh_draw;
mod over;
mod own;
mod own_buffer;
mod pass;
mod past;
mod pipeline;
mod pixel_format_info;
mod places;
mod positions;
mod program;
mod queue;
mod reaching;
mod read_ahead;
mod readback;
mod reaper;
mod record;
#[cfg(any(all(test, any(m2v_gpu, m2v_cpu_icd)), m2v_draws_checked))]
mod recorded_calls;
mod render;
mod render_encoder;
mod render_pass;
mod replaces;
mod replay;
mod restart;
mod ring;
mod rows_ahead;
mod sampler;
mod settle;
mod shadow;
mod stage;
mod staging;
mod state_ids;
mod stencil_values;
mod submit;
mod submit_calls;
mod surface;
mod tables;
#[cfg(test)]
mod tests;
mod texture;
mod tiled;
mod times;
mod turns;
mod unordered;
mod unsubmitted;
mod visibility;

pub use additions::RenderPipelineFunctionsDescriptor;
pub use addresses::{BlockAddress, BlockAddresses};
pub use arrays::{IndexClass, IndexGrant, ResourceId};
pub use blit::{BlitCommandEncoder, BlitOption, BufferLayout, TexturePlace};
pub use block::Block;
pub use buffer::{Buffer, ModifiedRange, MAX_BUFFER_LENGTH, WHOLE_COPY_IN};
pub use cache_folder::CacheDirUnused;
pub use command::{
    CommandBuffer, CommandBufferError, CommandBufferStatus, DeviceLoss, RefusedExecution,
};
pub use command_records::{
    CommandRecord, CommandRecords, DispatchRecord, RecordedDispatch, RecordedDraw,
};
pub use counters::{
    Counters, Gauges, IdleFrees, LenMakes, Metrics, OverCause, OverCopies, OverCopyKind,
    PlaneLayoutCause, SiteAllocations, SlowPipeline, Timed, VariantMake, VariantStart,
};
#[cfg(windows)]
pub use d3d11::D3d11Plane;
pub use depth_stencil::DepthStencilState;
pub use device::{Device, DeviceOptions, RawDevice};
pub use encoded::{CommandFactors, CommandPatches, IndirectRenderCommand};
pub use encoded_dispatch::IndirectComputeCommand;
pub use encoder::{ComputeCommandEncoder, Dispatch, DispatchType, Resource, ResourceUsage};
pub use error::{
    AddedFunctionsCause, AttachmentReadCause, AttachmentUsageCause, BlockMoveRefused,
    BufferTextureClass, ChromaPairsGap, ChromaPairsRule, DrawInputCause, DrawKind, Error, Gap,
    IndirectCommandsKind, KernelInputKind, Limit, PartialThreadgroupsCause,
    PartialThreadgroupsSite, PipelineStateIdCause, Refusal, RefusalBasis, RenderPassKind,
    RenderPipelineKind, ReplayDiffers, ReplayGap, SamplePositionsKind, StageGap,
    StorageElementCase, TextureBacking, TextureBytesCause, TextureContentsCause,
    TextureContentsDiffers, TextureFormatCause, TextureViewKind, TiledSourceCause, TwoPlaneGap,
    Unreplayable, WorkGroupLimit, YCbCrPlanesGap, ZerosRefused,
};
pub use event::{Event, SharedEvent, SharedEventHandle};
pub use export::{Export, ExportHandle};
pub use extension::{ConsumerFeature, DeviceExtension};
pub use fault::{
    BoundState, DeviceFault, FaultAddress, FaultPlace, FaultRange, GpuProgress, HeldKernel,
    HeldPipeline, LossMetBy, LossTiming, PipelineCreation, PipelinePart, RangeFreed, RangeKind,
    RecentCommandBuffer, UnfinishedCommandBuffer,
};
pub use fence::Fence;
pub use function_table::{VisibleFunctionTable, VisibleFunctionTableDescriptor};
pub use host_bytes::HostBytes;
pub use import::ImportHandle;
pub use indirect::{IndirectCommandBuffer, IndirectCommandBufferDescriptor, IndirectCommandType};
pub use instance::{Instance, PhysicalDevice};
pub use memory::{
    AllocationId, AllocationInfo, BlockCaptureInfo, BlockId, BlockInfo, BlockMappings, MakeCause,
    MemoryClass,
};
/// `MTLLibrary`: the translator's, read from AIR or a metallib.
/// `MTLSamplerDescriptor`: the translator's.
pub use metal2vulkan::bind::SamplerDescriptor;
pub use metal2vulkan::library::Library;
/// A two-plane YCbCr surface's range and matrix ([`Buffer::new_ycbcr_texture`]): the
/// translator's. Metal reads them from the IOSurface its texture is made over.
pub use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
/// `MTLDepthStencilDescriptor` and its `MTLStencilDescriptor`: the translator's.
pub use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
/// `MTLBindingAccess`, which a pipeline state's buffer and texture slots answer: the translator's.
pub use metal2vulkan::metal::BindingAccess;
/// `MTLReadWriteTextureTier` and `MTLArgumentBuffersTier`: the translator's.
pub use metal2vulkan::metal::{ArgumentBuffersTier, ReadWriteTextureTier};
/// `MTLPrimitiveType`, `MTLIndexType`, `MTLCullMode`, `MTLWinding`, `MTLStencilOperation`,
/// `MTLTriangleFillMode`, `MTLDepthClipMode` and `MTLBarrierScope`:
/// the translator's.
pub use metal2vulkan::metal::{
    BarrierScope, CullMode, DepthClipMode, IndexType, PrimitiveType, StencilOperation,
    TriangleFillMode, Winding,
};
/// `MTLSamplerMinMagFilter`, `MTLSamplerMipFilter`, `MTLSamplerAddressMode`,
/// `MTLSamplerBorderColor`, `MTLCompareFunction` and `MTLSamplerReductionMode`: the translator's.
pub use metal2vulkan::metal::{
    CompareFunction, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter, SamplerMipFilter,
    SamplerReductionMode,
};
/// `MTLPixelFormat`, `MTLTextureType`, `MTLTextureUsage` and `MTLTextureSwizzleChannels` with its
/// `MTLTextureSwizzle`: the translator's.
pub use metal2vulkan::metal::{
    PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
};
/// `MTLMeshRenderPipelineDescriptor`: the translator's.
pub use metal2vulkan::pipeline::MeshPipelineDescriptor;
/// A function's stage, which a render pipeline state's buffer and texture slots are asked by: the
/// translator's.
pub use metal2vulkan::pipeline::Stage;
/// `MTLRenderPipelineDescriptor`, its `MTLRenderPipelineColorAttachmentDescriptor` and its
/// `MTLVertexDescriptor`: the translator's.
pub use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, RenderPipelineDescriptor, VertexDescriptor,
};
/// `MTLComputePipelineDescriptor`, its kernel, a pipeline's precision notes, and the samplers a
/// pipeline state numbers: the translator's.
pub use metal2vulkan::pipeline::{
    ComputePipelineDescriptor, FunctionDescriptor, NumberedSampler, PrecisionNote, StageSource,
};
/// `MTLFunctionHandle`, the word a visible-function table's entry holds, and a function of
/// `MTLLinkedFunctions`, which a compute pipeline state's handle is asked of: the translator's.
pub use metal2vulkan::pipeline::{FunctionHandle, LinkedFunction};
pub use pass::{
    ClearColor, LoadAction, MultisampleDepthResolveFilter, MultisampleStencilResolveFilter,
    PassNotes, PassNotesIter, RenderPassColorAttachmentDescriptor,
    RenderPassDepthAttachmentDescriptor, RenderPassDescriptor,
    RenderPassStencilAttachmentDescriptor, StoreAction, VisibilityResultType,
    MAX_COLOR_ATTACHMENTS,
};
pub use pipeline::{ComputePipelineState, DispatchVariant};
pub use pixel_format_info::{PixelFormatInfo, TextureLevelInfo, TextureLevelQuery};
pub use positions::SamplePosition;
pub use queue::CommandQueue;
pub use render::RenderPipelineState;
pub use render_encoder::{
    IndexBuffer, KeptWhole, PassCut, PatchIndexBuffers, ProvokingVertexMode, RenderCommandEncoder,
    ScissorRect, Viewport, VisibilityResultMode,
};
pub use restart::PrimitiveRestart;
pub use sampler::SamplerState;
pub use stage::{serve_stage, StageBreach, StageFill, StageRequest, StageSpans};
pub use state_ids::{PipelineStateId, PipelineStateIdRefused};
pub use surface::{
    PlaneLayout, PlaneSpec, Surface, SurfaceCopy, SurfaceExport, SurfaceForm, SurfaceSpec,
};
pub use texture::{
    HeapRange, PlannedBuffer, PlannedMemory, Region, RestoreFence, SizeAndAlign, StorageMode,
    Texture, TextureContentsInfo, TextureDescriptor,
};
pub use times::{host_time, HOST_DOMAIN};
pub use unsubmitted::UnsubmittedCause;
